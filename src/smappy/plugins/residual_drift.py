"""Read-only RCC measurement on equal-duration windows of one acquisition."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from smappy.plugins import Plugin, Plot, Result, param, register
from smappy.rcc import RCCSettings, _axial_shifts, _pair_shifts, _solve

TITLE = "RCC-estimated residual displacement RMS"
MIN_COUNT = 50


@dataclass
class Settings:
    n_timepoints: int = param(10, label="time windows", min=3, max=100)
    pixelsize_nm: float = param(15., label="XY pixel size", unit="nm", min=1.)
    max_drift_nm: float = param(150., label="XY search radius", unit="nm", min=1.)
    z_pixelsize_nm: float = param(5., label="Z bin width", unit="nm", min=0.1)
    axial_max_drift_nm: float = param(100., label="Z search radius", unit="nm", min=1.)
    csv_path: str = param("", label="export CSV", kind="save_file", file_filter="CSV (*.csv)")
    png_path: str = param("", label="export 300 dpi PNG", kind="save_file", file_filter="PNG (*.png)")


def _check_peak(correlation, lag, reach, k, l):
    """Conservative screening of the fitted peak against distant sidelobes."""
    lag = np.asarray(lag)
    centre = np.array(correlation.shape) // 2
    radius = np.minimum(reach, centre - 1)
    patch = correlation[tuple(slice(c-r, c+r+1) for c, r in zip(centre, radius))]
    index = radius + np.rint(lag).astype(int)
    reason = "at the search boundary"
    if np.all(np.abs(lag) < radius - 0.5):
        near = tuple(slice(max(0, i-3), i+4) for i in index)
        side = np.ones(patch.shape, dtype=bool)
        side[near] = False
        background = patch[side]
        if background.size:
            baseline = np.median(background)
            signal = patch[near].max() - baseline
            if signal > max(3 * background.std(), 1.05 * (background.max() - baseline)):
                return
        reason = "weak or ambiguous against competing peaks"
    raise ValueError(f"unreliable correlation peak in windows {k+1} and {l+1} ({reason})")


def _window_shifts(pairs, bin_nm):
    solution = _solve(pairs, len(pairs))
    i, j = np.triu_indices(len(pairs), 1)
    errors = np.abs(pairs[i, j] - (solution[i] - solution[j]))
    if not np.isfinite(solution).all() or np.median(errors) > 2 * bin_nm:
        raise ValueError("RCC pair shifts disagree across time windows")
    return solution - solution.mean()


def _check_grid(pixel, reach):
    if not (np.isfinite(pixel) and pixel > 0 and np.isfinite(reach)
            and 4 <= reach / pixel <= 512):
        raise ValueError("use a positive pixel size and a search radius of 4 to 512 bins")


def measure(locs, s, stop=None):
    """Return window centres, XY counts, centred curves, RMS in nm and QC notes."""
    if not all(key in locs for key in ("x_nm", "y_nm", "frame")) or not len(locs):
        raise ValueError("select localizations with frame, x_nm and y_nm")
    if "filenumber" in locs and np.unique(locs["filenumber"]).size != 1:
        raise ValueError("select one acquisition at a time (overlapping frame numbers)")
    frames = np.asarray(locs["frame"])
    x, y = (np.asarray(locs[key], dtype=float) for key in ("x_nm", "y_nm"))
    if not (np.isfinite(frames).all() and np.all(frames == np.floor(frames))
            and frames.min() >= 0 and np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("frame must be a nonnegative integer and XY coordinates must be finite")
    n = s.n_timepoints
    if not isinstance(n, (int, np.integer)) or not 3 <= n <= 100:
        raise ValueError("choose 3 to 100 RCC windows")
    edges = np.linspace(int(frames.min()), int(frames.max()) + 1, n+1)
    if edges[1] - edges[0] < 1:
        raise ValueError("more time windows than selected frames")
    window = np.searchsorted(edges[1:-1], frames, side="right")
    counts = np.bincount(window, minlength=n)
    if counts.min() < MIN_COUNT:
        raise ValueError(f"window {counts.argmin()+1} has {counts.min()} localizations; "
                         f"need at least {MIN_COUNT} per window. Use fewer windows.")
    _check_grid(s.pixelsize_nm, s.max_drift_nm)
    if min(np.ptp(x), np.ptp(y)) < s.pixelsize_nm:
        raise ValueError("insufficient spatial extent for an XY correlation peak")
    settings = RCCSettings(n_timepoints=n, pixelsize_nm=s.pixelsize_nm,
                           max_drift_nm=s.max_drift_nm, z_pixelsize_nm=s.z_pixelsize_nm,
                           axial_max_drift_nm=s.axial_max_drift_nm, exclude_zero_lag=False)
    slots = np.arange(n)
    pairs = _pair_shifts(x, y, window, slots, s.pixelsize_nm, settings, False,
                         "XY", stop=stop, check_peak=_check_peak)
    axes = {axis: _window_shifts(shifts, s.pixelsize_nm) for axis, shifts in zip("xy", pairs)}
    notes = []
    centres = (edges[1:] + edges[:-1]) / 2
    if "z_nm" in locs:
        z = np.asarray(locs["z_nm"], dtype=float)
        valid = np.isfinite(z)
        z_counts = np.bincount(window[valid], minlength=n)
        if not valid.any() or np.ptp(z[valid]) < s.z_pixelsize_nm:
            notes.append("Z unavailable (missing Z or axial extent below one bin).")
        elif z_counts.min() < MIN_COUNT:
            notes.append(f"Z unavailable: window {z_counts.argmin()+1} has only "
                         f"{z_counts.min()} finite Z coordinates.")
        else:
            _check_grid(s.z_pixelsize_nm, s.axial_max_drift_nm)
            # Align tiles using temporary lateral coordinates only.
            xx = x[valid] - np.interp(frames[valid], centres, axes["x"])
            yy = y[valid] - np.interp(frames[valid], centres, axes["y"])
            try:
                shifts = _axial_shifts(xx, yy, z[valid], window[valid], slots, settings,
                                       False, stop=stop, check_peak=_check_peak)
                axes["z"] = _window_shifts(shifts, s.z_pixelsize_nm)
            except ValueError as exc:
                notes.append(f"Z unavailable: {exc}")
            if not valid.all():
                notes.append(f"Axial pass omitted {(~valid).sum()} nonfinite Z values.")
    rms = {axis: float(np.sqrt(np.mean(values**2))) for axis, values in axes.items()}
    rms["xy"] = float(np.hypot(rms["x"], rms["y"]))
    if "z" in axes:
        rms["xyz"] = float(np.hypot(rms["xy"], rms["z"]))
    return centres, counts, axes, rms, notes


@register("Analysis/Drift/Residual Drift RMS")
class ResidualDriftRMS(Plugin):
    description = ("Measure the current selection after drift correction. Equal-duration "
                   "RCC windows resolve motion on the window timescale only.")
    changes_locs = False
    grouping = "ungrouped"
    Settings = Settings

    def run(self, ctx, settings):
        for path, ext in ((settings.csv_path, ".csv"), (settings.png_path, ".png")):
            if path and Path(path).suffix.lower() != ext:
                raise ValueError(f"choose an export filename ending in {ext}")
        locs = ctx.selection.apply(ctx.locs)
        frame, count, axes, rms, notes = measure(locs, settings, ctx.stop)
        summary = ", ".join(f"RMS_{a} = {v:.2f} nm" for a, v in rms.items())
        parameters = (f"{len(frame)} windows of {frame[1] - frame[0]:g} frames "
                      f"over frames {locs['frame'].min()} to "
                      f"{locs['frame'].max()}, {count.min()}-{count.max()} localizations/window; "
                      f"XY pixel/search {settings.pixelsize_nm:g}/{settings.max_drift_nm:g} nm; "
                      f"Z bin/search {settings.z_pixelsize_nm:g}/{settings.axial_max_drift_nm:g} nm; "
                      "200 nm axial tiles, zero lag included, ungrouped.")
        definition = ("Population RMS after subtracting each axis mean, one equal vote per "
                      "window centre. Same-data estimate; absolute error requires independent validation.")
        if not locs.metadata.get("drift_correction"):
            notes.append("Correction history unavailable in table metadata. Confirm input was corrected.")
        for note in notes:
            ctx.warn(note)

        def draw(ax):
            for axis, values in axes.items():
                ax.plot(frame, values, ".-", label=f"{axis.upper()} ({rms[axis]:.2f} nm RMS)")
            ax.set(xlabel="Window centre (frame)", ylabel="Centred displacement (nm)", title=TITLE)
            ax.legend()

        if settings.png_path:
            from matplotlib.figure import Figure
            fig = Figure(figsize=(7, 4), layout="constrained")
            draw(fig.subplots())
            fig.savefig(settings.png_path, dpi=300)
        if settings.csv_path:
            with open(settings.csv_path, "w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["metric", "parameters", "definition", "notes", "frame", "n_locs",
                                 *(f"d{a}_nm" for a in axes), *(f"RMS_{a}_nm" for a in rms)])
                for i, centre in enumerate(frame):
                    writer.writerow([TITLE, parameters, definition, " ".join(notes), centre, count[i],
                                     *(v[i] for v in axes.values()), *rms.values()])
        return Result(title=TITLE, text="\n".join([TITLE, summary, parameters, definition, *notes]),
                      plot=Plot(draw, size=(7, 4)), settings=settings,
                      data=dict(frame=frame, count=count, displacement_nm=axes, rms_nm=rms))
