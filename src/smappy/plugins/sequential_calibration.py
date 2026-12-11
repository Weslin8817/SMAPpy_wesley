"""Sequential two-colour bead calibration on the native Localize plugin form."""
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Optional

import numpy as np

from ..calibrate.core import CalibrationSettings
from ..calibrate.input import bead_file_filter
from ..calibrate.sequential import CHANNELS, NAMES, calibrate_pairs, inspect_pairs, pair_files
from ..calibrate.sequential_input import camera_resolution
from .. import microscope_db
from . import FormState, Notice, Plot, Plugin, Result, Stopped, param, register
from .fit import CameraSettings, _camera_choices


def _scope_label(scope):
    label = microscope_db.one_line(scope, short=True)
    return f"{label} (last used)" if scope and scope.get("fallback") else label


@dataclass
class SequentialCalibrationSettings:
    files: str = param("", label="paired image stacks", kind="open_files", file_filter=bead_file_filter("*.nd2 NDTiff.index"),
                       help="Select both channels from each field in one file dialog.")
    directory: str = param("", label="or input directory", kind="dir", help="Discover image acquisitions in this directory.")
    beads: CalibrationSettings = param(default_factory=CalibrationSettings, label="bead calibration")
    radius_nm: float = param(640., label="XY pairing radius", unit="nm", min=1.,
                             help="Maximum initial offset between corresponding beads. Ambiguous pairs are omitted.")
    output: str = param("", label="output directory", kind="dir", help="Save both splines and the map here.")
    name_647: str = param(NAMES[0], label="647 output name", kind="text", advanced=True,
                          help="HDF5 file name for the reference spline.")
    name_561: str = param(NAMES[1], label="561 output name", kind="text", advanced=True,
                          help="HDF5 file name for the moving channel spline.")
    name_map: str = param(NAMES[2], label="transformation name", kind="text", advanced=True,
                          help="HDF5 file name for the 561 to 647 map.")
    overwrite: bool = param(False, label="replace existing calibration files",
                            help="Confirm replacement of existing files at these three output names.")
    subdirectories: bool = param(True, label="search subdirectories", help="Include acquisitions in nested folders.")
    pixel_nm: Optional[float] = param(None, label="TIFF pixel size", unit="nm", min=.001,
                                     help="Square pixel size for acquisitions without a recorded lateral scale.")
    nd2_t_as_z: bool = param(False, label="read ND2 T axis as Z",
                             help="Enable when each single-channel TYX file contains one Z sweep. "
                                  "If Z positions are unavailable, enter the acquisition Z step and direction.")
    descending: bool = param(False, label="descending scan", advanced=True,
                             help="High-to-low acquisition order for TIFF pages or ND2 T frames "
                                  "when using a manual step without recorded scan direction.")
    shared_start: bool = param(False, label="shared first plane", advanced=True,
                               help="Align relative Z origins by the first acquired plane. Use only if both scans "
                                    "started at the same objective height.")
    microscope: CameraSettings = param(default_factory=CameraSettings, label="microscope",
                                       kind="microscope", collapsed=True)

    def pairs(self):
        if self.files and self.directory:
            raise ValueError("Choose files or one directory. Clear the other input.")
        files = self.files.strip()
        paths = json.loads(files) if files.startswith("[") else [files] if files else []
        return pair_files(paths or ([self.directory] if self.directory else []), recursive=self.subdirectories)


@register("Localize/Sequential 3D-2C PSF Calibration")
class SequentialCalibration(Plugin):
    """Build two independent bead splines and register 561 emitter coordinates to 647."""
    Settings = SequentialCalibrationSettings
    version = "3"
    changes_locs = False
    window = "sequential psf calibration"
    form_in_window = True
    preview_help = "Inspect the paired file names, image dimensions, pixel size and objective Z spacing."

    def describe(self, ctx, settings):
        hints = {"microscope": {"line": "microscope: no stacks"},
                 **{f"microscope.{key}": None for key in
                    ("microscope", "camera", "pixelsize_um", "pixelsize_y_um", "em_on",
                     "conversion", "offset", "emgain")}}
        state = FormState(hints=hints, choices={"microscope.microscope": microscope_db.choices(),
                                                "microscope.camera": _camera_choices()},
                          shown={"microscope.read_noise_e": False})
        try:
            pairs = settings.pairs()
            line = f"{len(pairs)} paired fields: " + ", ".join(map(str, pairs)) + ". Preview to inspect files."
            path = next(iter(pairs.values()))["647"]
            resolved = camera_resolution(path, settings.microscope, settings.pixel_nm)
            camera = resolved.camera_metadata()
            xy = camera.pixelsize_um_xy
            scope = camera.microscope
            title = f"microscope (647): {_scope_label(scope)}"
            if xy is not None:
                title += f" | {xy[0]*1000:g} × {xy[1]*1000:g} nm/px"
            hints.update({"microscope": {"line": title,
                                         "status": "missing" if xy is None else "fallback"
                                         if scope and scope.get("fallback") else "ok",
                                         "values": "missing: XY pixel size" if xy is None else "",
                                         "sources": {name: str(resolved.sources.get(key, "")) for name, key in
                                                     (("pixelsize_um", "pixelsize_um"), ("pixelsize_y_um", "pixelsize_um"),
                                                      ("em_on", "em_on"), ("conversion", "conversion"),
                                                      ("offset", "offset"), ("emgain", "emgain"))}},
                          "microscope.microscope": scope.get("name") if scope else None,
                          "microscope.camera": camera.camera_name, "microscope.em_on": camera.em_on,
                          "microscope.conversion": camera.conversion, "microscope.offset": camera.offset,
                          "microscope.emgain": camera.emgain,
                          "microscope.pixelsize_um": xy[0] if xy else None,
                          "microscope.pixelsize_y_um": xy[1] if xy else None})
            state.notice = Notice(line, kind="info")
        except (OSError, ValueError, ImportError) as error:
            state.notice = Notice(str(error))
        return state

    def preview(self, ctx, settings):
        pairs = settings.pairs()
        try:
            stacks = inspect_pairs(pairs, settings.beads.dz_nm, settings.pixel_nm, settings.descending,
                                   settings.shared_start, microscope=settings.microscope, nd2_t_as_z=settings.nd2_t_as_z)
        except (ValueError, OSError, ImportError) as error:
            ctx.warn(str(error))
            lines = [f"{field}: {pair['647'].name} / {pair['561'].name}" for field, pair in pairs.items()]
            return Result(text="\n".join([*lines, f"Acquisition check failed: {error}"]), settings=settings)
        return Result(text=self.stack_summary(pairs, stacks), settings=settings)

    @staticmethod
    def stack_summary(pairs, stacks):
        lines = []
        for i, (field, pair) in enumerate(pairs.items()):
            a = stacks["647"][i]
            lines.append(f"{field}: {pair['647'].name} / {pair['561'].name} | ZYX {a.images.shape}, "
                         f"{a.dz:.2f} nm/plane, XY {a.axes['pixel_nm_xy']} nm/px")
            for ch in CHANNELS:
                axes = stacks[ch][i].axes
                if axes.get("scan_axis") == "T":
                    order = "descending" if axes["descending"] else "ascending"
                    lines.append(f"  {ch}: ND2 T as Z, {order}, spacing from {axes['z_source']}")
                lines.append(f"  {ch}: {_scope_label(axes['microscope'])}, "
                             f"camera {axes['camera_name'] or 'unknown'}, pixel from {axes['pixel_source']}")
                gain = "off" if axes["em_on"] is False else axes["emgain"]
                lines.append(f"    conversion {axes['conversion'] if axes['conversion'] is not None else 'unknown'} e-/ADU, "
                             f"offset {axes['offset'] if axes['offset'] is not None else 'unknown'} ADU, "
                             f"EM gain {gain if gain is not None else 'unknown'}")
        return "\n".join(lines)

    def run(self, ctx, settings):
        if not settings.output:
            raise ValueError("Choose an output directory")

        def progress(text):
            if ctx.stopped:
                raise Stopped()
            ctx.report(text)

        report = self.calibrate(settings, progress)
        if report.transformation.origin["axial_model"].startswith("identity"):
            ctx.warn("A single Z offset did not predict the held-out fields. Z is kept on the native spline scale.")
        return self.result(report, settings)

    @staticmethod
    def calibrate(settings, progress, *, pairs=None, **selection):
        if not settings.output:
            raise ValueError("Choose an output directory")
        return calibrate_pairs(pairs if pairs is not None else settings.pairs(),
                            Path(settings.output), settings.beads, settings.radius_nm,
                            names=(settings.name_647, settings.name_561, settings.name_map),
                            overwrite=settings.overwrite, progress=progress, pixel_nm=settings.pixel_nm,
                            descending=settings.descending, shared_start=settings.shared_start,
                            microscope=settings.microscope, nd2_t_as_z=settings.nd2_t_as_z, **selection)

    @staticmethod
    def result(r, settings):
        before, after = (np.sqrt(np.mean(v[r.inliers]**2, axis=0)) for v in (r.before, r.after))
        text = [f"{ch}: {r.counts[ch][0]}/{r.counts[ch][1]} beads accepted" for ch in CHANNELS]
        info = r.transformation.origin
        text += [f"561 to 647: {r.inliers.sum()}/{len(r.ids)} matched pairs used; {info['model']}, Z {info['axial_model']}",
                 f"In-sample RMS X/Y/Z (nm): {before.round(1)} before, {after.round(1)} after"]
        if "z_cv_translation_rms_nm" in info:
            text.append(f"Leave-one-field-out axial RMS (nm), equal weight per field: "
                        f"{info['z_cv_baseline_rms_nm']:.1f} uncorrected, {info['z_cv_translation_rms_nm']:.1f} "
                        f"with translation (pooled candidate {info['z_offset_candidate_nm']:+.1f} nm)")
        if info["axial_model"].startswith("identity"):
            text.append("A single Z offset did not predict the held-out fields. Z is kept on the native spline scale.")
        text.extend(str(p) for p in r.paths)

        def psfs(figure):
            axes = figure.subplots(2, 2)
            for ch, (xy, xz) in zip(CHANNELS, axes):
                psf = r.psfs[ch]
                xy.imshow(psf[len(psf)//2], cmap="gray")
                xy.set_title(f"{ch} XY, centre plane")
                xz.imshow(psf[:, psf.shape[1]//2], cmap="gray", aspect="auto", origin="lower")
                xz.set(title=f"{ch} XZ", xlabel="X (px)", ylabel="Increasing objective Z (plane)")

        def registration(figure):
            for axis, label, i in zip(figure.subplots(1, 3), "XYZ", range(3)):
                for values, name in ((r.before, "before"), (r.after, "after")):
                    axis.scatter(r.ids[r.inliers, 0], values[r.inliers, i], s=9, label=name)
                axis.axhline(0, color="gray", lw=.7)
                axis.set(xlabel="Field number", ylabel=f"{label} residual (nm)")
                axis.legend()

        return Result(text="\n".join(text), settings=settings,
                      data={"saved": [str(p) for p in r.paths], "beads": r.counts,
                            "pairs": len(r.ids), "inliers": int(r.inliers.sum()),
                            "rms_before_nm": before.tolist(), "rms_after_nm": after.tolist()},
                      plots={"PSFs": Plot(psfs, panels=4), "Registration": Plot(registration, panels=3)})
