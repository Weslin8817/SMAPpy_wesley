"""Independent bead splines and a 561-to-647 affine in fitted emitter coordinates."""
from dataclasses import dataclass
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import h5py
import numpy as np
from scipy.spatial import cKDTree

from .core import build_calibration, calibrate
from .sequential_input import pair_files, read_stack
from ..io.calibration import microscope_differences
from ..transformation import Transformation, save_transformation

CHANNELS = ("647", "561")
NAMES = ("647_calibration.h5", "561_calibration.h5", "561_to_647_transformation.h5")


def inspect_pairs(pairs, dz_nm=None, pixel_nm=None, descending=False, shared_start=False, *,
                  microscope=None, nd2_t_as_z=False):
    stacks = {ch: [] for ch in CHANNELS}
    first = None
    for field, pair in pairs.items():
        for ch in CHANNELS:
            stack = read_stack(pair[ch], dz_nm, pixel_nm, descending, microscope=microscope,
                               nd2_t_as_z=nd2_t_as_z)
            if dz_nm is not None and not np.isclose(dz_nm, stack.dz, rtol=.02, atol=.1):
                raise ValueError(f"{stack.source}: requested Z step differs from recorded {stack.dz:g} nm")
            stack.axes.update(channel=ch, field=field)
            if first is None:
                first = stack
            if (stack.images.shape != first.images.shape or stack.images.dtype != first.images.dtype
                    or not np.allclose(stack.axes["pixel_nm_xy"], first.axes["pixel_nm_xy"])
                    or not np.isclose(stack.dz, first.dz, rtol=.02, atol=.1)):
                raise ValueError(f"{stack.source}: image dimensions, dtype, pixel size or Z step differs "
                                 f"from {first.source}")
            for previous in stacks[ch]:
                differences = microscope_differences(previous.axes["microscope"], stack.axes["microscope"])
                if {previous.axes["em_on"], stack.axes["em_on"]} == {True, False}:
                    differences.append("EM readout orientations differ")
                if differences:
                    raise ValueError(f"{ch}: {previous.source} and {stack.source}: {', '.join(differences)}")
            stacks[ch].append(stack)
        a, b = (stacks[ch][-1] for ch in CHANNELS)
        if a.roi is not None and b.roi is not None and a.roi != b.roi:
            raise ValueError(f"Field {field}: the two acquisition ROIs differ")
        if shared_start and not (a.axes["absolute_z"] and b.axes["absolute_z"]):
            anchor, other = (b, a) if b.axes["absolute_z"] else (a, b)
            def first_z(stack):
                return stack.z_nm[-1 if stack.axes["descending"] else 0]
            offset = float(first_z(anchor) - first_z(other))
            other.z_nm = other.z_nm + offset
            other.axes["shared_start_offset_nm"] = offset
        elif a.axes["absolute_z"] != b.axes["absolute_z"]:
            raise ValueError(f"Field {field}: cannot compare absolute and relative Z origins. "
                             "If both scans began at the same objective height, select 'shared first plane'.")
        if max(a.z_nm[0], b.z_nm[0]) >= min(a.z_nm[-1], b.z_nm[-1]):
            raise ValueError(f"Field {field}: the two objective Z scans do not overlap")
    return stacks


def landmarks(result, stacks, common_z):
    """Where each accepted bead would fit at the SAME objective plane in its field.

    The native template moves a cut bead by (+sz,+sy,+sx). Fitting the original
    at plane k therefore returns XY = cut centre - (sx,sy) and spline index
    k + sz, adjusted for the two crops. The spline converts this to emitter Z.
    """
    points = {}
    cal = result.calibration
    for i in np.flatnonzero(result.accepted):
        row = result.beads.records[i]
        si = row["stack"]
        stack = stacks[si]
        field = stack.axes["field"]
        sz, sy, sx = result.shifts[i]
        plane = (common_z[field] - stack.z_nm[0]) / stack.dz
        z = cal.z_index_to_nm(plane + sz - row["start_plane"] - result.z_crop_start)
        xy = (np.array([row["x_px"] - sx, row["y_px"] - sy]) * stack.axes["pixel_nm_xy"])
        points.setdefault(field, []).append((int(i), [*xy, float(z)]))
    return points


def match_beads(reference, moving, radius_nm):
    if not np.isfinite(radius_nm) or radius_nm <= 0:
        raise ValueError("Matching radius must be positive and finite")
    ids, source, target = [], [], []
    for field in sorted(reference.keys() & moving.keys()):
        rid, r = zip(*reference[field])
        mid, m = zip(*moving[field])
        tree = cKDTree(np.asarray(r)[:, :2])
        candidates = tree.query_ball_point(np.asarray(m)[:, :2], radius_nm)
        # Both endpoints must have just one neighbour; an ambiguous bead is omitted.
        counts = np.bincount([j for js in candidates for j in js], minlength=len(r))
        for i, js in enumerate(candidates):
            if len(js) == 1 and counts[js[0]] == 1:
                j = js[0]
                ids.append((field, mid[i], rid[j]))
                source.append(m[i])
                target.append(r[j])
    if len(ids) < 3:
        raise ValueError(f"Only {len(ids)} unambiguous bead pairs; need at least 3. "
                         "Review detection settings, fields and XY matching radius.")
    return np.asarray(ids), np.asarray(source), np.asarray(target)


def fit_map(source, target, fields=None):
    """Robust XY affine for well-spread beads, translation for sparse support.

    A coverslip at one height cannot independently constrain axial magnification
    or XY/Z shear. Both native splines already use the measured objective step.
    """
    source, target = np.asarray(source, float), np.asarray(target, float)
    if (source.shape != target.shape or source.ndim != 2 or source.shape[1] != 3 or len(source) < 3
            or not np.isfinite([source, target]).all()):
        raise ValueError("Registration needs at least three finite paired XYZ coordinates")
    if fields is not None:
        fields = np.asarray(fields)
        if fields.shape != (len(source),):
            raise ValueError("Each bead pair needs one field number")
    keep = np.ones(len(source), bool)
    for _ in range(6):
        s, t = source[keep], target[keep]
        centre = s[:, :2].mean(0)
        xy = s[:, :2] - centre
        singular = np.linalg.svd(xy, compute_uv=False)
        affine = len(s) >= 6 and singular[1] > .02 * singular[0]
        m = np.eye(4)
        if affine:
            m[:2, :2] = np.linalg.lstsq(xy, t[:, :2] - t[:, :2].mean(0), rcond=None)[0].T
            m[:2, 3] = t[:, :2].mean(0) - m[:2, :2] @ centre
        else:
            m[:2, 3] = np.median(t[:, :2] - s[:, :2], axis=0)
        m[2, 3] = np.median(t[:, 2] - s[:, 2])
        residual = target - (source @ m[:3, :3].T + m[:3, 3])
        centre_error = np.median(residual[keep], axis=0)
        deviation = np.abs(residual - centre_error)
        if fields is not None:
            # Reject anomalous beads, not a whole field with a different focus.
            # Keeping field-wide changes is essential for the held-out check below.
            for field in np.unique(fields[keep]):
                rows = (fields == field) & keep
                deviation[rows, 2] = np.abs(residual[rows, 2] - np.median(residual[rows, 2]))
        spread = 1.4826 * np.median(deviation[keep], axis=0)
        new = keep & np.all(deviation <= np.maximum(1., 4 * spread), axis=1)
        if new.sum() < 3 or np.array_equal(new, keep) or _ == 5:
            break
        keep = new
    if np.linalg.det(m[:2, :2]) <= 0 or np.linalg.cond(m[:2, :2]) > 50:
        raise ValueError("Degenerate XY map; review bead pairing and field coverage")
    origin = dict(source_channel="561", reference_channel="647", unit="nm",
                  coordinates="image-local XY and emitter Z", model="XY affine" if affine else "XY translation",
                  axial_model="translation; unit scale, no shear")
    # A focus change between sequential bead acquisitions can be larger than
    # the colour offset. Check whether the offset predicts an unseen field.
    if fields is not None:
        group = fields[keep]
        delta = (target-source)[keep, 2]
        if len(np.unique(group)) >= 3:
            errors = []
            for field in np.unique(group):
                held = group == field
                pred = np.median(delta[~held])
                errors.append([np.mean(delta[held]**2), np.mean((delta[held]-pred)**2)])
            baseline, corrected = np.sqrt(np.mean(errors, axis=0))
            origin.update(z_offset_candidate_nm=float(m[2, 3]), z_cv_baseline_rms_nm=float(baseline),
                          z_cv_translation_rms_nm=float(corrected))
            if corrected >= baseline:
                origin["axial_model"] = "identity; translation did not improve held-out fields"
                m[2, 3] = 0.
    return Transformation(matrix=m, description="561 to 647, XY and emitter Z in nm", origin=origin), keep


@dataclass
class Report:
    paths: list
    transformation: Transformation
    ids: np.ndarray
    before: np.ndarray
    after: np.ndarray
    inliers: np.ndarray
    psfs: dict
    counts: dict
    reasons: dict


def _publish(staged, paths, overwrite, work):
    # Stage on the destination volume. Keep previous results until every new file is ready.
    backups, installed = [], []
    try:
        for i, (src, dst) in enumerate(zip(staged, paths)):
            if overwrite and dst.is_file():
                backup = work / f"{i}.backup"
                dst.replace(backup)
                backups.append((backup, dst))
            if os.name == "nt":
                src.rename(dst)  # Windows rename fails if a file already exists
            else:
                os.link(src, dst)
            installed.append(dst)
    except BaseException:
        for dst in installed:
            dst.unlink()
        for backup, dst in backups:
            backup.replace(dst)
        raise


def calibrate_pairs(pairs, output, settings, radius_nm, *, names=NAMES, overwrite=False, progress=print,
                    pixel_nm=None, descending=False, shared_start=False, microscope=None, nd2_t_as_z=False,
                    stacks=None, detected=None, excluded=None, omit_from_map=None):
    output = Path(output)
    if (len(names) != 3 or len({s.casefold() for s in names}) != 3
            or any(Path(s).name != s or Path(s).suffix.lower() not in (".h5", ".hdf5") for s in names)):
        raise ValueError("Choose three different HDF5 file names within the output directory")
    paths = [output / s for s in names]
    if not overwrite and any(p.exists() for p in paths):
        raise FileExistsError("Calibration output exists. Change the output name/directory or confirm replacement.")
    if stacks is None:
        stacks = inspect_pairs(pairs, settings.dz_nm, pixel_nm, descending, shared_start,
                               microscope=microscope, nd2_t_as_z=nd2_t_as_z)
    first = stacks["647"][0]
    common_z = {field: .5 * (max(a.z_nm[0], b.z_nm[0]) + min(a.z_nm[-1], b.z_nm[-1]))
                for field, a, b in zip(pairs, stacks["647"], stacks["561"])}
    run_id = str(uuid4())
    geometry = dict(pixel_nm_xy=first.axes["pixel_nm_xy"], image_shape_yx=list(first.images.shape[1:]))
    sensors = {}
    for ch, channel_stacks in stacks.items():
        sensor = {}
        for stack in channel_stacks:
            recorded = dict(stack.axes.get("sensor_geometry", {}))
            if stack.roi is not None:
                recorded["roi_xywh"] = list(stack.roi)
            for key, value in recorded.items():
                if key in sensor and sensor[key] != value:
                    raise ValueError(f"{ch}: inconsistent calibration {key} across bead fields")
                sensor[key] = value
        sensors[ch] = sensor
    geometry["sensor_by_channel"] = sensors
    output.mkdir(parents=True, exist_ok=True)
    points, psfs, counts, reasons = {}, {}, {}, {}
    with TemporaryDirectory(dir=output) as temporary:
        work = Path(temporary)
        staged = [work / f"{i}.h5" for i in range(3)]
        for i, ch in enumerate(CHANNELS):
            def report(msg):
                progress(f"{ch}: {msg}")
            if detected is None:
                result = calibrate(stacks[ch], settings, progress=report)
            else:
                result = build_calibration(detected[ch], excluded[ch], progress=report)
            result.calibration.parameters.update(sequential_id=run_id, channel=ch, **geometry)
            scopes = [stack.axes["microscope"] for stack in stacks[ch]]
            if all(scopes):
                result.calibration.parameters["microscope"] = scopes[0]
            em_states = {stack.axes["em_on"] for stack in stacks[ch]}
            result.calibration.em_on = em_states.pop() if len(em_states) == 1 else None
            result.save(staged[i], overwrite=True)  # private staging file
            points[ch] = landmarks(result, stacks[ch], common_z)
            if omit_from_map:
                points[ch] = {field: [p for p in rows if p[0] not in omit_from_map[ch]]
                              for field, rows in points[ch].items()}
                points[ch] = {field: rows for field, rows in points[ch].items() if rows}
            psfs[ch] = result.calibration.psf
            counts[ch] = (int(result.accepted.sum()), len(result.accepted))
            reasons[ch] = result.reasons
            del result
        ids, source, target = match_beads(points["647"], points["561"], radius_nm)
        tr, keep = fit_map(source, target, fields=ids[:, 0])
        tr.origin.update(sequential_id=run_id, match_radius_nm=radius_nm, **geometry)
        before, after = target-source, target-np.column_stack(tr.apply(*source.T))
        save_transformation(staged[2], tr, name="561 to 647")
        with h5py.File(staged[2], "a") as f:
            g = f.create_group("registration")
            g.attrs["pair_columns"] = "field,561_bead_id,647_bead_id"
            for k, v in dict(pairs=ids, source_nm=source, target_nm=target, inlier=keep,
                             before_nm=before, after_nm=after).items():
                g.create_dataset(k, data=v)
        progress(f"Saving two splines and registration from {keep.sum()} of {len(ids)} pairs")
        # Serialize publishers targeting overlapping names, including confirmed replacements.
        lock = output / ".sequential-calibration.lock"
        with lock.open("x"):
            pass
        try:
            _publish(staged, paths, overwrite, work)
        finally:
            lock.unlink()
    return Report(paths, tr, ids, before, after, keep, psfs, counts, reasons)
