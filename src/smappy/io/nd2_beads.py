"""Single-colour Nikon Z sweeps, in increasing objective Z for bead calibration."""
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .nd2 import _reader, camera_header, sensor_geometry


def acquisition_kind(path):
    """Classify a single sweep or time series from its axes, without reading pixels."""
    with _reader(path) as reader:
        sizes = reader.sizes
        axes = {axis for axis, size in sizes.items() if size > 1 and axis not in ("Y", "X")}
        count = int(reader.attributes.sequenceCount)
        if not reader.is_rgb:
            for axis, kind in (("Z", "stack"), ("T", "movie")):
                if axes == {axis} and sizes[axis] == count:
                    return kind, count
        return None, count


def camera_source(path):
    """A metadata-only source for the existing microscope and camera resolver."""
    with _reader(path) as reader:
        summary, values = camera_header(reader)
    return SimpleNamespace(summary=summary, camera_values=values, mm_metadata={})


@dataclass
class _Planes:
    path: Path
    shape: tuple
    dtype: np.dtype
    descending: bool

    def __len__(self):
        return self.shape[0]

    def _read(self, indices, dtype=None):
        out = np.empty((len(indices), *self.shape[1:]), dtype=dtype or self.dtype)
        with _reader(self.path) as reader:
            for dest, z in enumerate(indices):
                i = len(self) - 1 - int(z) if self.descending else int(z)
                frame = np.asarray(reader.read_frame(i))
                if frame.shape != self.shape[1:] or frame.dtype != self.dtype:
                    raise ValueError(f"{self.path.name}: plane {i} has inconsistent dimensions or dtype")
                out[dest] = frame
        return out

    def __getitem__(self, key):
        key = key if isinstance(key, tuple) else (key,)
        z = np.arange(len(self))[key[0]]
        if np.ndim(z) == 0:
            return self._read([z])[0][key[1:]]
        return self._read(z)[(slice(None),) + key[1:]]

    def __array__(self, dtype=None, copy=None):
        return self._read(range(len(self)), dtype)


def read_stack(path, pixel_nm_xy=None, *, min_planes=11, require_xy=True, dz_nm=None,
               nd2_t_as_z=False, fallback_dz_nm=None, descending=False):
    """Read one sweep. Sequential calibration requires calibrated XY and at least 11 planes."""
    from ..calibrate.input import BeadStack

    path = Path(path)
    if dz_nm is not None and (not np.isfinite(dz_nm) or dz_nm <= 0):
        raise ValueError("dz_nm must be positive and finite")
    with _reader(path) as reader:
        sizes = reader.sizes
        axis = "T" if nd2_t_as_z and "Z" not in sizes and "T" in sizes else "Z"
        nz = sizes.get(axis, 0)
        if (reader.is_rgb or nz < min_planes or reader.attributes.sequenceCount != nz
                or any(n != 1 for name, n in sizes.items() if name not in (axis, "Y", "X"))):
            raise ValueError(f"{path.name}: expected one single-channel ZYX sweep (>={min_planes} planes), got {sizes}")
        if pixel_nm_xy is None:
            from ..metadata import pixel_sizes
            _, values = camera_header(reader)
            xy = pixel_sizes(values.get("pixelsize_um"))
            if xy is not None:
                pixel_nm_xy = [v * 1000 for v in xy]
            elif require_xy:
                raise ValueError(f"{path.name}: missing calibrated XY pixel sizes")
        events = reader.events(orient="list")
        # NIS may report a constant mechanical stage Z in frame_metadata while a piezo scans.
        # Prefer the recorded physical coordinate. Check event-row alignment before using it.
        indices = np.asarray(events.get("Index", np.arange(nz)))
        def positions(key):
            if key not in events:
                return None
            values = np.asarray(events[key], float)
            if values.shape != (nz,) or not np.array_equal(indices, np.arange(nz)):
                raise ValueError(f"{path.name}: {key} rows do not match the Z planes")
            if not np.isfinite(values).all():
                raise ValueError(f"{path.name}: incomplete {key}")
            return values * 1000

        key = "Z Coord [µm]"
        z = positions(key)
        absolute = True
        if (z is None or np.ptp(z) < 1e-6) and hasattr(reader, "frame_metadata"):
            try:
                stage = [reader.frame_metadata(i).channels[0].position.stagePositionUm.z for i in range(nz)]
            except (AttributeError, IndexError, KeyError):
                stage = []
            if stage and all(v is not None and np.isfinite(v) for v in stage) and np.ptp(stage) > 1e-9:
                key = "frame stage Z"
                z = np.asarray(stage) * 1000
        if z is None or np.ptp(z) < 1e-6:
            absolute = False
            key = "Z-Series"
            z = positions(key)
            if z is None or np.ptp(z) < 1e-6:
                loop = next((e for e in reader.experiment if e.type == "ZStackLoop" and e.count == nz), None)
                params = loop.parameters if loop is not None else None
                step_nm = dz_nm
                if step_nm is None and params is not None and params.stepUm is not None:
                    step_nm = abs(params.stepUm) * 1000
                if axis == "T" and step_nm is None:
                    step_nm = fallback_dz_nm
                if step_nm is None or not np.isfinite(step_nm) or step_nm <= 0:
                    raise ValueError(f"{path.name}: no usable z spacing; supply dz_nm explicitly")
                z = np.arange(nz) * step_nm
                if params is not None:
                    key = "ZStackLoop"
                    z = (z - params.homeIndex * step_nm) * (1 if params.bottomToTop else -1)
                elif axis == "T":
                    key = "manual step"
                    if descending:
                        z = -z
        dz = np.diff(z)
        step = np.median(dz)
        if (not np.isfinite(dz).all() or step == 0 or np.any(dz * step <= 0)
                or (dz_nm is None and not np.allclose(dz, step, rtol=.02, atol=.1))):
            raise ValueError(f"{path.name}: nonmonotonic or uneven Z positions ({key})")
        if dz_nm is not None:
            key, absolute = "manual step", False
            z = np.arange(nz) * np.copysign(dz_nm, step)
        shape = (nz, reader.attributes.heightPx, reader.attributes.widthPx)
        planes = _Planes(path, shape, np.dtype(reader.dtype), step < 0)
        axes = dict(z_source=key, absolute_z=absolute, descending=bool(step < 0))
        geometry = sensor_geometry(reader)
        axes["sensor_geometry"] = geometry
        if axis == "T":
            axes["scan_axis"] = axis
        if pixel_nm_xy is not None:
            axes["pixel_nm_xy"] = list(pixel_nm_xy)
    roi = geometry.get("roi_xywh")
    return BeadStack(planes, z[::-1] if step < 0 else z, str(path), axes, tuple(roi) if roi else None)
