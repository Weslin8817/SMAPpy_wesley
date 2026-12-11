"""Discover and read single-colour calibration acquisitions in the native image formats."""
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
import json
import re
from xml.etree import ElementTree

import numpy as np
import tifffile

from .. import datasets
from ..images import _micromanager_pixelsize, _pixelsize_from_tags, _unit_nm
from ..io.nd2_beads import read_stack as read_nd2
from ..io.tiff import _series_files
from .input import BeadStack, read_bead_stacks


_FIELD = re.compile(r"(?:^|[-_.])(647|561)[-_.](\d+)(?:_MMStack(?:_Pos\d+)?)?$", re.I)


def _stem(path):
    return path.name if path.is_dir() else re.sub(r"(?:\.ome)?\.[^.]+$", "", path.name, flags=re.I)


def _canonical(path):
    # An underscore followed by digits can be the field number itself
    # (beads_647_001.ome.tif) or an MM continuation (beads_647_001_1.ome.tif).
    if path.is_file() and not datasets.is_ndtiff(path.parent) and _FIELD.search(_stem(path)):
        return path
    return datasets.canonical(path)


def pair_files(paths, recursive=True):
    pairs = {}
    roots = []
    for item in paths:
        path = Path(item).expanduser()
        if path.is_file() and path.name.lower() == "ndtiff.index":
            path = path.parent
        if not path.exists() or (path.is_file() and datasets.kind_of(path) != "images"):
            raise ValueError(f"{item}: expected an image stack or NDTiff dataset")
        roots.append(path)
    for p in datasets.find(roots, "images", recursive=recursive, canonicalize=_canonical):
        if p.suffix.lower() in (".dcimg", ".mat") and p.is_file():
            raise ValueError(f"{p.name}: four-phase acquisition; select the 4Pi mode in PSF calibration")
        m = _FIELD.search(_stem(p)) or _FIELD.search(p.parent.name)
        if not m:
            raise ValueError(f"{p}: expected -647-number or -561-number in the acquisition or folder name")
        ch, field = m[1], int(m[2])
        pair = pairs.setdefault(field, {})
        if ch in pair:
            raise ValueError(f"Duplicate field {field}, {ch}: {pair[ch]} and {p}")
        pair[ch] = p
    if not pairs:
        raise ValueError("Choose paired image stacks or their directory")
    for field, pair in pairs.items():
        missing = {"647", "561"} - pair.keys()
        if missing:
            raise ValueError(f"Field {field}: missing {'/'.join(missing)} partner for {next(iter(pair.values())).name}")
    return dict(sorted(pairs.items()))


@dataclass
class _SeriesPlanes:
    path: Path
    shape: tuple
    dtype: np.dtype
    descending: bool

    def __array__(self, dtype=None, copy=None):
        # Let tifffile follow OME's IFD mapping and ImageJ's contiguous planes.
        with tifffile.TiffFile(self.path) as tf:
            data = tf.series[0].asarray().reshape(self.shape)
        return np.asarray(data[::-1] if self.descending else data, dtype=dtype)


def _length_nm(element, name):
    if name not in element.attrib:
        return None
    unit = element.get(name + "Unit", "µm")
    scale = _unit_nm(unit)
    if scale is None:
        raise ValueError(f"Unknown {name} length unit {unit!r}")
    return float(element.attrib[name]) * scale


def _ome_pixels(tf):
    if tf.ome_metadata:
        pixels = ElementTree.fromstring(tf.ome_metadata).find(".//{*}Pixels")
        if pixels is None:
            raise ValueError(f"{tf.filename}: missing OME Pixels metadata")
        return pixels


def _tiff_xy(tf, pixels):
    xy = None if pixels is None else [_length_nm(pixels, "PhysicalSize" + axis) for axis in "XY"]
    if xy is None or all(v is None for v in xy):
        x = _pixelsize_from_tags(tf.pages[0], tf)
        if x is not None:
            tags = tf.pages[0].tags
            yres = tags.get("YResolution")
            if yres is not None and min(yres.value) > 0:
                xn, xd = tags["XResolution"].value
                yn, yd = yres.value
                xy = [x, x * (xn/xd) / (yn/yd)]
    return xy


def _tiff_stack(path, tf, dz_nm, descending):
    if len(tf.series) != 1:
        raise ValueError(f"{path.name}: expected one monochrome Z stack per acquisition")
    series = tf.series[0]
    axes = "".join(a for a, n in zip(series.axes, series.shape) if n != 1)
    if axes not in ("ZYX", "IYX", "QYX"):
        raise ValueError(f"{path.name}: expected a single monochrome Z stack, got {series.axes} {series.shape}")
    shape = tuple(n for n in series.shape if n != 1)
    nz = shape[0]
    step = z = None
    pixels = _ome_pixels(tf)
    xy = _tiff_xy(tf, pixels)
    if pixels is not None:
        step = _length_nm(pixels, "PhysicalSizeZ")
        planes = pixels.findall("{*}Plane")
        if any("PositionZ" in plane.attrib for plane in planes):
            positions = {int(p.get("TheZ")): _length_nm(p, "PositionZ") for p in planes}
            if len(planes) != nz or set(positions) != set(range(nz)) or None in positions.values():
                raise ValueError(f"{path.name}: incomplete or duplicate OME plane Z positions")
            z = np.array([positions[i] for i in range(nz)])
    absolute = z is not None
    if not absolute:
        ij = tf.imagej_metadata or {}
        if step is None and ij.get("spacing") is not None and _unit_nm(ij.get("unit")):
            step = float(ij["spacing"]) * _unit_nm(ij["unit"])
        step = step if step is not None else dz_nm
        if step is None:
            raise ValueError(f"{path.name}: no physical Z spacing; enter the bead Z step (nm)")
        z = np.arange(nz) * step * (-1 if descending and step > 0 else 1)
    diffs = np.diff(z)
    if not np.isfinite(z).all() or not (np.all(diffs > 0) or np.all(diffs < 0)):
        raise ValueError(f"{path.name}: nonmonotonic objective Z positions")
    reverse = z[-1] < z[0]
    planes = _SeriesPlanes(path, shape, series.dtype, reverse)
    return BeadStack(planes, z[::-1] if reverse else z, str(path),
                     dict(pixel_nm_xy=xy, absolute_z=absolute, descending=bool(reverse),
                          z_source="OME PositionZ" if absolute else "relative step"))


def camera_resolution(path, settings, pixel_nm=None, recorded_xy=None):
    """Resolve only acquisition headers, including ZYX ND2 and individually numbered MM fields."""
    from ..camera_db import Source
    from ..io import nd2
    from ..io.ndtiff import open_ndtiff
    from ..io.tiff import _generic_values, camera_tags

    for size in (settings.pixelsize_um, settings.pixelsize_y_um):
        if size is not None and (not np.isfinite(size) or size <= 0):
            raise ValueError("Microscope pixel sizes must be positive and finite")
    source = SimpleNamespace(summary={}, mm_metadata={}, camera_values={})
    is_nd2 = nd2.is_nd2(path)
    if is_nd2:
        with nd2._reader(path) as reader:
            source.summary, source.camera_values = nd2.camera_header(reader)
    elif path.is_dir():
        source = open_ndtiff(path)
    else:
        with tifffile.TiffFile(path) as tf:
            first = tf.pages[0]
            if tf.is_micromanager or "MicroManagerMetadata" in first.tags:
                source.summary = (tf.micromanager_metadata or {}).get("Summary", {})
                tag = first.tags.get("MicroManagerMetadata")
                md = tag.value if tag is not None else {}
                source.mm_metadata = json.loads(md) if isinstance(md, str) else md
                source.camera_values = None
            elif recorded_xy is None:
                recorded_xy = _tiff_xy(tf, _ome_pixels(tf))
    if getattr(source, "camera_values", None) is None:
        tags = camera_tags(source)
        source.camera_values = _generic_values(tags)
        # MM's generic reader assumes conventional readout when no port was recorded.
        # A calibration only records an orientation if the files or the user identify it.
        device = source.camera_values.get("camera_name")
        if not any(tags.get(f"{device}-{key}") for key in ("Port", "Output_Amplifier")):
            source.camera_values.pop("em_on", None)
        if recorded_xy is None and (size := _micromanager_pixelsize(tags)) is not None:
            recorded_xy = [size, size]
    if recorded_xy and all(v is not None for v in recorded_xy):
        source.camera_values["pixelsize_um"] = [v / 1000 for v in recorded_xy]

    resolved = settings.resolution(source)
    xy = resolved.camera_metadata().pixelsize_nm_xy
    if xy is None and not is_nd2 and pixel_nm is not None:
        xy = [v if v is not None else pixel_nm for v in (recorded_xy or [None, None])]
        resolved = resolved.overlaid_with({"pixelsize_um": [v / 1000 for v in xy]},
                                          Source("user", "TIFF pixel size fallback"))
    if settings.pixelsize_y_um is not None and settings.pixelsize_um is None:
        x_nm = xy[0] if xy else recorded_xy[0] if recorded_xy else None
        if x_nm is not None:
            resolved = resolved.overlaid_with({"pixelsize_um": [x_nm / 1000, settings.pixelsize_y_um]},
                                              Source("user", "Y pixel size override"))
    return resolved


def read_stack(path, dz_nm=None, pixel_nm=None, descending=False, *, microscope=None, nd2_t_as_z=False):
    from ..plugins.fit import CameraSettings

    settings = microscope or CameraSettings()
    is_nd2 = path.suffix.lower() == ".nd2" and path.is_file()
    recorded_xy = None
    if not is_nd2:
        stack = _read_tiff(path, dz_nm, descending)
        recorded_xy = stack.axes.get("pixel_nm_xy")
    resolved = camera_resolution(path, settings, pixel_nm, recorded_xy)
    camera = resolved.camera_metadata()
    xy = camera.pixelsize_nm_xy
    if xy is None or not np.isfinite(xy).all() or min(xy) <= 0:
        raise ValueError(f"{path.name}: missing or invalid XY pixel size; set the pixel size under microscope")
    if is_nd2:
        stack = read_nd2(path, pixel_nm_xy=xy, nd2_t_as_z=nd2_t_as_z,
                         fallback_dz_nm=dz_nm, descending=descending)
    stack.axes.update(pixel_nm_xy=list(xy), pixel_source=str(resolved.sources["pixelsize_um"]),
                      microscope=camera.microscope, camera_name=camera.camera_name, em_on=camera.em_on,
                      conversion=camera.conversion, offset=camera.offset, emgain=camera.emgain)
    return stack


def _read_tiff(path, dz_nm, descending):
    series_files = None
    if path.is_dir():
        native = True  # NDTiff
    else:
        with tifffile.TiffFile(path) as tf:
            native = tf.is_micromanager or "MicroManagerMetadata" in tf.pages[0].tags
            if native:
                series_files = _series_files(path, stem=_stem(path))
            else:
                stack = _tiff_stack(path, tf, dz_nm, descending)
    if native:
        stacks = read_bead_stacks(path, dz_nm, with_geometry=True, series_files=series_files)
        if len(stacks) != 1:
            raise ValueError(f"{path.name}: expected one colour, position and Z sweep, found {len(stacks)} stacks")
        stack = stacks[0]
    if len(stack.z_nm) < 11 or not np.allclose(np.diff(stack.z_nm), stack.dz, rtol=.02, atol=.1):
        raise ValueError(f"{path.name}: expected at least 11 uniformly spaced objective Z planes")
    return stack
