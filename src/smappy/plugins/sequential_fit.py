"""Fit two time intervals of one ND2 with independent native spline models."""
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np

from ..frametags import acquisition
from ..io.hdf5 import LocalizationWriter, save_images
from ..io.nd2 import is_nd2, open_nd2
from ..io import nd2
from ..live import camera_extent
from ..locs import Localizations
from ..pipeline import drive, provenance
from ..rawframes import RawFrameKeeper
from ..resources import frames_per_block
from ..transformation import load_transformation
from . import Notice, Result, param, register
from .fit import (_FitPlugin, _Reading, _Writing, _until, SplineFit, SplineModelSettings)


@dataclass
class Interval:
    start: int = param(0, label="first frame (included)", min=0, help="First global ND2 frame, counting from zero.")
    stop: int = param(15000, label="end frame (excluded)", min=1, help="First global frame after this channel.")
    calibration: str = param("", label="calibration", kind="open_file", file_filter="Spline calibration (*.h5 *.hdf5)",
                             help="The spline for this channel. When using a transformation, choose its matching spline.")


@dataclass
class SequentialModel:
    reference: Interval = param(default_factory=Interval, label="647 channel")
    moving: Interval = param(default_factory=lambda: Interval(15000, 30000), label="561 channel")
    transformation: str = param("", label="561 to 647 transformation", kind="open_file",
                                file_filter="Transformation (*.h5 *.hdf5)", help="Map from the paired bead calibration.")
    allow_gaps: bool = param(False, label="skip unassigned frames",
                             help="Allow leading, intermediate or trailing frames outside the two intervals.")
    apply_transformation: bool = param(True, label="Apply transformation",
                                       help="Register 561 to 647 when a transformation file is selected. "
                                            "An empty file field keeps native channel coordinates.")

    @property
    def transformation_path(self):
        return str(self.transformation or "").strip() if self.apply_transformation else ""

    def intervals(self, n):
        ordered = sorted([(self.reference.start, self.reference.stop, "647"),
                          (self.moving.start, self.moving.stop, "561")])
        for a, b, ch in ordered:
            if not (0 <= a < b <= n):
                raise ValueError(f"{ch}: interval [{a}, {b}) must be nonempty and within [0, {n})")
        if ordered[0][1] > ordered[1][0]:
            raise ValueError("The channel intervals overlap")
        missing = n - sum(b-a for a, b, _ in ordered)
        if missing and not self.allow_gaps:
            raise ValueError(f"{missing} unassigned frames. Adjust the intervals or enable 'skip unassigned frames'.")
        return ordered

    def for_channel(self, ch):
        return self.reference if ch == "647" else self.moving


@dataclass
class SequentialFitSettings(_Writing, _Reading):
    model: SequentialModel = field(default_factory=SequentialModel)


def _legacy_sensor(calibration, shape):
    """Older sequential splines retain the input paths in their HDF5 diagnostics."""
    with h5py.File(calibration) as f:
        sources = f.get("diagnostics/sources_json")
        rows = json.loads(sources[()]) if sources is not None else []
    sensors = []
    for row in rows:
        path = Path(row["path"])
        if not path.is_file() or not is_nd2(path):
            return {}
        with nd2._reader(path) as reader:
            if (reader.attributes.heightPx, reader.attributes.widthPx) != tuple(shape):
                raise ValueError(f"{path.name}: source dimensions differ from the saved bead calibration")
            sensors.append(nd2.sensor_geometry(reader))
    if not sensors:
        return {}
    for sensor in sensors[1:]:
        for key in sensor.keys() & sensors[0].keys():
            if sensor[key] != sensors[0][key]:
                raise ValueError(f"{Path(calibration).name}: inconsistent {key} across bead source files")
    return {k: v for k, v in sensors[0].items() if all(k in s for s in sensors)}


def _crop_offset(ch, interval, geometry, source, camera):
    shape = geometry["image_shape_yx"]
    if camera.pixelsize_nm_xy is None or not np.allclose(camera.pixelsize_nm_xy, geometry["pixel_nm_xy"]):
        raise ValueError(f"{ch}: movie XY pixel size must match the bead calibration")
    room = np.asarray(shape[::-1]) - source.shape[::-1]
    if np.any(room < 0):
        raise ValueError(f"{ch}: movie is larger than the bead calibration")
    sensors = geometry.get("sensor_by_channel", {})
    bead = sensors.get(ch, {})
    if ch not in sensors and np.any(room):
        bead = _legacy_sensor(interval.calibration, shape)
    movie = source.summary.get("ND2-SensorGeometry", {})
    for key in ("binning_xy", "camera_id", "camera_matrix"):
        if key in bead and key in movie:
            same = (np.allclose(bead[key], movie[key], atol=1e-5) if key == "camera_matrix"
                    else bead[key] == movie[key])
            if not same:
                raise ValueError(f"{ch}: movie {key} differs from bead calibration")
    if "roi_xywh" in bead and "roi_xywh" in movie:
        offset = np.subtract(movie["roi_xywh"][:2], bead["roi_xywh"][:2])
    elif np.any(room):
        missing = "movie" if "roi_xywh" not in movie else "bead calibration"
        raise ValueError(f"{ch}: missing camera ROI origin in {missing} metadata for cropped fitting")
    else:
        offset = np.zeros(2, dtype=int)
    if np.any(offset < 0) or np.any(offset > room):
        raise ValueError(f"{ch}: movie ROI extends outside the bead calibration")
    return offset


def prepare(settings, source, camera):
    m = settings.model
    tr = load_transformation(m.transformation_path) if m.transformation_path else None
    if tr is not None and (tr.kind != "affine" or tr.origin.get("source_channel") != "561"
                           or tr.origin.get("reference_channel") != "647" or not tr.origin.get("sequential_id")):
        raise ValueError("Expected a sequential 561 to 647 calibration transformation")
    models = {}
    offsets = {}
    for ch in ("647", "561"):
        spline = SplineModelSettings(calibration=m.for_channel(ch).calibration, focus="calibrated")
        model = spline.model(camera, roisize=settings.fit.roisize)
        params = model.calibration.parameters
        if params.get("sequential_id") and params.get("channel") != ch:
            raise ValueError(f"{ch}: calibration channel is {params.get('channel')}")
        if tr is not None and params.get("sequential_id") != tr.origin["sequential_id"]:
            raise ValueError(f"{ch}: calibration run differs from the transformation")
        geometry = tr.origin if tr is not None else params
        if geometry.get("sequential_id"):
            offsets[ch] = _crop_offset(ch, m.for_channel(ch), geometry, source, camera)
        models[ch] = model
    if tr is not None:
        # Conjugate the bead-image map into the movie's local coordinates.
        matrix = tr.matrix.copy()
        moving = offsets["561"] * camera.pixelsize_nm_xy
        reference = offsets["647"] * camera.pixelsize_nm_xy
        matrix[:3, 3] += matrix[:3, :2] @ moving
        matrix[:2, 3] -= reference
        tr = replace(tr, matrix=matrix, origin=dict(tr.origin, movie_crop_xy_px={
            ch: xy.tolist() for ch, xy in offsets.items()}))
    return models, tr


def label_block(block, ch, transform, chip_offset_nm):
    # Native localization precision and peak coordinates describe the raw measurement.
    # Only the fitted XYZ is registered. The map was estimated in image-local XY.
    if ch == "561" and transform is not None:
        ox, oy = chip_offset_nm
        x, y, z = transform.apply(block["x_nm"] - ox, block["y_nm"] - oy, block["z_nm"])
        for name, values in (("x_nm", x+ox), ("y_nm", y+oy), ("z_nm", z)):
            block.columns[name] = values.astype(block[name].dtype)
    block.columns["channel"] = np.full(len(block), 1 if ch == "647" else 2, dtype=np.int8)
    block.columns["wavelength_nm"] = np.full(len(block), int(ch), dtype=np.int16)


@register("Localize/Sequential Spline 3D 2C")
class SequentialFit(_FitPlugin):
    """Fit sequential 647 and 561 intervals with optional registration to 647."""
    version = "2"
    Settings = SequentialFitSettings
    channel_part = "none"
    part_runs = ()

    def describe(self, ctx, settings):
        state = super().describe(ctx, settings)
        for name in ("start", "stop", "live", "live_timeout"):
            state.shown[f"source.{name}"] = False
        state.shown["output.show_tags"] = False
        intervals = settings.model
        state.active["model.transformation"] = intervals.apply_transformation
        for key, ch in (("reference", "647"), ("moving", "561")):
            row = intervals.for_channel(ch)
            state.titles[f"model.{key}"] = f"{ch} channel [{row.start}, {row.stop})"
        if settings.source.path:
            try:
                n = self.movie(settings).n_frames
                intervals.intervals(n)
                coordinates = ("647 reference coordinates" if intervals.transformation_path
                               else "native channel coordinates")
                line = f"{n} ND2 frames, 0-based. Output in {coordinates}."
                kind = "info"
            except (OSError, ValueError, ImportError) as error:
                line = str(error)
                kind = "warning"
            state.notice = (Notice(line, kind=kind) if state.notice is None else
                            replace(state.notice, text=f"{line}\n{state.notice.text}"))
        return state

    @staticmethod
    def movie(settings):
        if not settings.source.path or not is_nd2(settings.source.path):
            raise ValueError("Choose a completed single-channel TYX Nikon ND2 movie")
        if settings.source.live or settings.channels.two or settings.source.start or settings.source.stop is not None:
            raise ValueError("Use a completed whole-frame movie and set both intervals in the model")
        return open_nd2(settings.source.path)

    def preview(self, ctx, settings, frame=0):
        intervals = settings.model.intervals(self.movie(settings).n_frames)
        for a, b, ch in intervals:
            if a <= frame < b:
                spline = SplineModelSettings(calibration=settings.model.for_channel(ch).calibration, focus="calibrated")
                result = SplineFit().preview(ctx, replace(settings, model=spline), frame)
                result.text = f"{ch} channel in original camera coordinates\n{result.text}"
                result.settings = settings
                return result
        raise ValueError(f"Frame {frame} is outside the selected channel intervals")

    def run(self, ctx, settings):
        src = settings.source
        source = self.movie(settings)
        intervals = settings.model.intervals(source.n_frames)
        camera = settings.camera.resolve(source)
        models, transform = prepare(settings, source, camera)
        if transform is not None and transform.origin["axial_model"].startswith("identity"):
            ctx.warn("The bead fields did not support a transferable axial offset. "
                     "561 Z uses the native spline scale; see the calibration's axial residuals.")
        finder = self.region_finder(settings, camera)
        path = settings.output.resolve(src.path)
        inputs = [src.path, settings.model.transformation, *(m.calibration.source for m in models.values())]
        if path and path.resolve() in {Path(p).resolve() for p in inputs if p}:
            raise ValueError("The localization output would replace an input file")
        chunk = frames_per_block(src.chunk, source.shape, read_ahead=2)
        raw = RawFrameKeeper(settings.output.raw_frames, intervals[0][0], intervals[-1][1])
        table = Localizations()
        chip_offset = np.asarray(camera.roi_offset) * camera.pixelsize_nm_xy if transform is not None else None
        stats = {}
        record = {"source": str(src.path), "camera": camera.to_dict(), "acquisition": acquisition(source),
                  "chromatic_correction_applied": transform is not None,
                  "channel_wavelength_nm": {"1": 647, "2": 561},
                  "frame_ranges": {ch: [a, b] for a, b, ch in intervals},
                  "warnings": list(ctx.warnings),
                  "channel_fits": {ch: provenance(camera, finder, m, settings.fit, source=src.path)
                                   for ch, m in models.items()}}
        if transform is not None:
            record.update(reference_channel="647", transformation=transform.to_dict())
        ctx.emit("start", {"extent": camera_extent(camera, source.shape), "path": path})
        with TemporaryDirectory(dir=path.parent) if path else nullcontext() as work:
            staged = Path(work) / "locs.h5" if path else None
            with LocalizationWriter(staged, record) if path else nullcontext() as writer:
                for a, b, ch in intervals:
                    if ctx.stopped:
                        break
                    engine = self.engine(settings, camera, finder, models[ch])
                    def sink(block):
                        label_block(block, ch, transform, chip_offset)
                        if not table.columns:
                            table.metadata.update(block.metadata)
                        table.extend(block)
                        if writer is not None:
                            writer.append(block)
                        ctx.emit("block", block)

                    def progress(engine):
                        n = engine.stats["frames"]
                        ctx.report(f"{ch}: {n}/{b-a} frames, {engine.stats['localizations']} localizations")
                        ctx.emit("fitted", {"frames": a+n, "localizations": len(table), "behind": 0})

                    blocks = raw.watch(_until(source.frames(chunk=chunk, start=a, stop=b), ctx.stop))
                    drive(engine, blocks, sink=sink, progress=progress)
                    stats[ch] = dict(engine.stats)
                total_frames = sum(s["frames"] for s in stats.values())
                record.update(channel_stats=stats, stats={"frames": total_frames, "localizations": len(table)},
                              stopped=ctx.stopped)
                if writer is not None:
                    writer.set_metadata(record)
            image = raw.image(camera, source=str(src.path))
            if path:
                if image is not None:
                    save_images(staged, [image])
                staged.replace(path)
        table.metadata.update(record)
        coordinates = "647 reference coordinates" if transform is not None else "native channel coordinates"
        return Result(locs=table.compact(), text=f"{len(table)} localizations from {total_frames} frames in "
                      f"{coordinates}" + (f", saved to {path}" if path else ""), data={"stats": record["stats"]},
                      settings=settings, written=str(path) if path else None, saved=path is not None,
                      stopped=ctx.stopped, images=[image] if image is not None else [])
