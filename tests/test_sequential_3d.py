"""Sequential calibration, constrained registration and full fitting through the ND2 adapter."""
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace as NS

import h5py
import numpy as np
import pytest

from smappy.calibrate.core import CalibrationSettings
from smappy.calibrate.sequential import NAMES, fit_map, match_beads, pair_files
from smappy.io import nd2, nd2_beads
from smappy.io.hdf5 import load_localizations
from smappy.plugins import Context
from smappy.plugins.fit import (CameraSettings, DetectionSettings, OutputSettings, SourceSettings,
                                SplineFit, SplineFitSettings, SplineModelSettings)
from smappy.plugins.sequential_calibration import SequentialCalibration, SequentialCalibrationSettings
from smappy.plugins.sequential_fit import Interval, SequentialFit, SequentialFitSettings, SequentialModel
from smappy.simulate import bead_stacks
from smappy.transformation import load_transformation


def test_nd2_sensor_window_is_read_in_image_pixels():
    camera = {"ROI": dict(Left=32, Top=40, Right=544, Bottom=552)}
    sample = {"a0": {"pCameraSetting": camera}}
    picture = {"sPicturePlanes": {"sSampleSetting": sample}}
    reader = NS(attributes=NS(widthPx=256, heightPx=256), text_info={"capturing": "Binning: 2x2"},
                unstructured_metadata=lambda **_: {"ImageMetadataSeqLV|0": {"SLxPictureMetadata": picture}})
    assert nd2.sensor_geometry(reader)["roi_xywh"] == [16, 20, 256, 256]
    camera["ROI"]["Right"] = 512
    assert "roi_xywh" not in nd2.sensor_geometry(reader)


@pytest.mark.parametrize("offset", [(128, 128), (24, 210)])
def test_registered_crop_matches_full_frame(offset, monkeypatch):
    from smappy.plugins import sequential_fit as fit
    from smappy.transformation import Transformation

    px = np.array([100., 160.])
    sensors = {"561": {"roi_xywh": [6, 14, 512, 512]}, "647": {"roi_xywh": [10, 20, 512, 512]}}
    geometry = dict(sequential_id="pair", pixel_nm_xy=px, image_shape_yx=[512, 512],
                    source_channel="561", reference_channel="647", sensor_by_channel=sensors)
    matrix = np.eye(4)
    matrix[:2] = [[1.01, .04, 0., -70.], [-.03, .99, 0., 120.]]
    tr = Transformation(matrix=matrix, origin=geometry)
    monkeypatch.setattr(fit, "load_transformation", lambda _: tr)
    monkeypatch.setattr(fit.SplineModelSettings, "model", lambda self, *a, **kw: NS(
        calibration=NS(parameters=dict(sequential_id="pair", channel=self.calibration))))
    settings = SequentialFitSettings()
    settings.model.transformation = "map.h5"
    settings.model.reference.calibration = "647"
    settings.model.moving.calibration = "561"
    movie_origin = np.array(offset) + [6, 14]
    source = NS(shape=(256, 256), summary={"ND2-SensorGeometry": {"roi_xywh": [*movie_origin, 256, 256]}})
    camera = NS(pixelsize_nm_xy=px)
    _, mapped = fit.prepare(settings, source, camera)
    local = np.array([52, 94]) * px
    expected = np.asarray(tr.apply(*(local + offset * px), 10.))[:2] + [10, 20] * px
    result = np.asarray(mapped.apply(*local, 10.))[:2] + movie_origin * px
    np.testing.assert_allclose(result, expected)
    source.summary.clear()
    with pytest.raises(ValueError, match="missing camera ROI"):
        fit.prepare(settings, source, camera)
    source.summary["ND2-SensorGeometry"] = {"roi_xywh": [267, 128, 256, 256]}
    with pytest.raises(ValueError, match="outside"):
        fit.prepare(settings, source, camera)
    with pytest.raises(ValueError, match="pixel size"):
        fit.prepare(settings, source, NS(pixelsize_nm_xy=[160, 160]))


def test_mixed_nd2_ome_and_split_mm_calibration(tmp_path, acquisitions):
    import tifffile
    inputs = []
    for field in (1, 2):
        inputs.append(tmp_path/f"beads-647-{field}.nd2")
        frames, z = acquisitions[tmp_path/f"beads-561-{field}.nd2"]
        if field == 1:
            path = tmp_path/"beads_561_001.ome.tiff"
            tifffile.imwrite(path, frames, photometric="minisblack", ome=True,
                             metadata={"axes": "ZYX", "PhysicalSizeX": .1, "PhysicalSizeY": .1,
                                       "Plane": {"PositionZ": (z/1000).tolist()}})
            inputs.append(path)
        else:
            # Multiple selected files may be parts of ONE numbered field.
            for i, indices in enumerate(np.array_split(np.arange(len(z)), 2)):
                path = tmp_path/("beads_561_002" + ("_1" if i else "") + ".ome.tiff")
                with tifffile.TiffWriter(path, ome=False) as writer:
                    for j in indices:
                        md = json.dumps(dict(SliceIndex=int(j), ZPositionUm=z[j]/1000, PixelSizeUm=.1))
                        writer.write(frames[j], metadata=None, extratags=[(51123, "s", len(md)+1, md, False)])
                inputs.append(path)
    cfg = SequentialCalibrationSettings(files=json.dumps(list(map(str, inputs))), output=str(tmp_path/"out"),
                                        beads=CalibrationSettings(roi_size=19), radius_nm=500.)
    assert list(cfg.pairs()) == [1, 2]
    assert cfg.pairs()[2]["561"].name == "beads_561_002.ome.tiff"
    plugin = SequentialCalibration()
    assert "100.0" in plugin.preview(Context(), cfg).text
    assert plugin.run(Context(), cfg).data["inliers"] >= 6
    mapped = load_transformation(Path(cfg.output)/NAMES[2]).apply(5200, 4200, 80)
    np.testing.assert_allclose(mapped, [5000, 4300, 0], atol=20.)


def test_plain_tiff_page_order_and_relative_origin(tmp_path, acquisitions):
    import tifffile
    from smappy.calibrate.sequential import inspect_pairs
    ref = tmp_path/"beads-647-1.nd2"
    frames, z = acquisitions[ref]
    path = tmp_path/"beads-561-1.TIFF"
    tifffile.imwrite(path, frames, photometric="minisblack")
    pairs = pair_files([ref, path])
    with pytest.raises(ValueError, match="Z step"):
        inspect_pairs(pairs)
    with pytest.raises(ValueError, match="pixel size"):
        inspect_pairs(pairs, dz_nm=40)
    with pytest.raises(ValueError, match="origins"):
        inspect_pairs(pairs, dz_nm=40, pixel_nm=100, descending=True)
    stacks = inspect_pairs(pairs, dz_nm=40, pixel_nm=100, descending=True, shared_start=True)
    moving = stacks["561"][0]
    np.testing.assert_array_equal(np.asarray(moving.images)[0], frames[-1])
    np.testing.assert_allclose(moving.z_nm, z[::-1])


def test_microscope_auto_and_manual_scale_reach_both_splines_and_map(tmp_path, acquisitions, monkeypatch):
    from smappy import config, microscope_db
    from smappy.io.calibration import load_spline_calibration

    monkeypatch.setenv("SMAPPY_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setattr(config, "_cache", {})
    scope = microscope_db.Microscope(name="Bead scope", identify={"Format": "Nikon ND2"},
                                     parameters={"pixel_nm": [110, 120]})
    monkeypatch.setattr(microscope_db, "_cache", microscope_db.MicroscopeDatabase([scope]))
    cfg = SequentialCalibrationSettings(directory=str(tmp_path), output=str(tmp_path / "cal"),
                                       beads=CalibrationSettings(roi_size=19))
    plugin = SequentialCalibration()
    state = plugin.describe(Context(), cfg)
    assert "Bead scope" in state.hints["microscope"]["line"]
    assert state.hints["microscope.pixelsize_y_um"] == pytest.approx(.120)
    assert "XY [110.0, 120.0]" in plugin.preview(Context(), cfg).text

    cfg.microscope = CameraSettings(microscope=scope.name, pixelsize_um=.14, pixelsize_y_um=.16,
                                    em_on=True, conversion=6.7, offset=0, emgain=100)
    state = plugin.describe(Context(), cfg)
    assert state.hints["microscope.conversion"] == 6.7
    assert state.hints["microscope.offset"] == 0
    assert state.hints["microscope.emgain"] == 100
    preview = plugin.preview(Context(), cfg).text
    assert "XY [140.0, 160.0]" in preview
    assert "conversion 6.7 e-/ADU, offset 0 ADU, EM gain 100" in preview
    plugin.run(Context(), cfg)
    for name in NAMES[:2]:
        cal = load_spline_calibration(Path(cfg.output) / name)
        assert cal.parameters["microscope"]["name"] == scope.name
        assert cal.parameters["pixel_nm_xy"] == [140, 160]
        assert cal.em_on
    tr = load_transformation(Path(cfg.output) / NAMES[2])
    assert tr.origin["pixel_nm_xy"] == [140, 160]
    np.testing.assert_allclose(tr.apply(52*140, 42*160, 80), [50*140, 43*160, 0], atol=25)


def test_imagej_spacing_and_movie_rejection(tmp_path):
    import tifffile
    from smappy.calibrate.sequential_input import read_stack
    data = np.zeros((13, 24, 31), np.uint16)
    p = tmp_path/"beads-561-1.tif"
    tifffile.imwrite(p, data, imagej=True, resolution=(10, 8),
                     metadata={"axes": "ZYX", "spacing": .025, "unit": "um"})
    stack = read_stack(p)
    np.testing.assert_allclose(stack.axes["pixel_nm_xy"], [100, 125])
    assert stack.dz == pytest.approx(25)
    movie = tmp_path/"movie-647-1.ome.tif"
    tifffile.imwrite(movie, data, ome=True, metadata={"axes": "TYX"})
    with pytest.raises(ValueError, match="monochrome Z stack"):
        read_stack(movie, dz_nm=25, pixel_nm=100)


def test_ndtiff_folder_index_and_member_are_one_stack(tmp_path):
    import struct
    from smappy.calibrate.sequential import inspect_pairs
    from smappy.io.ndtiff import SUMMARY_MARKER, SUMMARY_OFFSET
    paths = []
    for ch in ("647", "561"):
        folder = tmp_path/"day"/f"beads-{ch}-003"/"Full resolution"
        folder.mkdir(parents=True)
        summary = json.dumps({"z-step_um": -.02, "PixelSize_um": .1}).encode()
        blob = bytearray(SUMMARY_OFFSET) + struct.pack("<II", SUMMARY_MARKER, len(summary)) + summary
        index = bytearray()
        name = "Stack.tif"
        for z in range(13):
            axes = json.dumps({"z": z}).encode()
            frame = np.full((15, 17), z, np.uint16).tobytes()
            start = len(blob)
            blob += frame + b"{}"
            index += struct.pack("<I", len(axes)) + axes + struct.pack("<I", len(name)) + name.encode()
            index += struct.pack("<8I", start, 17, 15, 1, 0, start+len(frame), 2, 0)
        (folder/name).write_bytes(blob)
        (folder/"NDTiff.index").write_bytes(index)
        paths.extend([folder/name, folder/"NDTiff.index", folder])
    pairs = pair_files(paths)
    assert pairs == pair_files([tmp_path])
    with pytest.raises(ValueError, match="Choose paired"):
        pair_files([tmp_path], recursive=False)
    stacks = inspect_pairs(pairs)
    for ch in ("647", "561"):
        stack = stacks[ch][0]
        assert stack.axes["pixel_nm_xy"] == [100, 100] and stack.dz == pytest.approx(20)
        np.testing.assert_array_equal(np.asarray(stack.images)[:, 0, 0], np.arange(13)[::-1])


def test_pairing_and_ambiguous_beads(tmp_path):
    def file(name):
        p = tmp_path/name
        p.touch()
        return p
    a = file("test-647-01.ND2")
    with pytest.raises(ValueError, match="missing 561"):
        pair_files([a])
    b = file("test-561-1.nd2")
    assert pair_files([tmp_path]) == {1: {"647": a, "561": b}}
    with pytest.raises(ValueError, match="Duplicate"):
        pair_files([a, b, file("other-561-001.nd2")])
    with pytest.raises(ValueError, match="expected"):
        pair_files([file("test.tif")])
    ref = {2: [(i, [5*i, 0, 0]) for i in range(4)]}
    moving = {2: ref[2] + [(8, [.3, 0, 0])], 1: ref[2]}
    ids, _, _ = match_beads(ref, moving, 1.)
    assert ids.tolist() == [[2, i, i] for i in (1, 2, 3)]


def test_known_affine_and_axial_identifiability():
    rng = np.random.default_rng(41)
    s = rng.uniform(-10000, 10000, (60, 3))
    s[:, 2] = 0  # one coverslip cannot determine z scale
    m = np.array([[1.012, -.02, 0, 140], [.006, .993, 0, -75], [0, 0, 1, 32], [0, 0, 0, 1]])
    t = s @ m[:3, :3].T + m[:3, 3]
    fields = np.repeat(np.arange(3), 20)
    t[5] += 900
    tr, keep = fit_map(s, t, fields)
    assert keep.sum() == 59 and not keep[5]
    np.testing.assert_allclose(tr.matrix, m, atol=1e-9)
    # A changing inter-acquisition focus should not become a global Z correction.
    t[:, 2] = np.choose(fields, [-150., 80., 90.])
    tr, _ = fit_map(s, t, fields)
    assert tr.matrix[2, 3] == 0 and "held-out" in tr.origin["axial_model"]
    line = np.column_stack([np.arange(12), np.zeros((12, 2))])
    tr, _ = fit_map(line, line + [100, 8, -10])
    assert tr.origin["model"] == "XY translation"
    np.testing.assert_allclose(tr.matrix[:3, 3], [100, 8, -10])


@pytest.mark.parametrize("a,b,error", [((0, 4), (3, 7), "overlap"), ((0, 3), (4, 7), "unassigned"),
                                        ((1, 4), (4, 7), "unassigned"), ((0, 3), (3, 8), "within"),
                                        ((0, 0), (0, 7), "nonempty")])
def test_invalid_frame_ranges(a, b, error):
    with pytest.raises(ValueError, match=error):
        SequentialModel(Interval(*a), Interval(*b)).intervals(7)


def test_localize_forms_and_multiple_file_picker(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QApplication, QFileDialog
    from smappy import plugins
    from smappy.gui.params import SettingsForm
    from smappy.gui.microscope_form import MicroscopeForm
    from smappy.workspace import Workspace

    app = QApplication.instance() or QApplication([])
    tab = next(t for t in Workspace.default().tabs if t.name == "Localize")
    for cls in (SequentialCalibration, SequentialFit):
        assert cls.path in {i.plugin for i in tab.instances}
        assert plugins.get(cls.path) is cls
    fit_form = SettingsForm(SequentialFit.Settings, SequentialFit.specs())
    assert fit_form.value().model.intervals(30000) == [(0, 15000, "647"), (15000, 30000, "561")]
    cal_form = SettingsForm(SequentialCalibration.Settings, SequentialCalibration.specs())
    scope = cal_form.fields["microscope"]
    assert isinstance(scope, MicroscopeForm) and scope.lock.isChecked()
    cal_form.set(SequentialCalibrationSettings(microscope=CameraSettings(pixelsize_um=.13, pixelsize_y_um=.11)))
    assert not scope.lock.isChecked()
    assert cal_form.value().microscope.pixelsize_y_um == pytest.approx(.11)
    paths = [tmp_path/f"test-{ch}-001.nd2" for ch in ("647", "561")]
    for p in paths:
        p.touch()
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", lambda *args: ([str(p) for p in paths], ""))
    cal_form.fields["files"]._browse()
    assert cal_form.value().pairs() == {1: dict(zip(("647", "561"), paths))}
    assert app is QApplication.instance()


@pytest.fixture
def acquisitions(tmp_path, monkeypatch):
    data = {}
    class Reader:
        is_rgb = False
        experiment = ()
        dtype = np.dtype("uint16")

        def __init__(self, path):
            pixels, z = data[Path(path)]
            self.pixels, self.z = pixels, z
            n, h, w = pixels.shape
            self.sizes = {("T" if z is None else "Z"): n, "Y": h, "X": w}
            self.attributes = NS(sequenceCount=n, heightPx=h, widthPx=w, bitsPerComponentSignificant=16)
            self.metadata = NS(channels=[NS(volume=NS(axesCalibrated=(True, True, True)))])

        def voxel_size(self):
            return NS(x=.1, y=.1, z=.04)

        def events(self, orient):
            if self.z is None:
                return {}
            return {"Z Coord [µm]": self.z/1000, "Index": np.arange(len(self.z))}

        def read_frame(self, i):
            return self.pixels[i]

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

    monkeypatch.setattr(nd2, "_reader", Reader)
    monkeypatch.setattr(nd2_beads, "_reader", Reader)
    for ch in ("647", "561"):
        for field in (1, 2):
            (stack,), z = bead_stacks(1, seed=field, dz_nm=40, sigma_nm=130 if ch=="647" else 150)
            if ch == "561":
                stack = np.roll(stack, (-1, 2), axis=(1, 2))
                z = z+80  # scan centre 80 nm above 647 on the same physical axis
            p = tmp_path/f"beads-{ch}-{field}.nd2"
            p.touch()
            data[p] = stack[::-1], z[::-1]
    return data


def test_interactive_sequential_calibration(tmp_path, acquisitions, monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication
    from smappy.calibrate import sequential_window
    from smappy.calibrate.sequential_window import SequentialCalibrationWindow

    app = QApplication.instance() or QApplication([])
    cfg = SequentialCalibrationSettings(directory=str(tmp_path), output=str(tmp_path/"out"),
                                        beads=CalibrationSettings(roi_size=19))
    window = SequentialCalibrationWindow(cfg)

    def run(label):
        window.buttons[label].click()
        window.future.result(timeout=60)
        window._poll()

    run("Load stacks")
    a, b = window.browsers.values()
    a.file_slider.setValue(1)
    a.plane_slider.setValue(15)
    assert b.file_slider.value() == 1
    assert a.channel_stacks[1].z_nm[15] == b.channel_stacks[1].z_nm[b.plane_slider.value()]
    assert "conversion" in window.acquisitions.toPlainText()
    run("Detect beads")
    monkeypatch.setattr(sequential_window, "_detect", lambda *a: pytest.fail("redetected"))
    window.table.item(window.rows["561", 0], 6).setCheckState(Qt.Unchecked)
    row = window.rows["647", 1]
    window.table.item(row, 5).setCheckState(Qt.Unchecked)
    rec = window.detected["561"].records[2]
    x, y = rec["x_px"], rec["y_px"]
    window._region_changed([dict(kind="exclude", shape="rectangle",
                                 points=[[x-1,y-1],[x+1,y-1],[x+1,y+1],[x-1,y+1]])])
    run("Calibrate")
    report = window.report
    assert 0 not in report.ids[:, 1]
    assert report.reasons["561"][0] == "accepted"
    assert report.reasons["647"][1] == report.reasons["561"][2] == "manual exclusion"
    received = []
    window.use_files.connect(received.append)
    window.buttons["Use in Sequential fitter"].click()
    assert received == [report.paths]
    for path in report.paths:
        solo = tmp_path/("individual-" + path.name)
        path.rename(solo)
        viewer = window.inspect_file(solo)
        assert viewer.windowTitle() == solo.name
        viewer.close()
    window.close()
    assert app is QApplication.instance()


def test_nd2_grid_is_physical_and_reversed(tmp_path, acquisitions):
    path = next(iter(acquisitions))
    stack = nd2_beads.read_stack(path)
    assert stack.axes["descending"] and stack.dz == pytest.approx(40)
    np.testing.assert_array_equal(np.asarray(stack.images)[0], acquisitions[path][0][-1])
    acquisitions[path][1][3] += 85
    with pytest.raises(ValueError, match="nonmonotonic"):
        nd2_beads.read_stack(path)


@pytest.mark.parametrize("descending", [False, True])
def test_nd2_time_encoded_sweep(tmp_path, acquisitions, descending):
    from smappy.calibrate.sequential import inspect_pairs

    images = np.arange(161, dtype=np.uint16).reshape(161, 1, 1)
    for path in acquisitions:
        acquisitions[path] = images, None
    cfg = SequentialCalibrationSettings(directory=str(tmp_path), descending=descending)
    plugin = SequentialCalibration()
    assert "expected one single-channel ZYX" in plugin.preview(Context(), cfg).text
    cfg.nd2_t_as_z = True
    assert "no usable z spacing" in plugin.preview(Context(), cfg).text
    cfg.beads.dz_nm = 40
    assert "ND2 T as Z" in plugin.preview(Context(), cfg).text
    stack = inspect_pairs(cfg.pairs(), 40, descending=descending, nd2_t_as_z=True)["647"][0]
    assert stack.z_nm[-1] - stack.z_nm[0] == 160 * 40
    np.testing.assert_array_equal(np.asarray(stack.images), images[::-1] if descending else images)


def test_incompatible_pair_reports_files_and_publishes_nothing(tmp_path, acquisitions):
    p = next(iter(acquisitions))
    images, z = acquisitions[p]
    acquisitions[p] = images[:, 1:, :], z
    cfg = SequentialCalibrationSettings(directory=str(tmp_path), output=str(tmp_path/"out"))
    preview = SequentialCalibration().preview(Context(), cfg)
    assert all(path.name in preview.text for path in acquisitions)
    assert "dimensions" in preview.text
    with pytest.raises(ValueError, match="dimensions"):
        SequentialCalibration().run(Context(), cfg)
    assert not Path(cfg.output).exists()


@pytest.mark.parametrize("enabled,file_choice", [(True, "map"), (True, ""), (False, "map"), (False, "missing")])
def test_calibration_to_movie_to_saved_table(tmp_path, acquisitions, enabled, file_choice):
    files = list(acquisitions)
    output = tmp_path/"cal"
    cfg = SequentialCalibrationSettings(files=json.dumps([str(p) for p in files]), output=str(output),
                                        beads=CalibrationSettings(roi_size=19), radius_nm=500.)
    plugin = SequentialCalibration()
    assert all(p.name in plugin.preview(Context(), cfg).text for p in files)
    result = plugin.run(Context(), cfg)
    assert result.data["inliers"] >= 6
    with pytest.raises(FileExistsError):
        plugin.run(Context(), cfg)
    c647, c561, mapping = (output/p for p in NAMES)
    tr = load_transformation(mapping)
    with h5py.File(mapping) as f:
        g = f["registration"]
        assert set(g["pairs"][:, 0]) == {1, 2}
        np.testing.assert_allclose(np.column_stack(tr.apply(*g["source_nm"][:].T)),
                                   g["target_nm"][:]-g["after_nm"][:], atol=1e-6)
    mapped = tr.apply(5000+200, 4300-100, 80)
    np.testing.assert_allclose(mapped, [5000, 4300, 0], atol=20.)
    # A time movie from the two distinct PSFs at the SAME physical plane.
    movie = tmp_path/"movie.nd2"
    movie.touch()
    frames = []
    for ch in ("561", "647"):
        stack, z = acquisitions[tmp_path/f"beads-{ch}-1.nd2"]
        frames.extend(stack[np.argmin(abs(z-k))] for k in (-80, 0, 80))
    acquisitions[movie] = np.stack(frames), None
    source = SourceSettings(path=str(movie), chunk=2)
    camera = CameraSettings(offset=100, conversion=.5, em_on=False, emgain=1)
    detection = DetectionSettings(cutoff_mode="absolute", cutoff=25.)
    chosen = {"map": str(mapping), "": "", "missing": str(tmp_path/"missing.h5")}[file_choice]
    model = SequentialModel(Interval(3, 6, str(c647)), Interval(0, 3, str(c561)), chosen,
                            apply_transformation=enabled)
    settings = SequentialFitSettings(source=source, camera=camera, detection=detection, model=model,
                                     output=OutputSettings(path=str(tmp_path/"locs.h5"), raw_frames=2))
    fit = SequentialFit()
    assert fit.describe(None, settings).active["model.transformation"] is enabled
    assert "561 channel" in fit.preview(Context(), settings, frame=2).text
    fitted = fit.run(Context(), settings)
    saved = load_localizations(fitted.written)
    assert fitted.data["stats"]["frames"] == 6
    registered = enabled and file_choice == "map"
    assert saved.metadata["chromatic_correction_applied"] is registered
    assert saved.metadata.get("reference_channel") == ("647" if registered else None)
    assert ("transformation" in saved.metadata) is registered
    assert ("647 reference coordinates" if registered else "native channel coordinates") in fitted.text
    for ch, (a,b), cal in [(561, (0,3), c561), (647, (3,6), c647)]:
        native = SplineFitSettings(source=replace(source,start=a,stop=b),camera=camera,detection=detection,
                                   model=SplineModelSettings(calibration=str(cal),focus="calibrated"),
                                   output=OutputSettings(save=False,raw_frames=0))
        single = SplineFit().run(Context(), native).locs
        subset = saved[saved["wavelength_nm"] == ch]
        assert len(subset) > 3 and set(subset["frame"]) == set(range(a,b))
        assert np.all(subset["channel"] == (1 if ch == 647 else 2))
        xyz = [single[k] for k in ("x_nm", "y_nm", "z_nm")]
        for k, v in zip(("x_nm", "y_nm", "z_nm"), tr.apply(*xyz) if ch == 561 and registered else xyz):
            np.testing.assert_allclose(subset[k], v, atol=.001)
        for k in set(single.keys()) - {"x_nm", "y_nm", "z_nm"}:
            np.testing.assert_array_equal(subset[k], single[k])
    # Channel identity comes from the files themselves; reject a mis-selected PSF before writing.
    settings.model.reference.calibration = str(c561)
    with pytest.raises(ValueError, match="calibration channel"):
        fit.run(Context(), settings)
    np.testing.assert_array_equal(load_localizations(fitted.written)["frame"], saved["frame"])
