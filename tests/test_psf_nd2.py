"""ND2 bead stacks through the ordinary PSF calibration entry points."""
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from smappy.calibrate.input import acquisition_kind, read_bead_stacks
from smappy.calibrate.psf_methods import file_z_steps
from smappy.io import nd2_beads


@pytest.fixture
def sweep(tmp_path, monkeypatch):
    path = tmp_path / "beads.ND2"
    path.touch()
    pixels = np.arange(6 * 5 * 8, dtype=np.uint16).reshape(6, 5, 8)
    reads = []

    def frame(i):
        reads.append(i)
        return pixels[i]

    reader = SimpleNamespace(
        sizes={"Z": 6, "Y": 5, "X": 8}, attributes=SimpleNamespace(
            sequenceCount=6, heightPx=5, widthPx=8, bitsPerComponentSignificant=16),
        dtype=pixels.dtype, is_rgb=False, experiment=[], metadata=SimpleNamespace(channels=[]),
        events=lambda orient: {"Z Coord [µm]": np.arange(6) * -.01}, read_frame=frame)
    monkeypatch.setattr(nd2_beads, "_reader", lambda p: nullcontext(reader))
    return path, reader, pixels, reads


@pytest.mark.parametrize("direction", [-1, 1])
def test_preview_and_detection_share_the_same_z_grid(sweep, direction):
    path, reader, pixels, reads = sweep
    reader.events = lambda orient: {"Z Coord [µm]": np.arange(6) * .01 * direction}
    assert acquisition_kind(path) == ("stack", 6)
    assert file_z_steps([path]) == (10.,)
    stack, = read_bead_stacks(path)
    assert reads == []
    expected = pixels[::direction]
    np.testing.assert_array_equal(stack.images[1], expected[1])
    assert reads == [1 if direction == 1 else 4]
    np.testing.assert_array_equal(stack.images[::-2, 1:4, 3:], expected[::-2, 1:4, 3:])
    np.testing.assert_array_equal(np.asarray(stack.images), expected)
    np.testing.assert_allclose(np.diff(stack.z_nm), 10.)
    assert len(stack.images) == 6 and stack.images.dtype == pixels.dtype
    manual, = read_bead_stacks(path, dz_nm=20.)
    np.testing.assert_allclose(np.diff(manual.z_nm), 20.)
    np.testing.assert_array_equal(manual.images[0], expected[0])
    assert not manual.axes["absolute_z"]


def test_unknown_spacing_can_be_previewed_then_entered_manually(sweep):
    path, reader, _, _ = sweep
    reader.events = lambda orient: {}
    assert file_z_steps([path]) == ()
    with pytest.raises(ValueError, match="no usable z spacing"):
        read_bead_stacks(path)
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from smappy.calibrate.stack_browser import StackBrowser

    app = QApplication.instance() or QApplication([])
    browser = StackBrowser()
    browser.set_paths([str(path)])
    assert browser.plane_slider.maximum() == 5 and "nm" not in browser.plane_label.text()
    browser.set_paths([str(path)], 15.)
    assert browser.stacks(0)[0].dz == 15. and "nm" in browser.plane_label.text()
    browser.close()
    assert app is QApplication.instance()


def test_nikon_loop_spacing_and_missing_step_keep_scan_direction(sweep):
    path, reader, pixels, _ = sweep
    reader.events = lambda orient: {}
    params = SimpleNamespace(homeIndex=3, stepUm=.02, bottomToTop=False)
    reader.experiment = [SimpleNamespace(type="ZStackLoop", count=6, parameters=params)]
    stack, = read_bead_stacks(path)
    assert stack.dz == 20. and stack.axes["z_source"] == "ZStackLoop"
    np.testing.assert_array_equal(stack.images[0], pixels[-1])
    params.stepUm = 0.
    with pytest.raises(ValueError, match="no usable z spacing"):
        read_bead_stacks(path)
    stack, = read_bead_stacks(path, dz_nm=15.)
    assert stack.dz == 15. and stack.axes["descending"]


def test_calibration_camera_reads_xy_and_respects_overrides(sweep):
    from smappy.calibrate.psf_run import stacks_camera
    from smappy.calibrate.pupil import OpticsSettings

    path, reader, _, reads = sweep
    reader.metadata.channels = [SimpleNamespace(volume=SimpleNamespace(axesCalibrated=(True, True, True)))]
    reader.voxel_size = lambda: SimpleNamespace(x=.16, y=.17)
    assert stacks_camera([path], OpticsSettings()).pixelsize_nm_xy == (160., 170.)
    optics = OpticsSettings(pixel_x_nm=110., pixel_y_nm=120., conversion=1., offset=100., emgain=1.)
    assert stacks_camera([path], optics, require=True).pixelsize_nm_xy == (110., 120.)
    assert reads == []


@pytest.mark.parametrize(("axes", "rgb", "kind"), [
    ({"T": 6}, False, "movie"), ({"T": 2, "Z": 3}, False, None),
    ({"C": 2, "Z": 3}, False, None), ({"P": 2, "Z": 3}, False, None),
    ({"Z": 6}, True, None),
])
def test_unsupported_bead_inputs_report_axes_without_reading_pixels(sweep, axes, rgb, kind):
    path, reader, _, reads = sweep
    reader.sizes = dict(axes, Y=5, X=8)
    reader.is_rgb = rgb
    assert acquisition_kind(path) == (kind, 6)
    with pytest.raises(ValueError, match="single-channel ZYX") as error:
        read_bead_stacks(path)
    assert str(reader.sizes) in str(error.value) and reads == []
