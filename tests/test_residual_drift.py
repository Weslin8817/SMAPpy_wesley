import csv
from copy import deepcopy

import numpy as np
import pytest
from PIL import Image

from smappy.locs import Localizations
from smappy.plugins import Context, discover
from smappy.plugins.residual_drift import ResidualDriftRMS, Settings, TITLE, measure
from smappy.io.hdf5 import save_localizations, load_localizations


def acquisition(dim, moving):
    rng = np.random.default_rng(43)
    sites = rng.uniform(0, 1700, (80, 3))
    frames = np.repeat(np.arange(100, 160), np.repeat([70, 100, 140, 80, 220, 60], 10))
    step = (frames - 100) // 10
    truth = np.array([-2, -1, 0, 1, 2, 1])[:, None] * np.array([15, -12, 9]) * moving
    pos = sites[rng.integers(len(sites), size=len(step))] + truth[step]
    pos += rng.normal(0, 5, pos.shape)
    columns = {axis + "_nm": pos[:, i] for i, axis in enumerate("xyz"[:dim])}
    return Localizations(dict(frame=frames, **columns), {"drift_correction": {"method": "comet"}}), truth


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("moving", [False, True])
def test_window_rms(dim, moving):
    locs, truth = acquisition(dim, moving)
    frame, count, axes, rms, notes = measure(locs, Settings(n_timepoints=6))
    assert not notes
    assert len(axes) == dim
    np.testing.assert_allclose(frame, np.arange(105, 160, 10))
    assert len(set(count)) > 1
    for i, (axis, values) in enumerate(axes.items()):
        np.testing.assert_allclose(values, truth[:, i] - truth[:, i].mean(), atol=6)
        assert rms[axis] == pytest.approx(truth[:, i].std(), abs=5)  # one third of an XY pixel
        assert rms[axis] == pytest.approx(np.sqrt(np.mean(values**2)))
    assert rms["xy"] == pytest.approx(np.hypot(rms["x"], rms["y"]))
    assert ("xyz" in rms) == (dim == 3)
    if dim == 3:
        assert rms["xyz"] == pytest.approx(np.hypot(rms["xy"], rms["z"]))


def test_readonly_result_and_exports(tmp_path):
    locs, _ = acquisition(3, True)
    path = tmp_path / "source.hdf5"
    save_localizations(path, locs)
    original = path.read_bytes()
    table = load_localizations(path)
    columns = {k: v.copy() for k, v in table.columns.items()}
    metadata = deepcopy(table.metadata)
    assert "Analysis/Drift/Residual Drift RMS" in discover()
    csv_file, png = tmp_path / "result.csv", tmp_path / "result.png"
    result = ResidualDriftRMS().run(Context(locs=table), Settings(
        n_timepoints=6, csv_path=str(csv_file), png_path=str(png)))
    assert result.locs is None and result.plot and TITLE in result.text
    assert table.metadata == metadata and path.read_bytes() == original
    for k in columns:
        np.testing.assert_array_equal(table[k], columns[k])
    with csv_file.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 6
    assert float(rows[0]["RMS_xyz_nm"]) == result.data["rms_nm"]["xyz"]
    with Image.open(png) as img:
        assert img.info["dpi"][0] == pytest.approx(300, abs=1)


def test_sparse_or_invalid_and_unsupported_z():
    locs, _ = acquisition(3, False)
    s = Settings(n_timepoints=6)
    with pytest.raises(ValueError, match="localizations"):
        measure(locs[(locs["frame"] < 120) | (locs["frame"] >= 130)], s)
    for z in (np.full(len(locs), np.nan), np.zeros(len(locs))):
        locs.columns["z_nm"] = z
        _, _, _, rms, notes = measure(locs, s)
        assert "z" not in rms and "xyz" not in rms and notes
    with pytest.raises(ValueError, match="pixel"):
        measure(locs, Settings(pixelsize_nm=0))
    locs["x_nm"][0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        measure(locs, s)


def test_search_boundary():
    locs, _ = acquisition(2, True)
    locs["x_nm"][(locs["frame"] - 100) // 10 == 0] -= 30
    with pytest.raises(ValueError, match="unreliable correlation peak"):
        measure(locs, Settings(n_timepoints=6, max_drift_nm=60))



def test_selection_and_axial_failure():
    from smappy.plugins import Selection

    locs, _ = acquisition(3, True)
    locs.columns["filenumber"] = (locs["frame"] < 110).astype(int)
    with pytest.raises(ValueError, match="one acquisition"):
        measure(locs, Settings())
    selected = locs["filenumber"] == 0
    locs["z_nm"][locs["frame"] < 120] = np.nan
    result = ResidualDriftRMS().run(Context(locs=locs, selection=Selection(selected)),
                                    Settings(n_timepoints=5))
    assert result.data["count"].sum() == selected.sum()
    assert result.data["frame"][0] == 115
    assert "Z unavailable" in result.text
    assert set(result.data["rms_nm"]) == {"x", "y", "xy"}


def test_gui_draws_reported_axes():
    from PySide6.QtWidgets import QApplication
    from smappy.gui.figures import FigurePane

    app = QApplication.instance() or QApplication([])
    locs, _ = acquisition(3, True)
    result = ResidualDriftRMS().run(Context(locs=locs), Settings(n_timepoints=6))
    pane = FigurePane()
    pane.offer(result.plot)
    pane.draw()
    ax, = pane.figure.axes
    assert ax.get_title() == TITLE
    assert len(ax.lines) == 3
    pane.close()
    app.processEvents()


@pytest.mark.parametrize("peaks", [(), (0, 6)])
def test_flat_and_ambiguous_axial_peaks(peaks):
    from smappy.plugins.residual_drift import _check_peak

    correlation = np.zeros(64)
    for lag in peaks:
        correlation[32 + lag] = 1
    with pytest.raises(ValueError, match="weak or ambiguous"):
        _check_peak(correlation, (0,), 10, 0, 1)
