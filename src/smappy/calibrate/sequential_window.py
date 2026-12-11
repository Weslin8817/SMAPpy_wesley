"""Interactive review of independently acquired 647 and 561 bead stacks."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from queue import Empty, SimpleQueue

import h5py
import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (QFileDialog, QHBoxLayout, QMainWindow, QPushButton,
                               QScrollArea, QSplitter, QTabWidget, QTableWidget, QTableWidgetItem,
                               QTextEdit, QVBoxLayout, QWidget)

from ..drawn_region import RegionSettings, keep
from ..gui.params import SettingsForm
from ..plugins import ShapeEdit
from ..plugins.sequential_calibration import SequentialCalibration
from .core import collect_beads, doubles
from .sequential import CHANNELS, inspect_pairs
from .stack_browser import StackBrowser
from .stack_view import StackViewer


class ChannelBrowser(StackBrowser):
    """Use the same ordered planes and objective coordinates as the Sequential calibration."""

    def set_channel(self, stacks):
        self.channel_stacks = stacks
        self.acquisitions = [s.source for s in stacks]
        self.positions, self.states, self.selected = [], {}, set()
        self._cache.clear()
        self._ranges.clear()
        self.file_slider.blockSignals(True)
        self.file_slider.setRange(0, max(len(stacks) - 1, 0))
        self.file_slider.setValue(0)
        self.file_slider.blockSignals(False)
        self.draw()

    def stacks(self, index):
        stack = self.channel_stacks[index]
        if not hasattr(stack.images, "__getitem__"):
            if index not in self._cache:
                self._cache.clear()
                self._cache[index] = replace(stack, images=np.asarray(stack.images))
            stack = self._cache[index]
        return [stack]

    def draw(self):
        super().draw()
        if self.acquisitions:
            stack = self.channel_stacks[self.file_slider.value()]
            self.file_label.setText(f"Field {stack.axes['field']} · {stack.axes['channel']}")
            z = stack.z_nm[self.plane_slider.value()]
            self.plane_label.setText(f"Plane {self.plane_slider.value()+1} · objective Z {z:g} nm")


def _inputs(cfg):
    return (cfg.files, cfg.directory, cfg.subdirectories, cfg.beads.dz_nm, cfg.pixel_nm,
            cfg.descending, cfg.shared_start, cfg.microscope, cfg.nd2_t_as_z)


def _read(cfg, pairs):
    return inspect_pairs(pairs, cfg.beads.dz_nm, cfg.pixel_nm, cfg.descending,
                         cfg.shared_start, microscope=cfg.microscope, nd2_t_as_z=cfg.nd2_t_as_z)


def _detect(stacks, cfg, progress):
    return {ch: collect_beads(stacks[ch], cfg.beads, lambda msg: progress(f"{ch}: {msg}"))
            for ch in CHANNELS}


def _choices(detected, shapes, excluded, omit):
    region = RegionSettings(shapes=shapes)
    result = {}
    for ch, collection in detected.items():
        records = collection.records
        inside = keep(np.array([r["x_px"] for r in records]),
                      np.array([r["y_px"] for r in records]), region)
        result[ch] = set(excluded[ch]) | set(np.flatnonzero(~inside))
    return dict(detected=detected, excluded=result, omit_from_map=omit)


class SequentialCalibrationWindow(QMainWindow):
    use_files = Signal(object)

    def __init__(self, settings=None, parent=None):
        super().__init__(parent, Qt.Window)
        self.setWindowTitle("Sequential 3D-2C PSF calibration")
        self.plugin = SequentialCalibration()
        self.stacks = self.detected = self.report = self.loaded_settings = None
        self.excluded = {ch: set() for ch in CHANNELS}
        self.omit = {ch: set() for ch in CHANNELS}
        self.region = ShapeEdit("region.shapes", on_change=self._region_changed)
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.future = None
        self.timer = QTimer(self, interval=80)
        self.timer.timeout.connect(self._poll)
        splitter = QSplitter()
        self.setCentralWidget(splitter)
        controls = QWidget()
        column = QVBoxLayout(controls)
        self.form = SettingsForm(self.plugin.Settings, self.plugin.specs())
        self.form.set(settings or self.plugin.Settings())
        scroll = QScrollArea(widgetResizable=True)
        scroll.setWidget(self.form)
        column.addWidget(scroll)
        self.buttons = {}
        for label, action in (("Load stacks", lambda: self.start("load")),
                              ("Detect beads", lambda: self.start("detect")),
                              ("Calibrate", lambda: self.start("calibrate")),
                              ("Open calibration…", self.open_file),
                              ("Use in Sequential fitter", self._use)):
            button = QPushButton(label)
            button.clicked.connect(action)
            column.addWidget(button)
            self.buttons[label] = button
        self.buttons["Use in Sequential fitter"].setEnabled(False)
        splitter.addWidget(controls)
        self.tabs = QTabWidget()
        splitter.addWidget(self.tabs)
        pair = QWidget()
        row = QHBoxLayout(pair)
        self.browsers = {}
        for ch in CHANNELS:
            browser = self.browsers[ch] = ChannelBrowser()
            browser.set_region(self.region)
            browser.on_pick = lambda bead, c=ch: self._pick(c, bead)
            browser.file_slider.valueChanged.connect(lambda _, c=ch: self._sync(c))
            browser.plane_slider.valueChanged.connect(lambda _, c=ch: self._sync(c))
            row.addWidget(browser)
        self.syncing = False
        self.tabs.addTab(pair, "Stacks")
        self.table = QTableWidget(0, 8)
        self.table.setHorizontalHeaderLabels(["Field", "Channel", "Bead", "X (px)", "Y (px)",
                                             "Use for spline", "Use for map", "Status"])
        self.table.itemChanged.connect(self._mark)
        self.table.cellClicked.connect(self._show_bead)
        self.tabs.addTab(self.table, "Beads")
        self.acquisitions = QTextEdit(readOnly=True)
        self.tabs.addTab(self.acquisitions, "Acquisitions")
        self.form.changed.connect(self._settings_changed)
        self._settings_changed()
        self.resize(1400, 820)
        splitter.setSizes([370, 1030])

    def _settings_changed(self):
        try:
            cfg = self.form.value()
            state = self.plugin.describe(None, cfg)
            self.form.set_hints(state.hints)
            self.form.set_choices(state.choices)
            self.form.set_shown(state.shown)
            if self.loaded_settings is None:
                return
            if _inputs(cfg) != _inputs(self.loaded_settings):
                self.loaded_settings = self.stacks = None
                for browser in self.browsers.values():
                    browser.set_channel([])
                self.region.shapes.clear()
                self.acquisitions.clear()
            elif cfg.beads == self.loaded_settings.beads:
                return
            self.detected = None
            self.table.setRowCount(0)
            for browser in self.browsers.values():
                browser.set_marks([])
            self._clear_result()
        except ValueError as error:
            self.statusBar().showMessage(str(error))

    def _clear_result(self):
        self.report = None
        self.buttons["Use in Sequential fitter"].setEnabled(False)
        while self.tabs.count() > 3:
            widget = self.tabs.widget(3)
            self.tabs.removeTab(3)
            widget.deleteLater()

    def start(self, action):
        if self.future is not None:
            return
        try:
            cfg = self.form.value()
            pairs = cfg.pairs() if action == "load" or self.stacks is None else self.pairs
            if action == "calibrate" and not cfg.output:
                raise ValueError("Choose an output directory")
        except (OSError, ValueError) as error:
            self.statusBar().showMessage(str(error))
            return
        stacks, detected = self.stacks, self.detected
        shapes = list(self.region.shapes)
        excluded = {ch: set(ids) for ch, ids in self.excluded.items()}
        omit = {ch: set(ids) for ch, ids in self.omit.items()}
        self.messages = SimpleQueue()
        progress = self.messages.put

        def work():
            from .. import resources
            with resources.job():
                loaded = _read(cfg, pairs) if action == "load" or stacks is None else stacks
                if action == "load":
                    return loaded, None, None
                beads = detected
                if action == "detect" or beads is None:
                    beads = _detect(loaded, cfg, progress)
                    for ch in CHANNELS:
                        excluded[ch] = set(doubles(beads[ch].records))
                        omit[ch].clear()
                report = None
                if action == "calibrate":
                    report = self.plugin.calibrate(cfg, progress, pairs=pairs, stacks=loaded,
                                                   **_choices(beads, shapes, excluded, omit))
                return loaded, beads, report

        self.centralWidget().setEnabled(False)
        self.statusBar().showMessage({"load": "Reading stacks…", "detect": "Detecting beads…",
                                     "calibrate": "Calibrating…"}[action])
        self.pending = cfg, pairs, excluded, omit
        self.future = self.pool.submit(work)
        self.timer.start()

    def _poll(self):
        while True:
            try:
                self.statusBar().showMessage(str(self.messages.get_nowait()))
            except Empty:
                break
        if not self.future.done():
            return
        self.timer.stop()
        future, self.future = self.future, None
        self.centralWidget().setEnabled(True)
        try:
            stacks, detected, report = future.result()
        except Exception as error:
            self.statusBar().showMessage(str(error))
            return
        self.loaded_settings, self.pairs, self.excluded, self.omit = self.pending
        if stacks is not self.stacks:
            for ch, browser in self.browsers.items():
                browser.set_channel(stacks[ch])
            self.acquisitions.setPlainText(self.plugin.stack_summary(self.pairs, stacks))
        self.stacks, self.detected = stacks, detected
        self._sync("647")
        self._clear_result()
        self.report = report
        self._fill_table()
        if report:
            self._results(report)
            self.buttons["Use in Sequential fitter"].setEnabled(True)
        else:
            self.tabs.setCurrentIndex(0)
        self.statusBar().showMessage("Calibration saved" if report else
                                    f"{self.table.rowCount()} detected beads" if detected else "Stacks loaded")

    def _sync(self, ch):
        if self.syncing or not self.stacks:
            return
        self.syncing = True
        try:
            src = self.browsers[ch]
            dst = self.browsers["561" if ch == "647" else "647"]
            field = src.file_slider.value()
            z = src.channel_stacks[field].z_nm[src.plane_slider.value()]
            dst.file_slider.setValue(field)
            dst.plane_slider.setValue(int(np.argmin(abs(dst.channel_stacks[field].z_nm - z))))
        finally:
            self.syncing = False

    def _region_changed(self, shapes):
        self.region.shapes = list(shapes)
        self._clear_result()
        self._fill_table()

    def _fill_table(self):
        self.table.blockSignals(True)
        self.table.setRowCount(0)
        self.rows = {}
        matched = {}
        if self.report:
            for (_, moving, reference), used in zip(self.report.ids, self.report.inliers):
                for ch, bead in (("647", reference), ("561", moving)):
                    matched[ch, bead] = "map inlier" if used else "map outlier"
        for ch, browser in self.browsers.items():
            states, positions = {}, []
            records = self.detected[ch].records if self.detected else []
            if records:
                inside = keep(np.array([r["x_px"] for r in records]), np.array([r["y_px"] for r in records]),
                              RegionSettings(shapes=self.region.shapes))
                browser.box_px = self.loaded_settings.beads.roi_size
            for i, rec in enumerate(records):
                si, x, y = rec["stack"], rec["x_px"], rec["y_px"]
                field = self.stacks[ch][si].axes["field"]
                positions.append((si, x, y, i))
                row = self.table.rowCount()
                self.rows[ch, i] = row
                self.table.insertRow(row)
                state = "found"
                if self.report:
                    state = self.report.reasons[ch][i]
                elif not inside[i] or i in self.excluded[ch]:
                    state = "excluded"
                elif not rec.get("brightness_accepted", True):
                    state = rec.get("brightness_reason", "too dim")
                states[i] = state
                status = [state]
                if not inside[i]:
                    status.append("outside region")
                if rec.get("double"):
                    status.append("possible double")
                if self.report and state == "accepted":
                    status.append(matched.get((ch, i), "unused for map"))
                for col, val in enumerate((field, ch, i, x, y, "", "", ", ".join(status))):
                    item = QTableWidgetItem(str(val))
                    item.setFlags(Qt.ItemIsSelectable | Qt.ItemIsEnabled)
                    if col in (5, 6):
                        item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
                        item.setData(Qt.UserRole, (ch, i))
                        ids = self.excluded[ch] if col == 5 else self.omit[ch]
                        item.setCheckState(Qt.Unchecked if i in ids else Qt.Checked)
                    self.table.setItem(row, col, item)
            browser.set_marks(positions, states=states)
        self.table.blockSignals(False)
        self.table.resizeColumnsToContents()

    def _mark(self, item):
        if item.column() not in (5, 6):
            return
        ch, bead = item.data(Qt.UserRole)
        ids = (self.excluded if item.column() == 5 else self.omit)[ch]
        if item.checkState() == Qt.Checked:
            ids.discard(bead)
        else:
            ids.add(bead)
        self._clear_result()
        self._fill_table()

    def _pick(self, ch, bead):
        self.table.selectRow(self.rows[ch, bead])
        self.browsers[ch].select([bead])
        self.tabs.setCurrentWidget(self.table)

    def _show_bead(self, row, col):
        if col >= 5:
            return
        ch, bead = self.table.item(row, 5).data(Qt.UserRole)
        browser = self.browsers[ch]
        browser.file_slider.setValue(self.detected[ch].records[bead]["stack"])
        browser.select([bead])
        self.tabs.setCurrentIndex(0)

    def _results(self, report):
        from matplotlib.figure import Figure
        from ..gui.canvas import canvas_class
        result = self.plugin.result(report, self.loaded_settings)
        summary = QTextEdit(readOnly=True)
        summary.setPlainText(result.text)
        self.tabs.addTab(summary, "Summary")
        for title, plot in result.plots.items():
            figure = Figure(constrained_layout=True)
            canvas = canvas_class()(figure)
            plot.draw(figure)
            self.tabs.addTab(canvas, title)
        self.tabs.setCurrentWidget(summary)

    def _use(self):
        if self.report:
            self.use_files.emit(self.report.paths)

    def open_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open calibration or transformation", "",
                                              "Calibration or transformation (*.h5 *.hdf5 *.mat)")
        if path:
            try:
                self.inspect_file(path)
            except Exception as error:
                self.statusBar().showMessage(str(error))

    def inspect_file(self, path):
        from ..io.calibration import load_spline_calibration
        from ..transformation import is_transformation_file, load_transformation
        if is_transformation_file(path):
            transform = load_transformation(path)
            window = QMainWindow(self, Qt.Window)
            text = QTextEdit(readOnly=True)
            tabs = QTabWidget()
            tabs.addTab(text, "Transformation")
            lines = [transform.description, str(transform.matrix)]
            lines.extend(f"{key}: {value}" for key, value in transform.origin.items())
            with h5py.File(path) as file:
                if "registration" in file:
                    group = file["registration"]
                    inliers = group["inlier"][...].astype(bool)
                    lines.append(f"Matched pairs: {inliers.sum()}/{len(inliers)} inliers")
                    for key in ("before_nm", "after_nm"):
                        rms = np.sqrt(np.mean(group[key][...][inliers]**2, axis=0))
                        lines.append(f"{key} RMS XYZ (nm): {rms.round(2)}")
                    pairs = group["pairs"][...]
                    before, after = group["before_nm"][...], group["after_nm"][...]
                    table = QTableWidget(len(pairs), 10)
                    table.setHorizontalHeaderLabels(["Field", "561 bead", "647 bead", "Inlier",
                                                     "Before X (nm)", "Before Y (nm)", "Before Z (nm)",
                                                     "After X (nm)", "After Y (nm)", "After Z (nm)"])
                    table.setEditTriggers(QTableWidget.NoEditTriggers)
                    for i, (ids, used, old, new) in enumerate(zip(pairs, inliers, before, after)):
                        values = [*map(str, ids), "yes" if used else "no",
                                  *(f"{v:.2f}" for v in (*old, *new))]
                        for j, value in enumerate(values):
                            table.setItem(i, j, QTableWidgetItem(value))
                    table.resizeColumnsToContents()
                    tabs.addTab(table, "Matched beads")
            text.setPlainText("\n".join(lines))
            window.setCentralWidget(tabs)
            window.resize(760, 520)
        else:
            cal = load_spline_calibration(path)
            volume = cal.psf if cal.psf is not None else cal.coeff[0]
            window = StackViewer([volume], cal, [cal.parameters.get("channel", "PSF")], parent=self)
        window.setAttribute(Qt.WA_DeleteOnClose)
        window.setWindowTitle(Path(path).name)
        window.show()
        return window
