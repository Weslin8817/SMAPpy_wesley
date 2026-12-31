"""Accumulated ROI measurements, displayed in three linked tables."""
from math import isfinite
from weakref import ref

import pyqtgraph as pg
from shiboken6 import isValid
from PySide6.QtCore import QItemSelectionModel, Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QFileDialog, QHBoxLayout,
                              QInputDialog, QLabel, QMessageBox, QPlainTextEdit, QPushButton,
                              QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from smappy.plugins import Result
from .centerline import QUANTILE_FILES
from .plugin import display_statistics, plots


class _CenterRings(pg.ScatterPlotItem):
    """Let clicks through to the Render ROI tools, including pyqtgraph events."""
    def mouseClickEvent(self, event):
        event.ignore()


def _remove_rings(items):
    for view, item in items:
        if isValid(view) and isValid(item):
            view.removeItem(item)
    items.clear()


def _center_points(session, entries):
    locs = session.locs
    if not len(locs):
        return
    for entry in entries:
        values = entry.summary
        layer = values.get("layer", 0)
        if (not 0 <= layer < len(session.layers) or not session.layers[layer].visible
                or session.layers[layer].is_image
                or values.get("source_path", "") != str(session.path or "")
                or (hasattr(entry, "center_source") and entry.center_source() is not locs)):
            continue
        axes = session.axes(layer)
        try:
            names = axes.names(locs)
        except KeyError:
            continue
        if set(names) != {"x_nm", "y_nm"} or not axes.x_scale or not axes.y_scale:
            continue
        x, y = (values.get("roi_center_" + name) for name in names)
        if all(isinstance(v, (int, float)) and isfinite(v) for v in (x, y)):
            yield layer, x / axes.x_scale, y / axes.y_scale


def _nearby_rois(entries, identifier):
    """Compare physical ROI centers with earlier rows, independently per axis."""
    def center(entry):
        x = entry.summary.get("roi_center_x_nm")
        y = entry.summary.get("roi_center_y_nm")
        if isinstance(x, (int, float)) and isinstance(y, (int, float)):
            return x, y

    current = center(entries[identifier])
    if current is None:
        return []
    x, y = current
    matches = []
    for previous, entry in entries.items():
        if previous == identifier:
            break
        xy = center(entry)
        if xy and abs(x - xy[0]) < 500 and abs(y - xy[1]) < 500:
            matches.append(previous)
    return matches


class CenterlineResultsWidget(QWidget):
    base_columns = (
        ("ROI", "ROI"), ("roi_center_x_nm", "Center X (nm)"),
        ("roi_center_y_nm", "Center Y (nm)"), ("noise_rejection", "Noise rejection"),
        ("N_before_rejection", "Input groups"),
        ("noise_excluded_nonfinite", "Invalid XYZ"),
        ("N_noise_excluded", "Noise removed"),
        ("N_after_rejection", "Retained groups"), ("noise_cutoff_nm", "Cutoff (nm)"))
    radial_columns = (
        ("ROI", "ROI"), ("radial_status", "Status"), ("dimension", "Dim."),
        ("N", "Groups"), ("centerline_length_nm", "Length (nm)"),
        ("mean_radial_distance_nm", "Mean (nm)"),
        *((f"R{p}_nm", f"R{p} (nm)") for p in (30, 50, 70, 90, 95, 100)))
    density_columns = (
        ("ROI", "ROI"), ("density_status", "Status"), ("density_dimension", "Dim."),
        ("N_grouped", "Retained groups"), ("N_grouped_in_geometry", "Groups in geometry"),
        ("geometry_measure", "Area / volume"), ("geometry_units", "Geometry units"),
        ("grouped_event_density", "Group density"), ("density_units", "Density units"),
        ("grouped_event_nyquist_nm", "Nyquist (nm)"))
    statuses = {"complete": "Complete", "disabled": "Not enabled",
                "unavailable": "Unavailable", "exploratory": "Complete (exploratory)",
                "exploratory_warning": "Model warning"}

    def __init__(self, panel):
        super().__init__(panel)
        self.panel = panel
        self.store = panel.plugin.results
        layout = QVBoxLayout(self)
        self.tables = []
        self.columns = (self.base_columns, self.radial_columns, self.density_columns)
        for title, columns in zip(("ROI information & noise rejection",
                                   "Radial Distance", "Labeling Density"), self.columns):
            label = QLabel(title)
            label.setStyleSheet("font-weight: bold")
            layout.addWidget(label)
            table = QTableWidget(0, len(columns))
            table.setHorizontalHeaderLabels([label for _, label in columns])
            table.setSelectionBehavior(QAbstractItemView.SelectRows)
            table.setSelectionMode(QAbstractItemView.ExtendedSelection)
            table.setEditTriggers(QAbstractItemView.NoEditTriggers)
            # All tables retain insertion order and the same ROI rows.
            table.setSortingEnabled(False)
            table.verticalHeader().hide()
            table.setMinimumHeight(135)
            table.itemSelectionChanged.connect(lambda t=table: self.show_selected(t))
            self.tables.append(table)
            layout.addWidget(table)
        self.table, self.radial_table, self.density_table = self.tables
        for table in self.tables:
            for other in self.tables:
                if other is not table:
                    table.verticalScrollBar().valueChanged.connect(other.verticalScrollBar().setValue)
        layout.addWidget(QLabel("Selected ROI details (all summary fields)"))
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        self.details.setFixedHeight(110)
        layout.addWidget(self.details)
        self.show_centers = QCheckBox("Show analyzed ROI centers in Render")
        layout.addWidget(self.show_centers)
        self._rings = []
        self._render = None
        self.show_centers.toggled.connect(self._toggle_centers)
        panel.released.connect(self._release_centers)
        self.destroyed.connect(lambda *_, items=self._rings: _remove_rings(items))
        actions = QHBoxLayout()
        for label, callback in [("Delete selected", self.delete_selected),
                                ("Clear all", self.clear), ("Export CSV", self.export)]:
            button = QPushButton(label)
            button.clicked.connect(callback)
            actions.addWidget(button)
        layout.addLayout(actions)

    def _release_centers(self):
        self.show_centers.setChecked(False)

    def _toggle_centers(self, checked):
        from smappy.gui.render_view import RenderView
        if checked:
            self._render = next((w for w in QApplication.allWidgets()
                                 if isinstance(w, RenderView) and w.session is self.panel.session), None)
            if self._render is None:
                self.panel.status.setText("Render view is unavailable")
                self.show_centers.setChecked(False)
                return
            self._render.panels_changed.connect(self._update_centers)
            self._render.destroyed.connect(self._release_centers)
        else:
            if self._render is not None and isValid(self._render):
                self._render.panels_changed.disconnect(self._update_centers)
                self._render.destroyed.disconnect(self._release_centers)
            self._render = None
        self._update_centers()

    def _update_centers(self):
        _remove_rings(self._rings)
        render = self._render
        if render is None:
            return
        points = list(_center_points(self.panel.session, self.store.entries.values()))
        views = [render.view, *(mirror.view for mirror in render.mirrors)]
        for spec, view in zip(render.panels, views):
            xy = [(x, y) for layer, x, y in points if spec == "overlay" or spec == layer]
            if not xy:
                continue
            xs, ys = zip(*xy)
            for z, (color, width) in enumerate((("#260910", 4), ("#ff4055", 2)), start=20):
                item = _CenterRings(x=xs, y=ys, symbol="o", size=12, pxMode=True,
                                    pen=pg.mkPen(color, width=width), brush=None)
                item.setAcceptedMouseButtons(Qt.NoButton)
                item.setZValue(z)
                view.addItem(item, ignoreBounds=True)
                self._rings.append((view, item))

    def set_result(self, result):
        identifier = result.data.get("centerline_roi")
        if identifier in self.store.entries:
            self.store.entries[identifier].center_source = getattr(
                self.panel.plugin, "center_source", ref(self.panel.session.locs))
        self.refresh(identifier)
        if identifier in self.store.entries:
            matches = _nearby_rois(self.store.entries, identifier)
            if matches:
                QMessageBox.information(
                    self, "Possible duplicate ROI",
                    f"{identifier} may show the same structure as {', '.join(matches)}.\n"
                    "The ROI centers differ by less than 500 nm along both X and Y.\n\n"
                    f"{identifier} has been included in the statistics.")

    @staticmethod
    def _text(value):
        return "—" if value is None or value == "" else (
            f"{value:.6g}" if isinstance(value, float) else str(value))

    def _values(self, entry):
        values = display_statistics(entry)
        values["radial_status"] = ("disabled" if not values.get("radial_enabled", True)
                                   else values.get("distance_status", "complete"))
        if not values.get("density_enabled", "density_status" in values):
            values["density_status"] = "disabled"
        dim = values.get("density_dimension")
        values["geometry_measure"] = values.get("Area_um2" if dim == "2D" else "Volume_um3")
        values["geometry_units"] = "µm²" if dim == "2D" else "µm³" if dim == "3D" else ""
        if values.get("noise_rejection") == "None":
            values["noise_excluded_nonfinite"] = None  # validity depends on analysis dimension
        return values

    def refresh(self, selected=None):
        self._update_centers()
        for table in self.tables:
            table.blockSignals(True)
            table.clearSelection()
            table.setRowCount(len(self.store.entries))
        select = None
        for row, (identifier, entry) in enumerate(self.store.entries.items()):
            values = self._values(entry)
            for table, columns in zip(self.tables, self.columns):
                status_key = ("radial_status" if table is self.radial_table else
                              "density_status" if table is self.density_table else None)
                status = values.get(status_key)
                for col, (field, _) in enumerate(columns):
                    value = identifier if field == "ROI" else values.get(field)
                    if status == "disabled" and field not in ("ROI", status_key):
                        value = None
                    text = self.statuses.get(value, value) if field == status_key else value
                    item = QTableWidgetItem(self._text(text))
                    tooltip = self._text(value)
                    if field == status_key:
                        tooltip = values.get("distance_warning" if table is self.radial_table
                                             else "density_warnings") or self._text(text)
                        if status in ("unavailable", "exploratory_warning"):
                            item.setBackground(QColor("#ffd9d9" if status == "unavailable" else "#ffe5b4"))
                    if field == "noise_excluded_nonfinite" and values.get("noise_rejection") == "None":
                        tooltip = "No shared XYZ rejection. Invalid coordinates are counted separately by each analysis."
                    item.setToolTip(tooltip)
                    table.setItem(row, col, item)
            if identifier == selected:
                select = row
        for table in self.tables:
            table.blockSignals(False)
            table.resizeColumnsToContents()
        self.details.clear()
        if select is not None:
            self.table.selectRow(select)

    def show_selected(self, source=None):
        source = self.table if source is None else source
        rows = source.selectionModel().selectedRows()
        identifiers = {source.item(index.row(), 0).text() for index in rows}
        for table in self.tables:
            if table is source:
                continue
            table.blockSignals(True)
            table.clearSelection()
            for row in range(table.rowCount()):
                if table.item(row, 0).text() in identifiers:
                    table.selectionModel().select(table.model().index(row, 0),
                        QItemSelectionModel.Select | QItemSelectionModel.Rows)
            table.blockSignals(False)
        if not rows:
            self.details.clear()
            return
        identifier = source.item(min(index.row() for index in rows), 0).text()
        entry = self.store.entries[identifier]
        values = display_statistics(entry)
        self.details.setPlainText("\n".join(f"{key}: {self._text(value)}" for key, value in values.items()))
        self.panel.result = Result(plots=plots(entry))
        self.panel.result_button.setEnabled(bool(self.panel.result.figures()))
        if self.panel.result.figures():
            self.panel.plot()

    def delete_selected(self):
        self.store.delete([self.table.item(row.row(), 0).text()
                           for row in self.table.selectionModel().selectedRows()])
        self._after_delete()

    def clear(self):
        self.store.clear()
        self._after_delete()

    def _after_delete(self):
        self.refresh()
        self.panel.result = None
        self.panel.result_button.setEnabled(False)
        if self.panel._window is not None:
            self.panel._window.hide()

    def export(self):
        if not self.store.entries:
            self.panel.status.setText("No accumulated ROI results to export")
            return
        directory = QFileDialog.getExistingDirectory(self, "Export centerline and density CSV files")
        if not directory:
            return
        cell_id, accepted = QInputDialog.getText(self, "Export CSV", "Cell ID (required, e.g. Cell02)")
        if not accepted:
            return
        if not cell_id.strip():
            self.panel.status.setText("Cell ID is required. No files were exported.")
            return
        from pathlib import Path
        names = ("centerline_radial_summary.csv", "centerline_radial_all_distances.csv", "centerline_density_segments.csv",
                 "centerline_density_2d_distances.csv", "centerline_density_3d_distances.csv",
                 "centerline_summary_fields.csv", *QUANTILE_FILES.values())
        if any((Path(directory)/name).exists() for name in names):
            if QMessageBox.question(self, "Replace CSV files?",
                                    "Replace existing centerline CSV files and remove obsolete quantile files?"
                                    ) != QMessageBox.Yes:
                return
        try:
            paths = self.store.export(directory, cell_id)
            self.panel.status.setText(f"Exported {len(paths)} CSV files for {cell_id.strip()}")
        except (OSError, ValueError) as error:
            self.panel.status.setText(str(error))


def configure_panel(panel):
    """Only the isolated extension knows about its three flat form sections."""
    for field, title in (("rejection", "1. 3D noise rejection"),
                         ("radial", "2. Radial Distance"),
                         ("density", "3. Labeling Density")):
        layout = panel.form.row_layouts[field]
        row, _ = layout.getWidgetPosition(panel.form.fields[field])
        label = QLabel(title)
        label.setStyleSheet("font-weight: bold")
        layout.insertRow(row, label)

    def update_controls(*_):
        settings = panel.form.value()
        enabled = settings.radial or settings.density
        panel.run_button.setText("Analyze/Add current ROI")
        panel.run_button.setMinimumWidth(
            panel.run_button.fontMetrics().horizontalAdvance(panel.run_button.text()) + 20)
        panel.run_button.setEnabled(enabled and not panel.busy)
        panel.run_button.setToolTip("" if enabled else "Enable at least one analysis module")
        panel.form.set_active(panel.plugin.active(settings))
        panel.form.set_shown({"maximum_distance_nm": settings.rejection == "Manual maximum distance"})

    def after_run(*_):
        if panel.busy:
            panel._thread.finished.connect(update_controls)
        else:
            update_controls()

    panel.form.changed.connect(update_controls)
    panel.ended.connect(after_run)
    panel.result_updated.connect(lambda result: panel.result_widget.set_result(result))
    update_controls()
