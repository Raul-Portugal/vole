"""The Home-cage study window (docs/HOMECAGE.md, step H7): cages on the left, the study and the chosen cage's
files, names, daily quality and activity as tabs on the right.

Everything it does goes through ``vole.homecage.workspace.HomeCageWorkspace`` (no Qt there); this window only
shows it and asks for what the person types or clicks. The study is saved after every change.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTime, QTimer
from PySide6.QtGui import (
    QColor,
    QFont,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPen,
    QPixmap,
    QPolygonF,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTimeEdit,
    QVBoxLayout,
    QWidget,
)

from vole.homecage.clock import LightSchedule
from vole.homecage.study import Cage, Event, Mouse, read_events_csv
from vole.homecage.workspace import CageArena, HomeCageWorkspace

from . import theme
from .threads import run_in_thread, to_qimage
from .widgets import card, label

__all__ = ["Actogram", "CageDialog", "CageFloorDialog", "DayCalendar", "HomeCageWindow", "measure_words", "open_study"]

BINS = (10, 15, 20, 30, 60, 120)
MAX_MICE = 4
FILE_HEADERS = ["File", "Starts", "Length", "Tracked", "Named", "Problem"]
EVENT_HEADERS = ["Starts", "Ends", "Cage", "What", "Note"]
NAMING_HEADERS = ["File", "Names checked", "Names sure", "Note"]
MEASURE_WORDS = {"distance_cm": "Distance walked (cm)", "moving_s": "Time moving (s)", "asleep_s": "Time asleep (s)",
                 "asleep_in_heap_s": "Time asleep in a heap (s)", "recorded_s": "Time recorded (s)",
                 "name_unsure_s": "Time with the name unsure (s)", "awake_s": "Time awake (s)",
                 "found_s": "Time found (s)", "in_heap_s": "Time in a heap (s)"}
FIRST_MEASURES = ("distance_cm", "moving_s", "asleep_s", "asleep_in_heap_s")
COAT = (("dark", "Dark mice on a lighter floor"), ("light", "Light mice on a darker floor"))
ZONE_KINDS = (("floor", "Floor corners"), ("shelter", "Shelter (circle)"), ("nest", "Nest (circle)"))
ZONE_COLOURS = {"floor": "#4CBAC3", "shelter": "#E69F00", "nest": "#CC79A7"}


def measure_words(measure: str) -> str:
    """A measure's name in plain words."""
    if measure in MEASURE_WORDS:
        return MEASURE_WORDS[measure]
    if measure.startswith("zone_") and measure.endswith("_s"):
        return f"Time in the {measure[5:-2].replace('_', ' ')} (s)"
    return measure.replace("_", " ")


def length_words(hours: float | None) -> str:
    """A file's length as people say it: ``1 h 00 min``, ``12 min``, ``20 s``."""
    if hours is None or not math.isfinite(hours):
        return "unknown"
    s = round(hours * 3600)
    if s < 60:
        return f"{s} s"
    h, m = divmod(round(s / 60), 60)
    return f"{h} h {m:02d} min" if h else f"{m} min"


def _item(text: str) -> QTableWidgetItem:
    it = QTableWidgetItem(text)
    it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEditable)
    return it


def _table(headers: list[str]) -> QTableWidget:
    t = QTableWidget(0, len(headers))
    t.setHorizontalHeaderLabels(headers)
    t.verticalHeader().setVisible(False)
    t.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    t.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    t.setShowGrid(False)
    t.setWordWrap(False)
    head = t.horizontalHeader()
    for c in range(len(headers)):
        head.setSectionResizeMode(c, QHeaderView.ResizeMode.ResizeToContents)
    head.setSectionResizeMode(len(headers) - 1, QHeaderView.ResizeMode.Stretch)
    return t


def _scrolled(inner: QWidget) -> QScrollArea:
    s = QScrollArea()
    s.setWidgetResizable(True)
    s.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    s.setWidget(inner)
    return s


# ---------------------------------------------------------------------------- adding a cage
class CageDialog(QDialog):
    """A new cage: its name, group, the folder of its camera files and its mice (up to four)."""

    def __init__(self, parent: QWidget | None = None, taken: set[str] | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Add a cage")
        self.taken = taken or set()
        self.result_cage: Cage | None = None
        lay = QVBoxLayout(self)
        form = QFormLayout()
        self.name = QLineEdit()
        self.name.setPlaceholderText("for example cage 01")
        form.addRow("Cage name", self.name)
        self.group = QLineEdit()
        self.group.setPlaceholderText("for example control")
        form.addRow("Group", self.group)
        frow = QHBoxLayout()
        self.folder = QLineEdit()
        self.folder.setPlaceholderText("the folder the cage's camera writes its files to")
        frow.addWidget(self.folder, 1)
        choose = QPushButton("Choose…")
        choose.clicked.connect(self._choose_folder)
        frow.addWidget(choose)
        form.addRow("Camera files", frow)
        lay.addLayout(form)
        lay.addWidget(label("The mice (two to four): a name for each, and its mark as you would describe it "
                            "(“shoulder patch”, “tail stripes”, “unmarked”).", "muted"))
        grid = QGridLayout()
        grid.addWidget(label("Name", "muted", wrap=False), 0, 1)
        grid.addWidget(label("Mark", "muted", wrap=False), 0, 2)
        self.mouse_names: list[QLineEdit] = []
        self.mouse_marks: list[QLineEdit] = []
        for i in range(MAX_MICE):
            grid.addWidget(label(f"Mouse {i + 1}", wrap=False), i + 1, 0)
            n, m = QLineEdit(), QLineEdit()
            grid.addWidget(n, i + 1, 1)
            grid.addWidget(m, i + 1, 2)
            self.mouse_names.append(n)
            self.mouse_marks.append(m)
        grid.setColumnStretch(2, 1)
        lay.addLayout(grid)
        self.error = label("", "error")
        lay.addWidget(self.error)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Add the cage")
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)
        self.resize(560, 0)

    def _choose_folder(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "The cage's camera files")
        if d:
            self.folder.setText(d)

    def cage(self) -> Cage:
        """The cage as typed (raises ValueError with plain words)."""
        name = self.name.text().strip()
        if not name:
            raise ValueError("Give the cage a name.")
        if name in self.taken:
            raise ValueError(f"There is already a cage named {name}.")
        folder = self.folder.text().strip()
        if not folder or not Path(folder).is_dir():
            raise ValueError("Choose the folder of the cage's camera files.")
        mice = [Mouse(name=n.text().strip(), mark=m.text().strip())
                for n, m in zip(self.mouse_names, self.mouse_marks, strict=True) if n.text().strip()]
        if len(mice) < 2:
            raise ValueError("Name the cage's mice: two to four (one mouse alone is tracked as any other test).")
        if len({m.name for m in mice}) != len(mice):
            raise ValueError("Give each mouse its own name.")
        return Cage(name=name, folder=folder, group=self.group.text().strip(), mice=mice)

    def _accept(self) -> None:
        try:
            self.result_cage = self.cage()
        except ValueError as e:
            self.error.setText(str(e))
            return
        self.accept()


# ---------------------------------------------------------------------------- the cage floor
class FloorPicture(QWidget):
    """One frame of the cage, scaled to fit; clicks are reported in picture pixels."""

    def __init__(self, rgb: np.ndarray, on_click, parent: QWidget | None = None) -> None:  # noqa: ANN001
        super().__init__(parent)
        self.image = to_qimage(rgb)
        self.on_click = on_click
        self.floor: list[list[float]] = []
        self.circles: dict[str, list[list[float]]] = {}  # name -> [centre] or [centre, edge point]
        self.setMinimumSize(480, 360)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setCursor(Qt.CursorShape.CrossCursor)

    def _fit(self) -> tuple[float, float, float]:
        w, h = self.image.width(), self.image.height()
        s = min(self.width() / w, self.height() / h)
        return s, (self.width() - w * s) / 2, (self.height() - h * s) / 2

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        s, ox, oy = self._fit()
        x, y = (event.position().x() - ox) / s, (event.position().y() - oy) / s
        if 0 <= x < self.image.width() and 0 <= y < self.image.height():
            self.on_click(float(x), float(y))

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802, ARG002
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor(theme.current().video_bg))
        s, ox, oy = self._fit()
        p.drawImage(QRectF(ox, oy, self.image.width() * s, self.image.height() * s), self.image)

        def pt(xy) -> QPointF:  # noqa: ANN001
            return QPointF(ox + xy[0] * s, oy + xy[1] * s)

        col = QColor(ZONE_COLOURS["floor"])
        p.setPen(QPen(col, 2))
        if len(self.floor) >= 3:
            fill = QColor(col)
            fill.setAlpha(40)
            p.setBrush(fill)
            p.drawPolygon(QPolygonF([pt(a) for a in self.floor]))
        elif len(self.floor) == 2:
            p.drawLine(pt(self.floor[0]), pt(self.floor[1]))
        p.setBrush(col)
        for a in self.floor:
            p.drawEllipse(pt(a), 4, 4)
        for name, c in self.circles.items():
            col = QColor(ZONE_COLOURS.get(name, "#FFFFFF"))
            p.setPen(QPen(col, 2))
            p.setBrush(col)
            p.drawEllipse(pt(c[0]), 4, 4)
            if len(c) == 2:
                r = math.hypot(c[1][0] - c[0][0], c[1][1] - c[0][1]) * s
                fill = QColor(col)
                fill.setAlpha(50)
                p.setBrush(fill)
                p.drawEllipse(pt(c[0]), r, r)
                p.setPen(QColor("#FFFFFF"))
                p.drawText(pt(c[0]) + QPointF(6, -6), name)
        p.end()


class CageFloorDialog(QDialog):
    """Where the cage floor is on the picture, its scale, and optionally the shelter and the nest as circles."""

    def __init__(self, rgb: np.ndarray, arena: CageArena | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Cage floor and zones")
        self.result_arena: CageArena | None = None
        self.mode = "floor"
        lay = QHBoxLayout(self)
        self.picture = FloorPicture(rgb, self.click)
        lay.addWidget(self.picture, 1)
        side = QVBoxLayout()
        side.addWidget(label("Click what to mark, then click on the picture.", "muted"))
        self.mode_buttons: dict[str, QRadioButton] = {}
        for key, words in ZONE_KINDS:
            b = QRadioButton(words)
            b.toggled.connect(lambda on, k=key: on and self._set_mode(k))
            side.addWidget(b)
            self.mode_buttons[key] = b
        self.how = label("", "muted")
        side.addWidget(self.how)
        self.mode_buttons["floor"].setChecked(True)
        again = QPushButton("Clear this one")
        again.clicked.connect(self.clear_mode)
        side.addWidget(again)
        side.addSpacing(12)
        form = QFormLayout()
        self.px_per_cm = QDoubleSpinBox()
        self.px_per_cm.setRange(0.1, 200.0)
        self.px_per_cm.setDecimals(2)
        self.px_per_cm.setValue(5.0)
        form.addRow("Pixels per cm", self.px_per_cm)
        self.length = QDoubleSpinBox()
        self.length.setRange(2.0, 30.0)
        self.length.setDecimals(1)
        self.length.setSuffix(" cm")
        self.length.setValue(9.0)
        form.addRow("Mouse length", self.length)
        self.coat = QComboBox()
        for key, words in COAT:
            self.coat.addItem(words, key)
        form.addRow("Coat", self.coat)
        side.addLayout(form)
        side.addWidget(label("Mouse length: nose to tail base of a typical mouse in this cage.", "muted"))
        side.addStretch(1)
        self.error = label("", "error")
        side.addWidget(self.error)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Keep")
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        side.addWidget(buttons)
        holder = QWidget()
        holder.setLayout(side)
        holder.setFixedWidth(290)
        lay.addWidget(holder)
        if arena is not None:
            self.picture.floor = [list(map(float, a)) for a in arena.floor]
            self.px_per_cm.setValue(arena.px_per_cm)
            self.length.setValue(arena.animal_length_cm)
            self.coat.setCurrentIndex(max(0, self.coat.findData(arena.polarity)))
            for name, z in arena.zones.items():
                if isinstance(z, dict) and "centre" in z:
                    c = [float(v) for v in z["centre"]]
                    self.picture.circles[name] = [c, [c[0] + float(z["radius"]), c[1]]]
        self._set_mode("floor")
        self.resize(1100, 680)

    def _set_mode(self, key: str) -> None:
        self.mode = key
        self.how.setText("Click each corner of the floor in turn (at least three)." if key == "floor" else
                         f"Click the middle of the {key}, then a point on its edge.")

    def click(self, x: float, y: float) -> None:
        if self.mode == "floor":
            self.picture.floor.append([x, y])
        else:
            c = self.picture.circles.get(self.mode, [])
            self.picture.circles[self.mode] = [[x, y]] if len(c) != 1 else [c[0], [x, y]]
        self.picture.update()

    def clear_mode(self) -> None:
        if self.mode == "floor":
            self.picture.floor = []
        else:
            self.picture.circles.pop(self.mode, None)
        self.picture.update()

    def arena(self) -> CageArena:
        """The arena as marked (raises ValueError with plain words)."""
        if len(self.picture.floor) < 3:
            raise ValueError("Click at least three corners of the cage floor.")
        zones = {}
        for name, c in self.picture.circles.items():
            if len(c) == 2:
                r = math.hypot(c[1][0] - c[0][0], c[1][1] - c[0][1])
                zones[name] = {"centre": [round(c[0][0], 1), round(c[0][1], 1)], "radius": round(r, 1)}
        return CageArena(floor=[[round(x, 1), round(y, 1)] for x, y in self.picture.floor],
                         px_per_cm=float(self.px_per_cm.value()), animal_length_cm=float(self.length.value()),
                         polarity=str(self.coat.currentData()), zones=zones)

    def _accept(self) -> None:
        try:
            self.result_arena = self.arena()
        except ValueError as e:
            self.error.setText(str(e))
            return
        self.accept()


# ---------------------------------------------------------------------------- drawings
class DayCalendar(QWidget):
    """One row per day of the light cycle, 24 cells (ZT0 to ZT23), each shaded by the share of the hour recorded."""

    LEFT, TOP, CELL_H = 92, 22, 18

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.days: list[tuple[str, list[float]]] = []
        self.light_hours = 12.0

    def set_days(self, days: list[tuple[str, list[float]]], light_hours: float) -> None:
        self.days, self.light_hours = days, light_hours
        self.setMinimumHeight(self.TOP + max(1, len(days)) * self.CELL_H + 8)
        self.updateGeometry()
        self.update()

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(640, self.TOP + max(1, len(self.days)) * self.CELL_H + 8)

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802, ARG002
        th = theme.current()
        p = QPainter(self)
        cw = max(8.0, (self.width() - self.LEFT - 8) / 24.0)
        f = QFont(self.font())
        f.setPointSizeF(8.5)
        p.setFont(f)
        for h in range(24):
            x = self.LEFT + h * cw
            if h >= self.light_hours:
                p.fillRect(QRectF(x, 2, cw, self.TOP - 6), QColor(th.muted))
            if h % 3 == 0:
                p.setPen(QColor(th.accent_text if h >= self.light_hours else th.muted))
                p.drawText(QRectF(x + 2, 2, cw * 3, self.TOP - 6), Qt.AlignmentFlag.AlignVCenter, f"ZT{h}")
        if not self.days:
            p.setPen(QColor(th.muted))
            p.drawText(QRectF(self.LEFT, self.TOP, 400, self.CELL_H), Qt.AlignmentFlag.AlignVCenter,
                       "Nothing recorded yet.")
        for r, (day, hours) in enumerate(self.days):
            y = self.TOP + r * self.CELL_H
            p.setPen(QColor(th.text))
            p.drawText(QRectF(0, y, self.LEFT - 6, self.CELL_H), Qt.AlignmentFlag.AlignVCenter, day)
            for h, share in enumerate(hours):
                cell = QRectF(self.LEFT + h * cw + 1, y + 1, cw - 2, self.CELL_H - 2)
                p.fillRect(cell, QColor(th.sunken))
                if share > 0:
                    c = QColor(th.accent)
                    c.setAlpha(int(60 + 195 * min(1.0, share)))
                    p.fillRect(cell, c)
        p.end()


class Actogram(QWidget):
    """One row per day; each time bin a bar as high as the measure (the highest bin fills the row); dark hours
    shaded; bins not recorded left blank."""

    LEFT, ROW_H, BOTTOM = 92, 34, 22

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.days: list[str] = []
        self.grid = np.zeros((0, 24))
        self.light_hours = 12.0
        self.empty_words = "Choose a mouse and a measure."

    def set_data(self, days: list[str], grid: np.ndarray, light_hours: float, empty_words: str = "") -> None:
        self.days, self.grid, self.light_hours = list(days), np.asarray(grid, float), light_hours
        if empty_words:
            self.empty_words = empty_words
        self.setMinimumHeight(max(1, len(self.days)) * self.ROW_H + self.BOTTOM + 8)
        self.updateGeometry()
        self.update()

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(640, max(1, len(self.days)) * self.ROW_H + self.BOTTOM + 8)

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802, ARG002
        th = theme.current()
        p = QPainter(self)
        f = QFont(self.font())
        f.setPointSizeF(8.5)
        p.setFont(f)
        bins = self.grid.shape[1] if self.grid.ndim == 2 and self.grid.shape[1] else 24
        width = self.width() - self.LEFT - 8
        bw = width / bins
        top_val = np.nanmax(self.grid) if self.grid.size and np.isfinite(self.grid).any() else 0.0
        rows = max(1, len(self.days))
        for r in range(rows):
            y = r * self.ROW_H
            for b in range(bins):
                zt = 24.0 * b / bins
                x = self.LEFT + b * bw
                cell = QRectF(x, y + 2, bw, self.ROW_H - 4)
                p.fillRect(cell, QColor(th.sunken))
                if zt >= self.light_hours:
                    dark = QColor(th.muted)
                    dark.setAlpha(90)
                    p.fillRect(cell, dark)
                if r < len(self.days):
                    v = self.grid[r, b]
                    if np.isfinite(v) and top_val > 0:
                        hgt = (self.ROW_H - 6) * max(0.0, v) / top_val
                        p.fillRect(QRectF(x + bw * 0.1, y + self.ROW_H - 3 - hgt, bw * 0.8, hgt), QColor(th.accent))
            if r < len(self.days):
                p.setPen(QColor(th.text))
                p.drawText(QRectF(0, y, self.LEFT - 6, self.ROW_H), Qt.AlignmentFlag.AlignVCenter, self.days[r])
        y = rows * self.ROW_H
        p.setPen(QColor(th.muted))
        for zt in range(0, 25, 3):
            x = self.LEFT + width * zt / 24.0
            p.drawLine(QPointF(x, y), QPointF(x, y + 4))
            p.drawText(QRectF(x - 20, y + 4, 40, self.BOTTOM - 4), Qt.AlignmentFlag.AlignHCenter, f"ZT{zt}")
        if not self.days:
            p.setPen(QColor(th.muted))
            p.drawText(QRectF(self.LEFT + 8, 0, width - 16, self.ROW_H), Qt.AlignmentFlag.AlignVCenter,
                       self.empty_words)
        p.end()


# ---------------------------------------------------------------------------- the window
class HomeCageWindow(QWidget):
    """A home-cage study in its results folder: cages, files, names, quality and activity."""

    def __init__(self, folder: str | Path, parent: QWidget | None = None) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.ws = HomeCageWorkspace(folder)
        self.setWindowTitle(f"Home-cage study · {self.ws.folder.name}")
        self.setObjectName("page")
        self.resize(1260, 840)
        self.busy = ""  # what runs in the background now ("" nothing)
        self.stop_wanted = False
        self.strips: list[np.ndarray] = []
        self.group_choices: list[QComboBox] = []
        self.naming: list[dict] = []
        self._file_share = 0.0  # tracking progress of all the files (written by the tracking thread)
        self._files_changed = False  # a file finished (written by the tracking thread)
        self._failures: list[str] = []
        self._todo: list[str] = []
        self._done_files = 0
        self._filling = False
        self._rows_cache: dict[str, list[dict]] = {}
        self.exported: dict[str, Path] = {}
        self.ask = self._ask  # replaced in tests: (question) -> bool

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        head = QWidget()
        head.setObjectName("pageBody")
        hl = QVBoxLayout(head)
        hl.setContentsMargins(24, 16, 24, 6)
        hl.setSpacing(4)
        top = QHBoxLayout()
        top.addWidget(label("Home-cage study", "pageTitle", wrap=False))
        top.addSpacing(14)
        top.addWidget(label(str(self.ws.folder), "muted", wrap=False))
        top.addStretch(1)
        self.export_button = QPushButton("Export tables")
        self.export_button.setObjectName("primary")
        self.export_button.setToolTip("Write every cage's measures per mouse and time bin, and the daily quality "
                                      "lines, as two CSV tables in the results folder")
        self.export_button.clicked.connect(self.export)
        top.addWidget(self.export_button)
        hl.addLayout(top)
        status_row = QHBoxLayout()
        self.busy_bar = QProgressBar()
        self.busy_bar.setRange(0, 0)
        self.busy_bar.setFixedWidth(120)
        self.busy_bar.setVisible(False)
        status_row.addWidget(self.busy_bar)
        self.status = label("", "muted")
        status_row.addWidget(self.status, 1)
        hl.addLayout(status_row)
        outer.addWidget(head)

        body = QWidget()
        body.setObjectName("pageBody")
        bl = QHBoxLayout(body)
        bl.setContentsMargins(24, 6, 24, 18)
        bl.setSpacing(14)
        left, ll = card()
        left.setFixedWidth(270)
        ll.addWidget(label("Cages", "sectionTitle"))
        self.cage_list = QListWidget()
        self.cage_list.currentRowChanged.connect(self._cage_chosen)
        ll.addWidget(self.cage_list, 1)
        crow = QHBoxLayout()
        self.add_button = QPushButton("Add cage…")
        self.add_button.clicked.connect(self.choose_cage)
        crow.addWidget(self.add_button)
        self.remove_button = QPushButton("Remove")
        self.remove_button.setToolTip("Take the cage out of the study (its tracked files stay in the results folder)")
        self.remove_button.clicked.connect(self.remove_cage)
        crow.addWidget(self.remove_button)
        ll.addLayout(crow)
        bl.addWidget(left)
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.tabs.addTab(self._study_tab(), "Study")
        self.tabs.addTab(self._files_tab(), "Files")
        self.tabs.addTab(self._names_tab(), "Names")
        self.tabs.addTab(self._quality_tab(), "Quality")
        self.tabs.addTab(self._activity_tab(), "Activity")
        self.tabs.currentChanged.connect(self._tab_changed)
        bl.addWidget(self.tabs, 1)
        outer.addWidget(body, 1)

        self._timer = QTimer(self)
        self._timer.setInterval(250)
        self._timer.timeout.connect(self._show_progress)
        self._fill_study()
        self._fill_cages()

    # ------------------------------------------------------------------ small helpers
    @property
    def cage(self) -> str | None:
        item = self.cage_list.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item is not None else None

    def _ask(self, question: str) -> bool:
        return QMessageBox.question(self, "Home-cage study", question) == QMessageBox.StandardButton.Yes

    def say(self, words: str, error: bool = False) -> None:
        self.status.setObjectName("error" if error else "muted")
        self.status.setStyleSheet("")
        self.status.style().unpolish(self.status)
        self.status.style().polish(self.status)
        self.status.setText(words)

    def _set_busy(self, what: str) -> None:
        self.busy = what
        self.busy_bar.setVisible(bool(what))
        for b in (self.export_button, self.add_button, self.remove_button, self.floor_button, self.track_button,
                  self.learn_button, self.save_names_button, self.name_files_button, self.read_events_button):
            b.setEnabled(not what)
        self.stop_button.setVisible(what == "tracking")
        self.track_bar.setVisible(what == "tracking")
        if not what:
            self._refresh_names_buttons()
            self._refresh_files_buttons()

    def _failed(self, what: str):  # noqa: ANN202
        def fail(exc: BaseException, tb: str) -> None:  # noqa: ARG001
            self._timer.stop()
            self._set_busy("")
            self.say(f"{what} stopped: {exc}", error=True)
        return fail

    # ------------------------------------------------------------------ study tab
    def _study_tab(self) -> QWidget:
        inner = QWidget()
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(0, 10, 8, 0)
        lay.setSpacing(12)
        c, cl = card()
        cl.addWidget(label("The study", "sectionTitle"))
        form = QFormLayout()
        form.setHorizontalSpacing(16)
        self.study_name = QLineEdit()
        self.study_name.editingFinished.connect(self._study_edited)
        form.addRow("Name", self.study_name)
        self.lights_on = QTimeEdit()
        self.lights_on.setDisplayFormat("HH:mm")
        self.lights_on.timeChanged.connect(self._study_edited)
        form.addRow("Lights on at", self.lights_on)
        self.light_hours = QDoubleSpinBox()
        self.light_hours.setRange(1.0, 23.0)
        self.light_hours.setDecimals(1)
        self.light_hours.setSuffix(" h")
        self.light_hours.valueChanged.connect(self._study_edited)
        form.addRow("Hours of light", self.light_hours)
        self.bin_box = QComboBox()
        for m in BINS:
            self.bin_box.addItem(f"{m} minutes" if m < 60 else f"{m // 60} hour{'s' if m > 60 else ''}", m)
        self.bin_box.currentIndexChanged.connect(self._study_edited)
        form.addRow("Time bin", self.bin_box)
        cl.addLayout(form)
        cl.addWidget(label("Times are the room's wall clock. A day of the study runs from one lights-on to the next "
                           "(ZT0 is lights on); measures are summed per time bin.", "muted"))
        lay.addWidget(c)
        e, el = card()
        el.addWidget(label("What happened when", "sectionTitle"))
        el.addWidget(label("Cage changes, stressors, marking, weighing, people in the room. A CSV file with the "
                           "columns start, kind and, if you like, end, cage (empty for every cage) and note.",
                           "muted"))
        self.events_table = _table(EVENT_HEADERS)
        self.events_table.setMinimumHeight(180)
        el.addWidget(self.events_table, 1)
        erow = QHBoxLayout()
        self.read_events_button = QPushButton("Read events from a CSV file…")
        self.read_events_button.clicked.connect(self.choose_events)
        erow.addWidget(self.read_events_button)
        self.remove_events_button = QPushButton("Remove selected")
        self.remove_events_button.clicked.connect(self.remove_events)
        erow.addWidget(self.remove_events_button)
        erow.addStretch(1)
        el.addLayout(erow)
        lay.addWidget(e, 1)
        return _scrolled(inner)

    def _fill_study(self) -> None:
        s = self.ws.study
        self._filling = True
        self.study_name.setText(s.name)
        self.lights_on.setTime(QTime.fromString(s.lights.lights_on, "HH:mm"))
        self.light_hours.setValue(s.lights.light_hours)
        i = self.bin_box.findData(s.bin_minutes)
        if i < 0:
            self.bin_box.addItem(f"{s.bin_minutes} minutes", s.bin_minutes)
            i = self.bin_box.count() - 1
        self.bin_box.setCurrentIndex(i)
        self._filling = False
        self._fill_events()

    def _study_edited(self, *_args) -> None:  # noqa: ANN002
        if self._filling:
            return
        s = self.ws.study
        s.name = self.study_name.text().strip() or "Home-cage study"
        s.lights = LightSchedule(lights_on=self.lights_on.time().toString("HH:mm"),
                                 light_hours=float(self.light_hours.value()))
        s.bin_minutes = int(self.bin_box.currentData())
        self.ws.save()
        self._rows_cache.clear()
        self.say("Saved.")

    def _fill_events(self) -> None:
        t = self.events_table
        t.setRowCount(0)
        for e in sorted(self.ws.study.events, key=lambda e: e.start):
            r = t.rowCount()
            t.insertRow(r)
            for c, text in enumerate((e.start.strftime("%Y-%m-%d %H:%M"),
                                      e.end.strftime("%Y-%m-%d %H:%M") if e.end else "",
                                      e.cage or "every cage", e.kind.replace("_", " "), e.note)):
                t.setItem(r, c, _item(text))

    def add_events(self, events: list[Event]) -> int:
        """Add events not already in the study; returns how many were new."""
        have = {(e.start, e.kind, e.cage, e.end, e.note) for e in self.ws.study.events}
        new = [e for e in events if (e.start, e.kind, e.cage, e.end, e.note) not in have]
        self.ws.study.events = self.ws.study.events + new
        self.ws.save()
        self._fill_events()
        return len(new)

    def read_events(self, path: str | Path) -> None:
        try:
            events = read_events_csv(path)
        except (OSError, ValueError) as e:
            self.say(f"The events file could not be read: {e}", error=True)
            return
        n = self.add_events(events)
        self.say(f"{n} event{'s' if n != 1 else ''} added from {Path(path).name}"
                 + (f" ({len(events) - n} already listed)." if len(events) > n else "."))

    def choose_events(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Events", "", "CSV files (*.csv);;All files (*)")
        if path:
            self.read_events(path)

    def remove_events(self) -> None:
        rows = sorted({i.row() for i in self.events_table.selectedIndexes()})
        if not rows:
            return
        listed = sorted(self.ws.study.events, key=lambda e: e.start)
        gone = {id(listed[r]) for r in rows}
        self.ws.study.events = [e for e in self.ws.study.events if id(e) not in gone]
        self.ws.save()
        self._fill_events()

    # ------------------------------------------------------------------ cages
    def _fill_cages(self, choose: str | None = None) -> None:
        keep = choose or self.cage
        self.cage_list.blockSignals(True)
        self.cage_list.clear()
        for c in self.ws.study.cages:
            words = [c.name] + ([c.group] if c.group else []) + [f"{len(c.mice)} mice" if len(c.mice) != 1
                                                                  else "1 mouse"]
            it = QListWidgetItem("  ·  ".join(words))
            it.setData(Qt.ItemDataRole.UserRole, c.name)
            self.cage_list.addItem(it)
        self.cage_list.blockSignals(False)
        names = [c.name for c in self.ws.study.cages]
        if names:
            self.cage_list.setCurrentRow(names.index(keep) if keep in names else 0)
        self._cage_chosen()

    def add_cage(self, cage: Cage) -> None:
        """Add a cage to the study (what the Add cage dialog calls)."""
        self.ws.add_cage(cage)
        self._fill_cages(choose=cage.name)
        self.say(f"Cage {cage.name} added. Next: on Files, mark the cage floor.")

    def choose_cage(self) -> None:
        d = CageDialog(self, taken={c.name for c in self.ws.study.cages})
        if d.exec() and d.result_cage is not None:
            self.add_cage(d.result_cage)

    def remove_cage(self) -> None:
        cage = self.cage
        if cage is None or not self.ask(f"Take cage {cage} out of the study? Its tracked files stay in the results "
                                        "folder."):
            return
        self.ws.study.cages = [c for c in self.ws.study.cages if c.name != cage]
        self.ws.save()
        self._rows_cache.pop(cage, None)
        self._fill_cages()

    def _cage_chosen(self, *_args) -> None:  # noqa: ANN002
        has = self.cage is not None
        for i in range(1, self.tabs.count()):
            self.tabs.setTabEnabled(i, has)
        self.remove_button.setEnabled(has and not self.busy)
        self.strips = self.ws.strips(self.cage) if has else []  # kept from the last learning
        self.naming = []
        self.refresh_cage()

    def _tab_changed(self, i: int) -> None:  # noqa: ARG002
        self.refresh_cage()

    def refresh_cage(self) -> None:
        """Fill the tab on show for the chosen cage."""
        if self.cage is None:
            return
        w = self.tabs.currentIndex()
        if w == 1:
            self.refresh_files()
        elif w == 2:
            self.refresh_names()
        elif w == 3:
            self.refresh_quality()
        elif w == 4:
            self.refresh_activity()

    # ------------------------------------------------------------------ files tab
    def _files_tab(self) -> QWidget:
        inner = QWidget()
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(0, 10, 8, 0)
        lay.setSpacing(12)
        c, cl = card()
        self.cage_words = label("", "sectionTitle")
        cl.addWidget(self.cage_words)
        self.folder_words = label("", "", wrap=False)
        cl.addWidget(self.folder_words)
        self.arena_words = label("", "muted")
        cl.addWidget(self.arena_words)
        row = QHBoxLayout()
        self.floor_button = QPushButton("Cage floor and zones…")
        self.floor_button.setToolTip("Mark the cage floor on a picture from the first file, its scale, and the "
                                     "shelter and nest if you want time in them")
        self.floor_button.clicked.connect(self.choose_floor)
        row.addWidget(self.floor_button)
        self.track_button = QPushButton("Track the files not yet tracked")
        self.track_button.setObjectName("primary")
        self.track_button.clicked.connect(self.start_tracking)
        row.addWidget(self.track_button)
        self.track_bar = QProgressBar()
        self.track_bar.setRange(0, 1000)
        self.track_bar.setFixedWidth(160)
        self.track_bar.setVisible(False)
        row.addWidget(self.track_bar)
        self.stop_button = QPushButton("Stop")
        self.stop_button.setToolTip("Stop now; files not finished are tracked next time")
        self.stop_button.clicked.connect(self.stop_tracking)
        self.stop_button.setVisible(False)
        row.addWidget(self.stop_button)
        row.addStretch(1)
        cl.addLayout(row)
        lay.addWidget(c)
        t, tl = card()
        tl.addWidget(label("The cage's files", "sectionTitle"))
        self.files_table = _table(FILE_HEADERS)
        tl.addWidget(self.files_table, 1)
        self.files_words = label("", "muted")
        tl.addWidget(self.files_words)
        lay.addWidget(t, 1)
        return inner

    def refresh_files(self) -> None:
        cage = self.cage
        if cage is None:
            return
        c = self.ws.study.cage(cage)
        mice = ", ".join(f"{m.name} ({m.mark})" if m.mark else m.name for m in c.mice)
        self.cage_words.setText(f"Cage {cage}{' · ' + c.group if c.group else ''} · mice: {mice}")
        self.folder_words.setText(f"Camera files in {c.folder or '(no folder chosen)'}")
        arena = self.ws.arena(cage)
        if arena is None:
            self.arena_words.setText("Mark the cage floor first: Cage floor and zones.")
        else:
            zones = ", ".join(arena.zones) or "none"
            self.arena_words.setText(f"Floor marked ({len(arena.floor)} corners), {arena.px_per_cm:g} pixels per cm, "
                                     f"mice {arena.animal_length_cm:g} cm long; zones: {zones}.")
        files = self.ws.files(cage)
        t = self.files_table
        t.setRowCount(0)
        for f in files:
            r = t.rowCount()
            t.insertRow(r)
            for col, text in enumerate((f.name, f.start or "unknown", length_words(f.hours),
                                        "yes" if f.tracked else "no", "yes" if f.named else "no", f.problem)):
                t.setItem(r, col, _item(text))
        n_tracked = sum(f.tracked for f in files)
        self.files_words.setText(f"{len(files)} file{'s' if len(files) != 1 else ''}, {n_tracked} tracked." if files
                                 else "No camera files found in the cage's folder.")
        self._refresh_files_buttons(files)

    def _refresh_files_buttons(self, files=None) -> None:  # noqa: ANN001
        cage = self.cage
        if cage is None or self.busy:
            return
        files = files if files is not None else self.ws.files(cage)
        has_arena = self.ws.arena(cage) is not None
        todo = [f for f in files if not f.tracked and not f.problem]
        self.floor_button.setEnabled(any(not f.problem for f in files))
        self.track_button.setEnabled(has_arena and bool(todo))
        self.track_button.setText(f"Track the {len(todo)} file{'s' if len(todo) != 1 else ''} not yet tracked"
                                  if todo else "Every file is tracked")

    def first_frame(self, cage: str) -> np.ndarray:
        """The first frame of the cage's first readable file, RGB."""
        from vole.video import VideoReader

        c = self.ws.study.cage(cage)
        first = next(f for f in self.ws.files(cage) if not f.problem)
        with VideoReader(Path(c.folder) / first.name) as r:
            bgr = r.read(0, "bgr")
        return np.ascontiguousarray(bgr[..., ::-1])

    def choose_floor(self) -> None:
        cage = self.cage
        if cage is None:
            return
        try:
            rgb = self.first_frame(cage)
        except (StopIteration, OSError, ValueError) as e:
            self.say(f"No picture to mark the floor on: {e}" if str(e) else "No readable file in the cage's folder.",
                     error=True)
            return
        d = CageFloorDialog(rgb, self.ws.arena(cage), self)
        if d.exec() and d.result_arena is not None:
            self.set_arena(d.result_arena)

    def set_arena(self, arena: CageArena) -> None:
        """Keep the cage floor (what the floor dialog calls)."""
        cage = self.cage
        self.ws.set_arena(cage, arena)
        self._rows_cache.pop(cage, None)
        self.say(f"Cage {cage}: floor kept.")
        self.refresh_files()

    def start_tracking(self) -> None:
        from vole.machine import homecage_processes

        cage = self.cage
        if cage is None or self.busy:
            return
        self._todo = [f.name for f in self.ws.files(cage) if not f.tracked and not f.problem]
        if not self._todo:
            return
        self._tracking_cage, self._done_files, self._total = cage, 0, len(self._todo)
        self._file_share = 0.0
        self._files_changed = False
        self._failures: list[str] = []
        self.stop_wanted = False
        self._set_busy("tracking")
        self._timer.start()
        n = homecage_processes(len(self._todo))
        self.say(f"Cage {cage}: tracking {self._total} file{'s' if self._total != 1 else ''}"
                 + (f", {n} at a time…" if n > 1 else "…"))

        def progress(x: float) -> None:  # the share of all the files (written by the tracking thread)
            self._file_share = float(x)

        def on_file(_cage: str, name: str, value: object) -> None:  # tracking thread: the timer shows it
            if isinstance(value, dict):
                self._done_files += 1
            else:
                self._failures.append(f"{name}: {value}")
            self._files_changed = True

        def done(_out: dict) -> None:
            self._timer.stop()
            self._set_busy("")
            left = self._total - self._done_files - len(self._failures)
            words = (f"Cage {cage}: {self._done_files} file{'s' if self._done_files != 1 else ''} tracked"
                     + (f", stopped ({left} still to track)." if left and self.stop_wanted else "."))
            if self._failures:
                self.say(words + " Could not track " + "; ".join(self._failures), error=True)
            else:
                self.say(words)
            self._rows_cache.pop(cage, None)
            self.refresh_cage()

        jobs = [(cage, name) for name in self._todo]
        run_in_thread(lambda: self.ws.track_jobs(jobs, processes=n, progress=progress,
                                                 stop=lambda: self.stop_wanted, on_file=on_file),
                      done, self._failed("Tracking"))

    def _show_progress(self) -> None:
        if self.busy == "tracking" and self._total:
            self.track_bar.setValue(int(1000 * min(1.0, self._file_share)))
            if self._files_changed:
                self._files_changed = False
                if self.tabs.currentIndex() == 1 and self.cage == self._tracking_cage:
                    self.refresh_files()

    def stop_tracking(self) -> None:
        self.stop_wanted = True
        self.say("Stopping… the files being tracked now are left untracked and will be tracked next time.")

    # ------------------------------------------------------------------ names tab
    def _names_tab(self) -> QWidget:
        from vole.identity.learn import available

        inner = QWidget()
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(0, 10, 8, 0)
        lay.setSpacing(12)
        c, cl = card()
        cl.addWidget(label("Which mouse is which", "sectionTitle"))
        cl.addWidget(label("Vole learns what each mouse looks like from the cage's first tracked files, then shows "
                           "you the pictures of each group it found. Choose which mouse each group is, save, and "
                           "name every file.", "muted"))
        self.torch_ok = available()
        self.names_warning = label("Learning what the mice look like needs the 'train' add-on (PyTorch), which this "
                                   "installation does not have.", "warning")
        self.names_warning.setVisible(not self.torch_ok)
        cl.addWidget(self.names_warning)
        row = QHBoxLayout()
        self.learn_button = QPushButton("Learn what the mice look like")
        self.learn_button.setObjectName("primary")
        self.learn_button.clicked.connect(self.start_learning)
        row.addWidget(self.learn_button)
        self.save_names_button = QPushButton("Save names")
        self.save_names_button.clicked.connect(self.save_names)
        row.addWidget(self.save_names_button)
        self.name_files_button = QPushButton("Name every file")
        self.name_files_button.setToolTip("Give every tracked file the cage's names, in order of time")
        self.name_files_button.clicked.connect(self.start_naming)
        row.addWidget(self.name_files_button)
        row.addStretch(1)
        cl.addLayout(row)
        self.model_words = label("", "muted")
        cl.addWidget(self.model_words)
        lay.addWidget(c)
        g, self.groups_layout = card()
        self.groups_card = g
        lay.addWidget(g)
        n, nl = card()
        self.naming_card = n
        nl.addWidget(label("Files named", "sectionTitle"))
        self.naming_table = _table(NAMING_HEADERS)
        self.naming_table.setMinimumHeight(140)
        nl.addWidget(self.naming_table)
        lay.addWidget(n)
        lay.addStretch(1)
        return _scrolled(inner)

    def _refresh_names_buttons(self) -> None:
        cage = self.cage
        if cage is None or self.busy:
            return
        model = self.ws.model(cage)
        tracked = any(f.tracked for f in self.ws.files(cage))
        self.learn_button.setEnabled(self.torch_ok and tracked)
        self.save_names_button.setEnabled(bool(self.strips) and model is not None)
        self.name_files_button.setEnabled(self.torch_ok and model is not None
                                          and not model.names[0].startswith("group_"))

    def refresh_names(self) -> None:
        cage = self.cage
        if cage is None:
            return
        model = self.ws.model(cage)
        if model is None:
            words = ("Track some files first (on Files), with the mice awake and apart in some of them."
                     if not any(f.tracked for f in self.ws.files(cage)) else
                     "Not learned yet.")
        elif model.names[0].startswith("group_"):
            words = ("Learned. Choose which mouse each group is, then Save names." if self.strips else
                     "Learned, not named yet: learn again to see the groups' pictures and name them.")
        else:
            words = "Named: " + ", ".join(f"group {i + 1} is {n}" for i, n in enumerate(model.names)) + "."
        self.model_words.setText(words)
        self._show_strips()
        self._show_naming()
        self._refresh_names_buttons()

    def _show_strips(self) -> None:
        lay = self.groups_layout
        while lay.count():
            it = lay.takeAt(0)
            if it.widget() is not None:
                it.widget().deleteLater()
            elif it.layout() is not None:
                sub = it.layout()
                while sub.count():
                    w = sub.takeAt(0).widget()
                    if w is not None:
                        w.deleteLater()
        self.group_choices = []
        self.groups_card.setVisible(bool(self.strips))
        if not self.strips:
            return
        lay.addWidget(label("The groups found: which mouse is each?", "sectionTitle"))
        mice = [m.name for m in self.ws.study.cage(self.cage).mice]
        for k, strip in enumerate(self.strips):
            row = QHBoxLayout()
            row.addWidget(label(f"Group {k + 1}", wrap=False))
            pic = QLabel()
            img = to_qimage(np.ascontiguousarray(np.asarray(strip).astype(np.uint8)))
            h = 72
            pix = QPixmap.fromImage(img).scaledToHeight(h, Qt.TransformationMode.SmoothTransformation)
            pic.setPixmap(pix)
            pic.setFixedSize(pix.size())
            row.addWidget(pic, 1, Qt.AlignmentFlag.AlignLeft)
            box = QComboBox()
            for m in mice:
                box.addItem(m)
            box.setCurrentIndex(min(k, len(mice) - 1))
            box.setMinimumWidth(140)
            row.addWidget(box)
            self.group_choices.append(box)
            lay.addLayout(row)

    def start_learning(self) -> None:
        cage = self.cage
        if cage is None or self.busy:
            return
        self._set_busy("learning")
        self.say(f"Cage {cage}: learning what the mice look like (a few minutes)…")

        def done(strips: list[np.ndarray]) -> None:
            self._set_busy("")
            self.show_groups(strips)
            self.say(f"Cage {cage}: {len(strips)} groups found. Choose which mouse each is, then Save names.")

        run_in_thread(lambda: self.ws.learn_cage(cage), done, self._failed("Learning"))

    def show_groups(self, strips: list[np.ndarray]) -> None:
        """Show one picture strip per group with a choice of the cage's mice."""
        self.strips = list(strips)
        if self.tabs.currentIndex() != 2:
            self.tabs.setCurrentIndex(2)
        else:
            self.refresh_names()

    def save_names(self) -> None:
        cage = self.cage
        names = {k: box.currentText() for k, box in enumerate(self.group_choices)}
        if len(set(names.values())) != len(names):
            self.say("Give every group a different mouse.", error=True)
            return
        try:
            self.ws.name_mice(cage, names)
        except ValueError as e:
            self.say(str(e), error=True)
            return
        self.say(f"Cage {cage}: names saved. Next: Name every file.")
        self.refresh_names()

    def start_naming(self) -> None:
        cage = self.cage
        if cage is None or self.busy:
            return
        self._set_busy("naming")
        self.say(f"Cage {cage}: naming every tracked file…")

        def done(rows: list[dict]) -> None:
            self._set_busy("")
            self.naming = rows
            self._rows_cache.pop(cage, None)
            failed = sum(not r.get("passed") for r in rows)
            self.say(f"Cage {cage}: {len(rows)} file{'s' if len(rows) != 1 else ''} named"
                     + (f"; in {failed} the look did not pass its check, so their mice are counted together only."
                        if failed else "."))
            self.refresh_names()

        run_in_thread(lambda: self.ws.name_files(cage), done, self._failed("Naming"))

    def _show_naming(self) -> None:
        t = self.naming_table
        t.setRowCount(0)
        self.naming_card.setVisible(bool(self.naming))
        for r in self.naming:
            i = t.rowCount()
            t.insertRow(i)
            sure = r.get("names_sure")
            note = "" if r.get("passed") else "mice counted together only (no names)"
            for col, text in enumerate((r["file"], "passed" if r.get("passed") else "did not pass",
                                        "–" if sure is None or not np.isfinite(sure) else f"{100 * sure:.0f}%", note)):
                t.setItem(i, col, _item(text))

    # ------------------------------------------------------------------ quality tab
    def _quality_tab(self) -> QWidget:
        inner = QWidget()
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(0, 10, 8, 0)
        lay.setSpacing(12)
        c, cl = card()
        cl.addWidget(label("Each day", "sectionTitle"))
        self.quality_lines = label("", "")
        self.quality_lines.setTextFormat(Qt.TextFormat.PlainText)
        cl.addWidget(self.quality_lines)
        lay.addWidget(c)
        k, kl = card()
        kl.addWidget(label("Hours recorded", "sectionTitle"))
        kl.addWidget(label("One row per day of the light cycle, one cell per hour from lights on (ZT0); the darker "
                           "the cell, the more of that hour was recorded. Dark hours are marked above.", "muted"))
        self.calendar = DayCalendar()
        kl.addWidget(self.calendar)
        lay.addWidget(k)
        lay.addStretch(1)
        return _scrolled(inner)

    def refresh_quality(self) -> None:
        cage = self.cage
        if cage is None:
            return
        try:
            days = self.ws.quality(cage)
        except (OSError, ValueError) as e:
            self.say(f"The quality could not be read: {e}", error=True)
            days = []
        self.quality_lines.setText("\n".join(d["line"] for d in days) if days else
                                   "Nothing tracked yet: track the cage's files on Files.")
        self.calendar.set_days([(d["day"], d["hours"]) for d in days], self.ws.study.lights.light_hours)

    # ------------------------------------------------------------------ activity tab
    def _activity_tab(self) -> QWidget:
        inner = QWidget()
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(0, 10, 8, 0)
        lay.setSpacing(12)
        c, cl = card()
        cl.addWidget(label("Activity over the days", "sectionTitle"))
        row = QHBoxLayout()
        row.addWidget(label("Mouse", wrap=False))
        self.mouse_box = QComboBox()
        self.mouse_box.setMinimumWidth(140)
        self.mouse_box.currentIndexChanged.connect(self._actogram_choice)
        row.addWidget(self.mouse_box)
        row.addSpacing(16)
        row.addWidget(label("Measure", wrap=False))
        self.measure_box = QComboBox()
        self.measure_box.setMinimumWidth(240)
        self.measure_box.currentIndexChanged.connect(self._actogram_choice)
        row.addWidget(self.measure_box)
        row.addStretch(1)
        cl.addLayout(row)
        cl.addWidget(label("One row per day of the light cycle, from lights on (ZT0); each bar is one time bin, as "
                           "high as the measure (the highest bin fills the row). Shaded: dark hours. No bar: not "
                           "recorded, or none.", "muted"))
        self.actogram = Actogram()
        cl.addWidget(self.actogram)
        self.actogram_words = label("", "muted")
        cl.addWidget(self.actogram_words)
        lay.addWidget(c)
        lay.addStretch(1)
        return _scrolled(inner)

    def _rows(self, cage: str) -> list[dict]:
        if cage not in self._rows_cache:
            self._rows_cache[cage] = self.ws.measure_rows(cage) if self.ws.arena(cage) is not None else []
        return self._rows_cache[cage]

    def refresh_activity(self) -> None:
        cage = self.cage
        if cage is None:
            return
        rows = self._rows(cage)
        mice = sorted({r["mouse"] for r in rows if "+" not in r["mouse"]})
        keep = self.mouse_box.currentText()
        self._filling = True
        self.mouse_box.clear()
        self.mouse_box.addItems(mice)
        if keep in mice:
            self.mouse_box.setCurrentText(keep)
        self._filling = False
        self._fill_measures()
        self.draw_actogram()

    def _fill_measures(self) -> None:
        cage, mouse = self.cage, self.mouse_box.currentText()
        found = {r["measure"] for r in self._rows(cage) if r["mouse"] == mouse} if cage else set()
        order = [m for m in FIRST_MEASURES if m in found]
        order += sorted(m for m in found if m.startswith("zone_") and m not in order)
        order += sorted(m for m in found if m not in order)
        keep = self.measure_box.currentData()
        self._filling = True
        self.measure_box.clear()
        for m in order:
            self.measure_box.addItem(measure_words(m), m)
        i = self.measure_box.findData(keep)
        self.measure_box.setCurrentIndex(i if i >= 0 else 0)
        self._filling = False

    def _actogram_choice(self, *_args) -> None:  # noqa: ANN002
        if self._filling:
            return
        if self.sender() is self.mouse_box:
            self._fill_measures()
        self.draw_actogram()

    def draw_actogram(self) -> None:
        cage, mouse, measure = self.cage, self.mouse_box.currentText(), self.measure_box.currentData()
        lh = self.ws.study.lights.light_hours
        if not cage or not mouse or not measure:
            self.actogram.set_data([], np.zeros((0, 24)), lh, "Nothing tracked yet: track the cage's files on Files.")
            self.actogram_words.setText("")
            return
        days, grid = self.ws.actogram(cage, mouse, measure)
        self.actogram.set_data(days, grid, lh)
        top = np.nanmax(grid) if grid.size and np.isfinite(grid).any() else float("nan")
        self.actogram_words.setText(f"{mouse}, {measure_words(measure).lower()}: highest bin "
                                    f"{top:.4g} over {len(days)} day{'s' if len(days) != 1 else ''}."
                                    if np.isfinite(top) else "")

    # ------------------------------------------------------------------ export
    def export(self) -> None:
        if self.busy:
            return
        self._set_busy("exporting")
        self.say("Writing the tables…")

        def done(paths: dict) -> None:
            self._set_busy("")
            self.exported = paths
            self.say(f"Written in {self.ws.folder}: {paths['measures'].name} (measures per mouse and time bin) and "
                     f"{paths['quality'].name} (one line per cage and day).")

        run_in_thread(self.ws.export, done, self._failed("Export"))

    def closeEvent(self, event) -> None:  # noqa: ANN001, N802
        if self.busy == "tracking":
            self.stop_wanted = True
        super().closeEvent(event)


def open_study(folder: str | Path, parent: QWidget | None = None) -> HomeCageWindow:
    """Open (or start) a home-cage study in a results folder and show its window."""
    w = HomeCageWindow(folder, parent)
    w.show()
    return w

