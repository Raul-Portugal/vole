"""The test builder: name a test, its zones and its measures, without code. The test is kept as a
``vole.measures.builder.BuiltTest``; its zones are drawn on the Arena step."""

from __future__ import annotations

import re
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QPushButton,
    QScrollArea,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from vole.measures.builder import (
    CHOICES,
    FLOOR_ZONE,
    BuilderError,
    BuiltTest,
    load_test,
    make_formula,
    make_measure,
    save_test,
    slug,
)

from .widgets import card, label

ZONE_NAME_WORDS = ("Zone names are kept in lower case with _ for spaces, so that formulas can use them: "
                   "“Novel object” becomes novel_object. The rest of the floor, outside every zone, is "
                   "already there as “Elsewhere on the floor”.")
DEPTH_WORDS = ("The body centre must be this far inside a zone to enter it, and this far outside to leave it; at 0 "
               "the line itself decides. A little depth stops an animal sitting on an edge from making many "
               "entries, but in a small zone (an object a few cm across) it makes the zone hard to enter and slow "
               "to leave: keep it at 0 there, or under a quarter of the zone's width. Where zones overlap, the "
               "animal is in the one its body centre is deepest in.")
ZONES_NEEDED = {"none": "This measure is about the whole test: no zones.",
                "one or more": "Tick one zone, or several to count them together.",
                "two or more": "Tick two or more zones: the order of entries among them is used."}
FORMULA_EXAMPLE = "(novel_time - familiar_time) / (novel_time + familiar_time)"
UNITS = {"s": "s", "count": "count", "%": "%", "cm": "cm", "cm/s": "cm/s", "": ""}


def zone_words(zone: str) -> str:
    return "Elsewhere on the floor" if zone == FLOOR_ZONE else zone.replace("_", " ")


def _restyle(widget: QWidget, name: str) -> None:
    widget.setObjectName(name)
    widget.style().unpolish(widget)
    widget.style().polish(widget)


class TestBuilderDialog(QDialog):
    """Build or change a test: its name and length, the entry rule, its zones (names only) and its
    measures, picked from a list or written as formulas over other measures."""

    __test__ = False  # not a pytest test class, despite its name

    def __init__(self, test: BuiltTest | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Build a test")
        self.resize(1060, 680)
        self.zones: list[str] = []
        self.measures: list[tuple[str, dict]] = []

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        body = QWidget()
        body.setObjectName("pageBody")
        bl = QVBoxLayout(body)
        bl.setContentsMargins(20, 16, 20, 12)
        bl.setSpacing(12)
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setFrameShape(QFrame.Shape.NoFrame)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        area.setWidget(body)
        outer.addWidget(area, 1)

        bl.addWidget(label("Name the zones of your test and choose what to measure in them. You draw the zones "
                           "on a frame of your video in the Arena step.", "pageIntro"))

        # ---------------------------------------------------------------- the test
        top, tl = card(margins=14)
        tl.addWidget(label("The test", "sectionTitle"))
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(8)
        grid.addWidget(QLabel("Name"), 0, 0)
        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("e.g. Novel object recognition, test day")
        grid.addWidget(self.name_edit, 0, 1, 1, 3)
        grid.addWidget(QLabel("Length of the test"), 1, 0)
        self.length = QDoubleSpinBox()
        self.length.setRange(0.5, 180.0)
        self.length.setSingleStep(0.5)
        self.length.setDecimals(1)
        self.length.setSuffix(" min")
        self.length.setValue(5.0)
        grid.addWidget(self.length, 1, 1)
        self.whole_video = QCheckBox("The whole video")
        self.whole_video.setToolTip("Measure from the start of the test to the end of the video")
        grid.addWidget(self.whole_video, 1, 2)
        grid.addWidget(label("from the start of the test, which you confirm in the Review step", "muted"), 1, 3)
        grid.addWidget(QLabel("Entry depth"), 2, 0)
        self.depth = QDoubleSpinBox()
        self.depth.setRange(0.0, 20.0)
        self.depth.setSingleStep(0.5)
        self.depth.setDecimals(1)
        self.depth.setSuffix(" cm")
        self.depth.setValue(2.0)
        grid.addWidget(self.depth, 2, 1)
        depth_words = label(DEPTH_WORDS, "muted")
        grid.addWidget(depth_words, 2, 2, 1, 2)
        grid.addWidget(QLabel("Notes"), 3, 0)
        self.notes = QLineEdit()
        self.notes.setPlaceholderText("Optional: anything to keep with the test, e.g. object sizes or the protocol")
        grid.addWidget(self.notes, 3, 1, 1, 3)
        grid.setColumnStretch(3, 1)
        tl.addLayout(grid)
        bl.addWidget(top)

        row = QHBoxLayout()
        row.setSpacing(12)
        # ---------------------------------------------------------------- zones
        zc, zl = card(margins=14)
        zl.addWidget(label("Zones", "sectionTitle"))
        self.zone_list = QListWidget()
        self.zone_list.setMinimumHeight(120)
        self.zone_list.setMaximumHeight(140)
        zl.addWidget(self.zone_list)
        add_row = QHBoxLayout()
        self.zone_edit = QLineEdit()
        self.zone_edit.setPlaceholderText("e.g. novel object")
        self.add_zone_button = QPushButton("Add zone")
        add_row.addWidget(self.zone_edit, 1)
        add_row.addWidget(self.add_zone_button)
        zl.addLayout(add_row)
        zb = QHBoxLayout()
        self.rename_zone_button = QPushButton("Rename…")
        self.remove_zone_button = QPushButton("Remove")
        zb.addWidget(self.rename_zone_button)
        zb.addWidget(self.remove_zone_button)
        zb.addStretch(1)
        zl.addLayout(zb)
        self.zone_note = label("", "muted")
        zl.addWidget(self.zone_note)
        zl.addWidget(label(ZONE_NAME_WORDS, "muted"))
        zl.addStretch(1)
        row.addWidget(zc, 2)

        # ---------------------------------------------------------------- measures
        mc, ml = card(margins=14)
        ml.addWidget(label("Measures", "sectionTitle"))
        ml.addWidget(label("In the order they will appear in the results. The name in formulas is how a formula "
                           "refers to a measure.", "muted"))
        self.measure_tree = QTreeWidget()
        self.measure_tree.setColumnCount(4)
        self.measure_tree.setHeaderLabels(["Measure", "Where / how", "Unit", "Name in formulas"])
        self.measure_tree.setRootIsDecorated(False)
        self.measure_tree.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.measure_tree.setMinimumHeight(150)
        header = self.measure_tree.header()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        ml.addWidget(self.measure_tree)
        mb = QHBoxLayout()
        self.up_button = QPushButton("Move up")
        self.down_button = QPushButton("Move down")
        self.remove_measure_button = QPushButton("Remove")
        for b in (self.up_button, self.down_button, self.remove_measure_button):
            mb.addWidget(b)
        mb.addStretch(1)
        ml.addLayout(mb)

        ml.addSpacing(4)
        ml.addWidget(label("Add a measure", "sectionTitle"))
        kr = QHBoxLayout()
        self.kind_combo = QComboBox()
        for kind, choice in CHOICES.items():
            self.kind_combo.addItem(choice.words, kind)
        kr.addWidget(self.kind_combo, 1)
        self.measure_name = QLineEdit()
        self.measure_name.setPlaceholderText("Name (optional), e.g. Time near the novel object")
        kr.addWidget(self.measure_name, 1)
        ml.addLayout(kr)
        self.kind_hint = label("", "muted")
        ml.addWidget(self.kind_hint)
        self.ticks_box = QWidget()
        self.ticks_layout = QGridLayout(self.ticks_box)
        self.ticks_layout.setContentsMargins(0, 0, 0, 0)
        self.ticks_layout.setHorizontalSpacing(14)
        self.ticks: dict[str, QCheckBox] = {}
        ml.addWidget(self.ticks_box)
        cr = QHBoxLayout()
        self.capped = QCheckBox("Count a mouse that never entered as the full window")
        self.capped.setToolTip("Otherwise its latency is left empty")
        cr.addWidget(self.capped)
        cr.addStretch(1)
        self.add_measure_button = QPushButton("Add measure")
        cr.addWidget(self.add_measure_button)
        ml.addLayout(cr)
        self.measure_note = label("", "error")
        self.measure_note.setVisible(False)
        ml.addWidget(self.measure_note)

        ml.addSpacing(4)
        ml.addWidget(label("Add a formula", "sectionTitle"))
        fr = QGridLayout()
        fr.setHorizontalSpacing(8)
        self.formula_name = QLineEdit()
        self.formula_name.setPlaceholderText("Name, e.g. Discrimination index")
        self.formula_expr = QLineEdit()
        self.formula_expr.setPlaceholderText(f"e.g. {FORMULA_EXAMPLE}")
        self.formula_unit = QLineEdit()
        self.formula_unit.setPlaceholderText("Unit (optional)")
        self.formula_unit.setMaximumWidth(130)
        self.add_formula_button = QPushButton("Add formula")
        fr.addWidget(self.formula_name, 0, 0)
        fr.addWidget(self.formula_unit, 0, 1)
        fr.addWidget(self.formula_expr, 1, 0)
        fr.addWidget(self.add_formula_button, 1, 1)
        fr.setColumnStretch(0, 1)
        ml.addLayout(fr)
        self.formula_hint = label("", "muted")
        ml.addWidget(self.formula_hint)
        self.formula_note = label("", "error")
        self.formula_note.setVisible(False)
        ml.addWidget(self.formula_note)
        row.addWidget(mc, 5)
        bl.addLayout(row)

        # ---------------------------------------------------------------- bottom bar
        bar = QWidget()
        bar.setObjectName("pageBody")
        bb = QHBoxLayout(bar)
        bb.setContentsMargins(20, 10, 20, 14)
        bb.setSpacing(10)
        self.open_button = QPushButton("Open a test file…")
        self.save_button = QPushButton("Save to a file…")
        bb.addWidget(self.open_button)
        bb.addWidget(self.save_button)
        self.status = label("", "muted")
        bb.addWidget(self.status, 1)
        self.cancel_button = QPushButton("Cancel")
        self.ok_button = QPushButton("Use this test")
        self.ok_button.setObjectName("primary")
        self.ok_button.setDefault(True)
        bb.addWidget(self.cancel_button)
        bb.addWidget(self.ok_button)
        outer.addWidget(bar)

        # ---------------------------------------------------------------- signals
        self.name_edit.textChanged.connect(lambda _: self._validate())
        self.notes.textChanged.connect(lambda _: self._validate())
        self.length.valueChanged.connect(lambda _: self._validate())
        self.depth.valueChanged.connect(lambda _: self._validate())
        self.whole_video.toggled.connect(self._whole_video_toggled)
        self.add_zone_button.clicked.connect(lambda: self._add_zone_clicked())
        self.zone_edit.returnPressed.connect(lambda: self._add_zone_clicked())
        self.rename_zone_button.clicked.connect(self._rename_clicked)
        self.remove_zone_button.clicked.connect(self._remove_zone_clicked)
        self.zone_list.currentRowChanged.connect(lambda _: self._buttons())
        self.measure_tree.currentItemChanged.connect(lambda *_: self._buttons())
        self.kind_combo.currentIndexChanged.connect(lambda _: self._kind_changed())
        self.add_measure_button.clicked.connect(self._add_measure_clicked)
        self.add_formula_button.clicked.connect(self._add_formula_clicked)
        self.formula_expr.returnPressed.connect(self._add_formula_clicked)
        self.up_button.clicked.connect(lambda: self._move_clicked(-1))
        self.down_button.clicked.connect(lambda: self._move_clicked(1))
        self.remove_measure_button.clicked.connect(self._remove_measure_clicked)
        self.open_button.clicked.connect(self.open_file_dialog)
        self.save_button.clicked.connect(self.save_file_dialog)
        self.cancel_button.clicked.connect(self.reject)
        self.ok_button.clicked.connect(self._accept_clicked)

        self.set_test(test)

    # ------------------------------------------------------------------ the test as a whole
    def set_test(self, test: BuiltTest | None) -> None:
        """Show ``test`` in the dialog (``None``: an empty test)."""
        test = test or BuiltTest(name="", zones=[], measures=[])
        for w in (self.name_edit, self.notes, self.length, self.depth, self.whole_video):
            w.blockSignals(True)
        self.name_edit.setText(test.name)
        self.notes.setText(test.notes)
        self.whole_video.setChecked(test.duration_s is None)
        self.length.setEnabled(test.duration_s is not None)
        if test.duration_s is not None:
            self.length.setValue(test.duration_s / 60.0)
        self.depth.setValue(float(test.entry_depth_cm))
        self._entry_share = test.entry_share  # the share-of-body rule, chosen on the Assay step: kept as it is
        for w in (self.name_edit, self.notes, self.length, self.depth, self.whole_video):
            w.blockSignals(False)
        self.zones = list(test.zones)
        self.measures = [(k, dict(a)) for k, a in test.measures]
        self.zone_note.setText("")
        self._zones_changed()

    def result_test(self) -> BuiltTest:
        """The test as the dialog holds it now (it may not be valid: see :meth:`error`)."""
        return BuiltTest(name=self.name_edit.text().strip(), zones=list(self.zones),
                         measures=[(k, dict(a)) for k, a in self.measures],
                         duration_s=None if self.whole_video.isChecked() else round(self.length.value() * 60.0, 3),
                         entry_depth_cm=float(self.depth.value()), notes=self.notes.text().strip(),
                         entry_share=getattr(self, "_entry_share", None))

    def error(self) -> str | None:
        """Why the test cannot be used yet, in words, or ``None`` if it can."""
        try:
            self.result_test().definition()
        except BuilderError as e:
            return str(e)
        return None

    def default_file_name(self) -> str:
        try:
            stem = slug(self.name_edit.text())
        except BuilderError:
            stem = "my_test"
        return f"{stem}.vole-assay.json"

    # ------------------------------------------------------------------ files
    def open_file(self, path: str | Path) -> bool:
        """Show the test saved in ``path``; False (and the reason on the status line) if it cannot be read."""
        try:
            test = load_test(path)
        except BuilderError as e:
            self._show_status(f"Not opened: {e}", error=True)
            return False
        self.set_test(test)
        self._show_status(f"Opened {Path(path).name}. " + self._ready_words(), error=False)
        return True

    def save_file(self, path: str | Path) -> Path | None:
        """Save the test to ``path``; None (and the reason on the status line) if it cannot be."""
        try:
            out = save_test(path, self.result_test())
        except (BuilderError, OSError) as e:
            self._show_status(f"Not saved: {e}", error=True)
            return None
        self._show_status(f"Saved to {out.name}. " + self._ready_words(), error=False)
        return out

    def open_file_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open a test", "", "Vole test (*.vole-assay.json *.json)")
        if path:
            self.open_file(path)

    def save_file_dialog(self) -> None:
        if self.error() is not None:
            self._validate()
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save the test", self.default_file_name(),
                                              "Vole test (*.vole-assay.json)")
        if path:
            self.save_file(path)

    def _accept_clicked(self) -> None:
        if self.error() is None:
            self.accept()

    # ------------------------------------------------------------------ zones
    def add_zone(self, text: str) -> str | None:
        """Add a zone named in words; returns its name (lower_case_with_underscores) or None, with
        the reason under the list."""
        try:
            name = slug(text)
        except BuilderError:
            self.zone_note.setText("Type a name with at least one letter or digit.")
            return None
        if name == FLOOR_ZONE:
            self.zone_note.setText("“elsewhere” is the rest of the floor, there already: choose another name.")
            return None
        if name in self.zones:
            self.zone_note.setText(f"There is already a zone called {name}.")
            return None
        self.zones.append(name)
        self.zone_note.setText(f"Added as {name}." if name != text.strip() else "")
        self._zones_changed()
        self.zone_list.setCurrentRow(len(self.zones) - 1)
        return name

    def rename_zone(self, old: str, text: str) -> str | None:
        """Rename a zone, in every measure that uses it and in formulas that use measures named after it."""
        if old not in self.zones:
            return None
        try:
            new = slug(text)
        except BuilderError:
            self.zone_note.setText("Type a name with at least one letter or digit.")
            return None
        if new == old:
            return old
        if new == FLOOR_ZONE or new in self.zones:
            self.zone_note.setText(f"There is already a zone called {new}." if new != FLOOR_ZONE else
                                   "“elsewhere” is the rest of the floor, there already: choose another name.")
            return None
        before = [self.measure_id(i) for i in range(len(self.measures))]
        self.zones[self.zones.index(old)] = new
        for _kind, args in self.measures:
            if "zones" in args:
                args["zones"] = tuple(new if z == old else z for z in args["zones"])
        after = [self.measure_id(i) for i in range(len(self.measures))]
        self._rewrite_formulas({a: b for a, b in zip(before, after, strict=True) if a and b and a != b})
        self.zone_note.setText(f"Renamed {old} to {new}.")
        self._zones_changed()
        return new

    def remove_zone(self, name: str) -> None:
        """Remove a zone; measures about that zone alone go with it."""
        if name not in self.zones:
            return
        self.zones.remove(name)
        kept, gone = [], []
        for kind, args in self.measures:
            if "zones" in args and name in args["zones"]:
                zones = tuple(z for z in args["zones"] if z != name)
                if not zones:
                    gone.append(self._label_of(kind, args))
                    continue
                args = {**args, "zones": zones}
            kept.append((kind, args))
        self.measures = kept
        self.zone_note.setText(f"Removed {name}" + (f", and the measures only about it: {', '.join(gone)}." if gone
                                                     else "."))
        self._zones_changed()

    def _add_zone_clicked(self) -> None:
        if self.add_zone(self.zone_edit.text()) is not None:
            self.zone_edit.clear()

    def _selected_zone(self) -> str | None:
        row = self.zone_list.currentRow()
        return self.zones[row] if 0 <= row < len(self.zones) else None

    def _rename_clicked(self) -> None:
        old = self._selected_zone()
        if old is None:
            return
        text, ok = QInputDialog.getText(self, "Rename a zone", f"New name for {old}:", text=zone_words(old))
        if ok:
            self.rename_zone(old, text)

    def _remove_zone_clicked(self) -> None:
        name = self._selected_zone()
        if name is not None:
            self.remove_zone(name)

    def _zones_changed(self) -> None:
        row = self.zone_list.currentRow()
        self.zone_list.clear()
        for z in self.zones:
            self.zone_list.addItem(z)
        if self.zones:
            self.zone_list.setCurrentRow(min(max(row, 0), len(self.zones) - 1))
        ticked = {z for z, box in self.ticks.items() if box.isChecked()}
        while self.ticks_layout.count():
            w = self.ticks_layout.takeAt(0).widget()
            if w is not None:
                w.deleteLater()
        self.ticks = {}
        for i, z in enumerate([*self.zones, FLOOR_ZONE]):
            box = QCheckBox(zone_words(z))
            box.setChecked(z in ticked)
            self.ticks[z] = box
            self.ticks_layout.addWidget(box, i // 3, i % 3)
        self._kind_changed()
        self._measures_changed()

    # ------------------------------------------------------------------ measures
    @staticmethod
    def _spec(kind: str, args: dict):  # noqa: ANN205 - a MeasureSpec, or None if it cannot be made
        try:
            if kind == "formula":
                return make_formula(args.get("label", ""), args.get("expression", ""), args.get("unit", ""),
                                    args.get("id", ""))
            return make_measure(kind, tuple(args.get("zones", ())), args.get("label", ""), args.get("id", ""),
                                bool(args.get("capped", False)))
        except BuilderError:
            return None

    def _label_of(self, kind: str, args: dict) -> str:
        spec = self._spec(kind, args)
        if spec is None:
            return args.get("label") or (CHOICES[kind].words if kind in CHOICES else "Formula")
        return spec.label

    def measure_id(self, i: int) -> str:
        """The name a formula uses for measure ``i`` ("" if the measure cannot be worked out)."""
        spec = self._spec(*self.measures[i])
        return spec.id if spec is not None else ""

    def add_measure(self, kind: str, zones: tuple[str, ...] | list[str] = (), name: str = "",
                    capped: bool = False) -> bool:
        """Add a measure from the list; False (and the reason under it) if it cannot be made."""
        zones = tuple(zones)
        args: dict = {"zones": zones} if zones else {}
        if name.strip():
            args["label"] = name.strip()
        if kind == "latency" and capped:
            args["capped"] = True
        try:
            spec = make_measure(kind, zones, args.get("label", ""), "", bool(args.get("capped", False)))
        except BuilderError as e:
            self._note(self.measure_note, str(e))
            return False
        ids = [self.measure_id(i) for i in range(len(self.measures))]
        if spec.id in ids:
            self._note(self.measure_note, f"There is already a measure called {spec.id}: give this one another name.")
            return False
        self.measures.append((kind, args))
        self._note(self.measure_note, "")
        self._measures_changed()
        self.measure_tree.setCurrentItem(self.measure_tree.topLevelItem(len(self.measures) - 1))
        return True

    def add_formula(self, name: str, expression: str, unit: str = "") -> bool:
        """Add a formula over the measures already in the list; False (and the reason) if it cannot be."""
        try:
            spec = make_formula(name, expression, unit.strip())
        except BuilderError as e:
            self._note(self.formula_note, str(e))
            return False
        ids = [self.measure_id(i) for i in range(len(self.measures))]
        if spec.id in ids:
            self._note(self.formula_note, f"There is already a measure called {spec.id}: give this one another name.")
            return False
        args = {"label": name.strip(), "expression": expression.strip(), "unit": unit.strip()}
        self.measures.append(("formula", args))
        self._note(self.formula_note, "")
        self._measures_changed()
        self.measure_tree.setCurrentItem(self.measure_tree.topLevelItem(len(self.measures) - 1))
        return True

    def remove_measure(self, i: int) -> None:
        if 0 <= i < len(self.measures):
            del self.measures[i]
            self._measures_changed()

    def move_measure(self, i: int, step: int) -> None:
        j = i + step
        if 0 <= i < len(self.measures) and 0 <= j < len(self.measures):
            self.measures[i], self.measures[j] = self.measures[j], self.measures[i]
            self._measures_changed()
            self.measure_tree.setCurrentItem(self.measure_tree.topLevelItem(j))

    def _rewrite_formulas(self, renamed: dict[str, str]) -> None:
        if not renamed:
            return
        pattern = re.compile(r"\b(" + "|".join(re.escape(a) for a in renamed) + r")\b")
        for kind, args in self.measures:
            if kind == "formula":
                args["expression"] = pattern.sub(lambda m: renamed[m.group(1)], args.get("expression", ""))

    def _kind_changed(self) -> None:
        kind = self.kind_combo.currentData()
        choice = CHOICES[kind]
        self.ticks_box.setVisible(choice.zones != "none")
        self.kind_hint.setText(ZONES_NEEDED[choice.zones])
        self.capped.setVisible(kind == "latency")

    def _add_measure_clicked(self) -> None:
        kind = self.kind_combo.currentData()
        zones = [z for z in [*self.zones, FLOOR_ZONE] if self.ticks[z].isChecked()] \
            if CHOICES[kind].zones != "none" else []
        if self.add_measure(kind, zones, self.measure_name.text(), self.capped.isChecked()):
            self.measure_name.clear()

    def _add_formula_clicked(self) -> None:
        if self.add_formula(self.formula_name.text(), self.formula_expr.text(), self.formula_unit.text()):
            for w in (self.formula_name, self.formula_expr, self.formula_unit):
                w.clear()

    def _selected_measure(self) -> int:
        item = self.measure_tree.currentItem()
        return self.measure_tree.indexOfTopLevelItem(item) if item is not None else -1

    def _move_clicked(self, step: int) -> None:
        self.move_measure(self._selected_measure(), step)

    def _remove_measure_clicked(self) -> None:
        self.remove_measure(self._selected_measure())

    def _measures_changed(self) -> None:
        row = self._selected_measure()
        self.measure_tree.clear()
        for i, (kind, args) in enumerate(self.measures):
            mid = self.measure_id(i)
            if kind == "formula":
                where, unit = "= " + args.get("expression", ""), args.get("unit", "")
            else:
                choice = CHOICES.get(kind)
                zones = args.get("zones", ())
                where = (choice.words if choice else kind) + (": " + ", ".join(zone_words(z) for z in zones)
                                                              if zones else "")
                if args.get("capped"):
                    where += " (never entered: full window)"
                unit = choice.unit if choice else ""
            item = QTreeWidgetItem([self._label_of(kind, args), where, unit, mid or "—"])
            item.setToolTip(1, where)
            self.measure_tree.addTopLevelItem(item)
        if self.measures and row >= 0:
            self.measure_tree.setCurrentItem(self.measure_tree.topLevelItem(min(row, len(self.measures) - 1)))
        ids = [m for m in (self.measure_id(i) for i in range(len(self.measures))) if m]
        names = ", ".join(ids) if ids else "none yet: add measures first"
        self.formula_hint.setText(f"A formula uses + - * / and brackets over the names in formulas of the measures "
                                  f"above it ({names}) and window_duration, the length of the window in seconds. "
                                  f"Example: {FORMULA_EXAMPLE}. Dividing by zero gives an empty result.")
        self._buttons()
        self._validate()

    def _buttons(self) -> None:
        zone = self._selected_zone() is not None
        self.rename_zone_button.setEnabled(zone)
        self.remove_zone_button.setEnabled(zone)
        i = self._selected_measure()
        self.remove_measure_button.setEnabled(i >= 0)
        self.up_button.setEnabled(i > 0)
        self.down_button.setEnabled(0 <= i < len(self.measures) - 1)

    # ------------------------------------------------------------------ status
    def _whole_video_toggled(self, on: bool) -> None:
        self.length.setEnabled(not on)
        self._validate()

    def _note(self, widget: QLabel, text: str) -> None:
        widget.setText(text)
        widget.setVisible(bool(text))

    def _ready_words(self) -> str:
        n = len(self.measures)
        return f"Ready: {len(self.zones)} zone{'s' * (len(self.zones) != 1)}, {n} measure{'s' * (n != 1)}."

    def _show_status(self, text: str, error: bool) -> None:
        self.status.setText(text)
        _restyle(self.status, "error" if error else "muted")
        self.ok_button.setEnabled(self.error() is None)
        self.save_button.setEnabled(self.error() is None)

    def _validate(self) -> None:
        problem = self.error()
        if problem is None:
            self._show_status(self._ready_words(), error=False)
        else:
            self._show_status(f"Not ready yet: {problem}", error=True)


__all__ = ["TestBuilderDialog"]
