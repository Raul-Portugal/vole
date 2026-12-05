"""Step 2: the test, its settings, and what it will measure."""

from __future__ import annotations

from dataclasses import replace
from html import escape
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QButtonGroup,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from vole.measures.immobility import signal_words

from .assays import ASSAYS, SOCIAL_CHECKED, SOCIAL_NAMES_HINT, Y_CONVENTIONS
from .session import ENTRY_DEPTH, ENTRY_SHARE, Session
from .widgets import Page, card, label

UNIT_WORDS = {"s": "seconds", "count": "count", "%": "percent", "cm": "centimetres", "cm/s": "cm per second", "": "letters"}

WHY_ENTRY_RULE = (
    "Why this matters: an animal often sits with its body across the edge of a zone. "
    "If an entry counted as soon as the body centre crossed the line, every small movement there "
    "would be an entry; on our plus-maze test videos that gave about four times as many entries. Both "
    "choices here approximate the usual rule of all four paws in the zone. The Results step shows "
    "your numbers under each rule. The same rule decides when the animal has left an arm for the centre, "
    "so an animal half back on the centre still counts in the arm; where a test has a centre, the time with "
    "the body centre on it, counted without the rule, is reported beside it."
)

# the tests grouped by what they measure, as most labs think of them; a test missing here goes under "Other"
CATALOGUE = (
    ("Anxiety-like behaviour", ("elevated_plus_maze", "open_field", "zero_maze", "light_dark_box")),
    ("Memory and learning", ("y_maze_alternation", "t_maze_alternation", "novel_object", "object_location",
                             "water_maze", "barnes_maze")),
    ("Despair-like behaviour", ("tail_suspension", "forced_swim")),
    ("Fear", ("freezing",)),
    ("Social behaviour", ("three_chamber_sociability", "three_chamber_novelty", "social_interaction")),
    ("Reward", ("place_preference",)),
    ("Exploration", ("hole_board",)),
    ("Your own", ("custom",)),
)

IMMOBILITY_WORDS = {
    "threshold": "A mouse counts as still when it moves less than this per second (for the outline: 1 is as much "
                 "as its whole body; for tail suspension: body sizes, apart from swinging as a whole). Higher values "
                 "count more of the time as still.",
    "smooth": "The movement is averaged over this many seconds, so that a single jerk or a blurred "
              "frame does not break up a stretch of stillness.",
    "bout": "Stretches of stillness shorter than this are counted as movement.",
}


class AssayPage(Page):
    def __init__(self, session: Session) -> None:
        super().__init__("Assay", "Choose the test and how it is scored. The defaults follow the published "
                                  "protocols cited below.")
        self.session = session

        top = QHBoxLayout()
        top.setSpacing(14)
        test, tl = card()
        tl.addWidget(label("Test", "sectionTitle"))
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search the tests (for example: maze, swim, object)")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._filter)
        tl.addWidget(self.search)
        self.assay_group = QButtonGroup(self)
        self.assay_buttons: dict[str, QRadioButton] = {}
        self.category_titles: list[tuple[QLabel, list[str]]] = []
        listed = [a for _, ids in CATALOGUE for a in ids]
        groups = [(title, [a for a in ids if a in ASSAYS]) for title, ids in CATALOGUE]
        others = [a for a in ASSAYS if a not in listed]
        if others:
            groups.insert(-1, ("Other", others))
        for title, ids in groups:
            if not ids:
                continue
            head = label(title.upper(), "muted", wrap=False)
            head.setStyleSheet("font-size: 8pt; font-weight: 600; letter-spacing: 1px; padding-top: 6px;")
            tl.addWidget(head)
            self.category_titles.append((head, ids))
            for assay_id in ids:
                b = QRadioButton(ASSAYS[assay_id].title)
                b.setToolTip(ASSAYS[assay_id].summary)
                self.assay_group.addButton(b)
                self.assay_buttons[assay_id] = b
                tl.addWidget(b)
        self.assay_buttons[session.assay_id].setChecked(True)
        self.no_match = label("No test matches. Your own test can be built from zones you draw.", "muted")
        self.no_match.setVisible(False)
        tl.addWidget(self.no_match)
        tl.addStretch(1)
        top.addWidget(test, 2)

        right = QVBoxLayout()
        right.setSpacing(14)
        # the chosen test: what it is, in a few lines
        about, al = card()
        self.about_title = label("", "sectionTitle")
        al.addWidget(self.about_title)
        self.about_words = label("", "")
        al.addWidget(self.about_words)
        self.conventions = label(Y_CONVENTIONS, "warning")
        al.addWidget(self.conventions)
        right.addWidget(about)
        # a test built in the test builder: what it is, and the buttons to build, change or open one
        self.custom_card, ccl = card()
        ccl.addWidget(label("Your test", "sectionTitle"))
        self.custom_summary = label("", "")
        self.custom_summary.setTextFormat(Qt.TextFormat.RichText)
        ccl.addWidget(self.custom_summary)
        self.custom_error = label("", "error")
        self.custom_error.setVisible(False)
        ccl.addWidget(self.custom_error)
        cbr = QHBoxLayout()
        self.build_button = QPushButton("Build a test…")
        self.build_button.setObjectName("primary")
        self.open_test_button = QPushButton("Open a test file…")
        cbr.addWidget(self.build_button)
        cbr.addWidget(self.open_test_button)
        cbr.addStretch(1)
        ccl.addLayout(cbr)
        ccl.addWidget(label("A test file holds the zones' names and the measures. The zones themselves are drawn "
                            "on your video in the Arena step.", "muted"))
        self.build_button.clicked.connect(self.build_test)
        self.open_test_button.clicked.connect(self.open_test_file)
        right.addWidget(self.custom_card)

        settings, sl = card()
        sl.addWidget(label("Settings", "sectionTitle"))
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(8)
        grid.addWidget(QLabel("Length of the test"), 0, 0)
        self.duration = QDoubleSpinBox()
        self.duration.setRange(0.0, 120.0)
        self.duration.setSpecialValueText("the whole video")  # 0: no window, the whole video is measured
        self.duration.setSingleStep(0.5)
        self.duration.setDecimals(1)
        self.duration.setSuffix(" min")
        self.duration.setValue(session.duration_min)
        self.duration.setToolTip("Measured from the moment the test starts, which the software finds "
                                 "and you confirm in the Review step.")
        grid.addWidget(self.duration, 0, 1)
        self.duration_words = label("from the start of the test", "muted", wrap=False)
        grid.addWidget(self.duration_words, 0, 2)
        grid.setColumnStretch(3, 1)
        sl.addLayout(grid)
        self.rule_box = QWidget()
        rbl = QVBoxLayout(self.rule_box)
        rbl.setContentsMargins(0, 0, 0, 0)
        rbl.setSpacing(8)
        self.rule_title = label("An arm entry counts when:", "")
        rbl.addWidget(self.rule_title)
        self.rule_group = QButtonGroup(self)
        depth_row = QHBoxLayout()
        self.rule_depth = QRadioButton("the body centre is at least")
        self.depth = QDoubleSpinBox()
        self.depth.setRange(0.0, 10.0)
        self.depth.setSingleStep(0.5)
        self.depth.setDecimals(1)
        self.depth.setSuffix(" cm")
        self.depth.setValue(session.entry_depth_cm)
        depth_row.addWidget(self.rule_depth)
        depth_row.addWidget(self.depth)
        self.depth_words = QLabel("into the arm (recommended)")
        depth_row.addWidget(self.depth_words)
        depth_row.addStretch(1)
        rbl.addLayout(depth_row)
        self.rule_share = QRadioButton("")
        rbl.addWidget(self.rule_share)
        self.rule_group.addButton(self.rule_depth)
        self.rule_group.addButton(self.rule_share)
        (self.rule_share if session.entry_rule == ENTRY_SHARE else self.rule_depth).setChecked(True)
        self.why_toggle = QToolButton()
        self.why_toggle.setText("Why this matters")
        self.why_toggle.setCheckable(True)
        self.why_toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.why_toggle.setArrowType(Qt.ArrowType.RightArrow)
        self.why_toggle.setStyleSheet("QToolButton { border: none; padding: 2px 0; }")
        rbl.addWidget(self.why_toggle)
        self.why_words = label(WHY_ENTRY_RULE.replace("Why this matters: ", ""), "muted")
        self.why_words.setVisible(False)
        rbl.addWidget(self.why_words)
        self.why_toggle.toggled.connect(lambda on: (self.why_words.setVisible(on), self.why_toggle.setArrowType(
            Qt.ArrowType.DownArrow if on else Qt.ArrowType.RightArrow)))
        sl.addWidget(self.rule_box)

        # tail suspension: when a mouse counts as immobile
        self.immo_box = QWidget()
        ibl = QVBoxLayout(self.immo_box)
        ibl.setContentsMargins(0, 0, 0, 0)
        ibl.setSpacing(6)
        self.immo_title = label("A mouse counts as immobile when:", "")
        ibl.addWidget(self.immo_title)
        self.threshold = QDoubleSpinBox()
        self.threshold.setRange(0.5, 10.0)
        self.threshold.setSingleStep(0.25)
        self.threshold.setDecimals(2)  # forced swim's default is 1.75
        self.threshold.setSuffix(" body areas per second")
        self.smooth = QDoubleSpinBox()
        self.smooth.setRange(0.1, 5.0)
        self.smooth.setSingleStep(0.1)
        self.smooth.setDecimals(1)
        self.smooth.setSuffix(" s")
        self.min_bout = QDoubleSpinBox()
        self.min_bout.setRange(0.0, 10.0)
        self.min_bout.setSingleStep(0.5)
        self.min_bout.setDecimals(1)
        self.min_bout.setSuffix(" s")
        for title, spin, key in (("Movement below", self.threshold, "threshold"),
                                 ("Averaged over", self.smooth, "smooth"),
                                 ("Shortest still stretch", self.min_bout, "bout")):
            ibl.addSpacing(4)
            ibl.addWidget(label(title, "sectionTitle", wrap=False))
            row = QHBoxLayout()
            row.addWidget(spin)
            row.addStretch(1)
            ibl.addLayout(row)
            ibl.addWidget(label(IMMOBILITY_WORDS[key], "muted"))
        ibl.addSpacing(4)
        self.defaults_words = label("", "muted")
        ibl.addWidget(self.defaults_words)
        sl.addWidget(self.immo_box)

        # the social test: how many animals share the arena, and how to name them
        self.social_box = QWidget()
        sbl = QVBoxLayout(self.social_box)
        sbl.setContentsMargins(0, 0, 0, 0)
        sbl.setSpacing(6)
        srow = QHBoxLayout()
        srow.addWidget(QLabel("Animals in the arena"))
        self.shared_animals = QSpinBox()
        self.shared_animals.setRange(2, 4)
        self.shared_animals.setValue(2)
        self.shared_animals.setToolTip("How many animals share the arena in every video (2 to 4)")
        srow.addWidget(self.shared_animals)
        srow.addStretch(1)
        sbl.addLayout(srow)
        sbl.addWidget(label(SOCIAL_NAMES_HINT, "muted"))
        sbl.addSpacing(4)
        self.social_checked = label(SOCIAL_CHECKED, "warning")
        sbl.addWidget(self.social_checked)
        sl.addWidget(self.social_box)
        sl.addStretch(1)
        right.addWidget(settings, 1)
        top.addLayout(right, 3)
        self.body_layout.addLayout(top)

        measures, ml = card()
        ml.addWidget(label("What will be measured", "sectionTitle"))
        self.measures_short = label("", "")
        ml.addWidget(self.measures_short)
        self.measures_toggle = QToolButton()
        self.measures_toggle.setText("Show each measure's definition and source")
        self.measures_toggle.setCheckable(True)
        self.measures_toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.measures_toggle.setArrowType(Qt.ArrowType.RightArrow)
        self.measures_toggle.setStyleSheet("QToolButton { border: none; padding: 2px 0; }")
        ml.addWidget(self.measures_toggle)
        self.measures_label = label("", "")
        self.measures_label.setMinimumWidth(200)
        self.measures_label.setTextFormat(Qt.TextFormat.RichText)
        self.measures_label.setVisible(False)
        ml.addWidget(self.measures_label)
        ml.addWidget(label("Every number in the results comes with these definitions, in the exported tables "
                           "too.", "muted"))
        self.measures_toggle.toggled.connect(lambda on: (self.measures_label.setVisible(on),
                                                         self.measures_toggle.setArrowType(
                                                             Qt.ArrowType.DownArrow if on else Qt.ArrowType.RightArrow)))
        self.body_layout.addWidget(measures)
        self.body_layout.addStretch(1)

        self.bar.addStretch(1)
        self.next_button = QPushButton("Continue")
        self.next_button.setObjectName("primary")
        self.bar.addWidget(self.next_button)

        for w in (self.duration, self.depth):
            w.valueChanged.connect(self._changed)
        for w in (self.threshold, self.smooth, self.min_bout):
            w.valueChanged.connect(self._immobility_changed)
        self.shared_animals.valueChanged.connect(self._shared_changed)
        self.rule_group.buttonToggled.connect(lambda *_: self._changed())
        self.assay_group.buttonToggled.connect(self._assay_toggled)
        self._show_choice()
        self._changed()

    def _assay_toggled(self, button: QRadioButton, checked: bool) -> None:
        if not checked:
            return
        assay_id = next(k for k, b in self.assay_buttons.items() if b is button)
        self.session.set_assay_choice(assay_id)
        self._show_choice()

    def _show_choice(self) -> None:
        """Bring the settings and the list of measures in line with the chosen test."""
        s = self.session
        self.assay_buttons[s.assay_id].setChecked(True)
        self.duration.blockSignals(True)
        self.duration.setValue(s.duration_min)
        self.duration.blockSignals(False)
        # the entry rule as the session has it: a test may start from its own depth (water maze: 0 cm)
        for w in (self.depth, self.rule_group):
            w.blockSignals(True)
        self.depth.setValue(s.entry_depth_cm)
        (self.rule_share if s.entry_rule == ENTRY_SHARE else self.rule_depth).setChecked(True)
        self.depth.setEnabled(s.entry_rule != ENTRY_SHARE)
        for w in (self.depth, self.rule_group):
            w.blockSignals(False)
        place = s.assay.place
        self.rule_title.setText("An arm entry counts when:" if place == "the arm" else
                                f"An entry into {place} counts when:")
        self.depth_words.setText(f"into {place} (recommended)")
        self.rule_share.setText(f"at least {100 * s.assay.share:.0f}% of the body is in {place}")
        self.conventions.setVisible(s.arena_kind == "y_maze")
        tst = s.has_compartments
        self.rule_box.setVisible(not tst and not s.is_social)  # the social test has no zone entries
        self.immo_box.setVisible(tst)
        self.social_box.setVisible(s.is_social)
        if s.is_social:
            self.shared_animals.blockSignals(True)
            self.shared_animals.setValue(s.shared_animals)
            self.shared_animals.blockSignals(False)
        self.duration_words.setText(f"from the moment each mouse is {s.assay.placed}" if tst
                                    else "from the start of the test")
        self.immo_title.setText(f"A mouse counts as {s.assay.still} when:")
        self.defaults_words.setText(s.assay.defaults_words)
        rule = s.immobility_rule
        unit, (low, high, step, decimals), _ = signal_words(rule.signal)
        self.threshold.blockSignals(True)
        self.threshold.setDecimals(decimals)
        self.threshold.setRange(low, high)
        self.threshold.setSingleStep(step)
        self.threshold.setSuffix(f" {unit}")
        self.threshold.blockSignals(False)
        for spin, value in ((self.threshold, rule.threshold), (self.smooth, rule.smooth_s),
                            (self.min_bout, rule.min_bout_s)):
            spin.blockSignals(True)
            spin.setValue(value)
            spin.blockSignals(False)
        self.about_title.setText(s.assay.title)
        self.about_words.setText(s.assay.summary)
        self._show_custom()
        self._show_measures()

    def _filter(self, text: str) -> None:
        """Show only the tests whose name or description holds every word typed."""
        words = text.lower().split()
        shown_any = False
        for head, ids in self.category_titles:
            any_here = False
            for assay_id in ids:
                hay = f"{ASSAYS[assay_id].title} {ASSAYS[assay_id].summary} {head.text()}".lower()
                show = all(w in hay for w in words)
                self.assay_buttons[assay_id].setVisible(show)
                any_here |= show
            head.setVisible(any_here)
            shown_any |= any_here
        self.no_match.setVisible(not shown_any)

    # ------------------------------------------------------------------ a test of your own
    def _show_custom(self) -> None:
        s = self.session
        custom = s.assay_id == "custom"
        self.custom_card.setVisible(custom)
        test = s.custom_test
        self.next_button.setEnabled(not custom or test is not None)
        self.next_button.setToolTip("Build a test, or open one, to continue" if custom and test is None else "")
        if not custom:
            return
        if test is None:
            self.custom_summary.setText("No test built yet. Build one here, or open a test file saved before "
                                        "(yours or another lab's).")
            self.build_button.setText("Build a test…")
            return
        self.build_button.setText("Change this test…")
        d = s.definition()
        shown = [m.label for m in d.measures if not m.id.endswith("__time") and m.id != "unknown_time"]
        self.custom_summary.setText(
            f"<b>{escape(test.name)}</b><br>"
            f"<span style='color:gray'>Zones:</span> {escape(', '.join(z.replace('_', ' ') for z in test.zones))}"
            f" (and the rest of the floor)<br>"
            f"<span style='color:gray'>Measures:</span> {escape(', '.join(shown))}")

    def _test_for_dialog(self):  # noqa: ANN202 - the built test as the session has it now
        test = self.session.custom_test
        if test is None:
            return None
        duration = self.session.duration_s
        return replace(test, duration_s=duration, entry_depth_cm=self.session.entry_depth_cm)

    def build_test(self) -> None:
        """Open the test builder on the current test (or an empty one) and use what it gives."""
        from .test_builder import TestBuilderDialog

        dialog = TestBuilderDialog(self._test_for_dialog(), self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.use_test(dialog.result_test())

    def open_test_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open a test", "", "Vole test (*.vole-assay.json *.json)")
        if path:
            self.open_test_path(Path(path))

    def open_test_path(self, path: Path) -> bool:
        """Use the test saved in ``path``; False (and why, on the card) if it cannot be read."""
        from vole.measures.builder import BuilderError, load_test

        try:
            test = load_test(path)
        except BuilderError as e:
            self.custom_error.setText(f"Not opened: {e}")
            self.custom_error.setVisible(True)
            return False
        return self.use_test(test)

    def use_test(self, test) -> bool:  # noqa: ANN001 - vole.measures.builder.BuiltTest
        """Make ``test`` the session's test; False (and why, on the card) if it cannot be used."""
        from vole.measures.builder import BuilderError

        try:
            self.session.set_custom_test(test)
        except BuilderError as e:
            self.custom_error.setText(f"This test cannot be used: {e}")
            self.custom_error.setVisible(True)
            return False
        self.custom_error.setVisible(False)
        self._show_choice()
        return True

    def _shared_changed(self, n: int) -> None:
        if self.session.is_social:
            self.session.set_shared_animals(n)

    def _immobility_changed(self) -> None:
        self.session.set_immobility(self.threshold.value(), self.smooth.value(), self.min_bout.value())

    def _changed(self) -> None:
        rule = ENTRY_SHARE if self.rule_share.isChecked() else ENTRY_DEPTH
        self.depth.setEnabled(rule == ENTRY_DEPTH)
        self.session.set_assay(self.duration.value(), rule, self.depth.value())
        self._show_custom()

    def _show_measures(self) -> None:
        if self.session.assay_id == "custom" and self.session.custom_test is None:
            self.measures_label.setText("Build a test, or open a test file, to see what it will measure.")
            self.measures_short.setText("Build a test, or open a test file, to see what it will measure.")
            return
        definition = self.session.definition()
        self.measures_short.setText(", ".join(m.label for m in definition.measures) + ".")
        parts = []
        for m in definition.measures:
            unit = UNIT_WORDS.get(m.unit, m.unit)
            cite = f"<br><span style='color:gray'>Source: {escape(m.citation)}</span>" if m.citation else ""
            parts.append(f"<p style='margin-bottom:10px'><b>{escape(m.label)}</b> "
                         f"<span style='color:gray'>({escape(unit)})</span><br>{escape(m.definition)}{cite}</p>")
        if definition.notes:
            parts.append(f"<p><i>{escape(definition.notes)}</i></p>")
        self.measures_label.setText("".join(parts))

    def refresh(self) -> None:
        self._show_choice()
