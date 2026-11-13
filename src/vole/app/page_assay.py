"""Step 2: the test, its settings, and what it will measure."""

from __future__ import annotations

from html import escape

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QButtonGroup,
    QDoubleSpinBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QRadioButton,
)

from .session import ENTRY_DEPTH, ENTRY_SHARE, Session
from .widgets import Page, card, label

UNIT_WORDS = {"s": "seconds", "count": "count", "%": "percent", "cm": "centimetres", "cm/s": "cm per second"}

WHY_ENTRY_RULE = (
    "Why this matters: an animal often sits with its body across the edge of the centre square. "
    "If an entry counted as soon as the body centre crossed the line, every small movement there "
    "would be an entry; on our test videos that gave about four times as many entries. Both "
    "choices here approximate the usual rule of all four paws in the arm. The Results step shows "
    "your numbers under each rule."
)


class AssayPage(Page):
    def __init__(self, session: Session) -> None:
        super().__init__("Assay", "Choose the test and how it is scored. The defaults follow the published "
                                  "protocols cited below.")
        self.session = session

        top = QHBoxLayout()
        top.setSpacing(14)
        test, tl = card()
        tl.addWidget(label("Test", "sectionTitle"))
        self.assay_choice = QRadioButton("Elevated plus maze")
        self.assay_choice.setChecked(True)
        tl.addWidget(self.assay_choice)
        tl.addWidget(label("Four arms raised above the floor: two open, two closed by walls, joined by "
                           "a centre square. Time and entries in the open arms are the main measures.",
                           "muted"))
        tl.addStretch(1)
        top.addWidget(test, 2)

        settings, sl = card()
        sl.addWidget(label("Settings", "sectionTitle"))
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(8)
        grid.addWidget(QLabel("Length of the test"), 0, 0)
        self.duration = QDoubleSpinBox()
        self.duration.setRange(0.5, 120.0)
        self.duration.setSingleStep(0.5)
        self.duration.setDecimals(1)
        self.duration.setSuffix(" min")
        self.duration.setValue(session.duration_min)
        self.duration.setToolTip("Measured from the moment the test starts, which the software finds "
                                 "and you confirm in the Review step.")
        grid.addWidget(self.duration, 0, 1)
        grid.addWidget(label("from the start of the test", "muted", wrap=False), 0, 2)
        grid.setColumnStretch(3, 1)
        sl.addLayout(grid)
        sl.addWidget(label("An arm entry counts when:", ""))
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
        depth_row.addWidget(QLabel("into the arm (recommended)"))
        depth_row.addStretch(1)
        sl.addLayout(depth_row)
        self.rule_share = QRadioButton("at least 80% of the body is in the arm")
        sl.addWidget(self.rule_share)
        self.rule_group.addButton(self.rule_depth)
        self.rule_group.addButton(self.rule_share)
        (self.rule_share if session.entry_rule == ENTRY_SHARE else self.rule_depth).setChecked(True)
        sl.addWidget(label(WHY_ENTRY_RULE, "muted"))
        top.addWidget(settings, 3)
        self.body_layout.addLayout(top)

        measures, ml = card()
        ml.addWidget(label("What will be measured", "sectionTitle"))
        ml.addWidget(label("Every number in the results comes with these definitions, in the exported "
                           "tables too.", "muted"))
        self.measures_label = label("", "")
        self.measures_label.setTextFormat(Qt.TextFormat.RichText)
        ml.addWidget(self.measures_label)
        self.body_layout.addWidget(measures)
        self.body_layout.addStretch(1)

        self.bar.addStretch(1)
        self.next_button = QPushButton("Continue")
        self.next_button.setObjectName("primary")
        self.bar.addWidget(self.next_button)

        for w in (self.duration, self.depth):
            w.valueChanged.connect(self._changed)
        self.rule_group.buttonToggled.connect(lambda *_: self._changed())
        self._show_measures()
        self._changed()

    def _changed(self) -> None:
        rule = ENTRY_SHARE if self.rule_share.isChecked() else ENTRY_DEPTH
        self.depth.setEnabled(rule == ENTRY_DEPTH)
        self.session.set_assay(self.duration.value(), rule, self.depth.value())

    def _show_measures(self) -> None:
        definition = self.session.definition()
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
        self.duration.setValue(self.session.duration_min)
