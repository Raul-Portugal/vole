"""The Behaviours window (milestone "Behaviour", `docs/PHENOTYPING.md` 4.7; redesigned after the second review,
`docs/REVIEW-2.md` 1.6-1.7). Three steps as tabs, so that not everything is on show at once:

1 Behaviours — which behaviours the study finds and where each comes from: adding rules, classifier files and
  behaviours to teach, scoring them by hand, training; and finding patterns without labels (exploratory).
2 Watch — the video large, with every named behaviour and the discovered patterns as lanes on one time axis
  beneath it; a list of bouts of the behaviour or pattern chosen (a pattern's from every video, the most typical
  first), each shown from two seconds before to two seconds after; verdicts by eye; the measures on this video.
3 Groups — what separates two groups: every per-animal number ranked by effect size, against what chance alone
  gives, with a dot per animal.

Opened from the Results step; it works on the session's side (`session_behaviours.py`) only.
"""

from __future__ import annotations

import math
from pathlib import Path

from PySide6.QtCore import QEvent, QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QKeySequence, QPainter, QPaintEvent, QPen, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from . import theme
from .behaviour_player import (
    PATTERNS_LANE,
    BehaviourPlayer,
    BehaviourStrips,
    OverviewClips,
    behaviour_colours,
    clock,
    clock_fine,
    number,
    pattern_colour,
)
from .score_by_hand import ScoreByHandDialog
from .session import Session
from .stretches import step as step_item
from .threads import run_in_thread
from .widgets import card, label

__all__ = ["BehaviourStrips", "BehavioursWindow", "behaviour_colours", "clock", "number"]

STANDING_COLOURS = {"agrees": "#3A9E7A", "rough": "#E2B33C", "poor": "#D55E00", "unknown": "#8A9099"}
STANDING_WORDS = {"agrees": "agrees with people", "rough": "roughly right", "poor": "not recommended",
                  "unknown": "not known on your videos"}
STANDING_LEGEND = ("The mark beside each behaviour says how well it is known to work. Green: it agreed with "
                   "people about as well as people agree with each other, where it was checked. Amber: roughly; "
                   "check its bouts. Red: poorly; not recommended. Grey: not known on videos like yours until you "
                   "score one by hand.")
INTRO = "Find behaviours on every video, watch them, and see what separates your groups."
SCORING_INTRO = ("Play the video. Press a behaviour's key when it starts and again when it stops; behaviours may "
                 "overlap. Everything you do not mark in the stretch you score counts as “not this behaviour”, so "
                 "watch for every behaviour in the list. Done keeps what is scored up to where you stopped.")
SCORING_WORDS = ("Each behaviour has a key: press it when the behaviour starts and again when it stops. In the "
                 "stretch you score, everything you do not mark counts as “not this behaviour”, so watch for all "
                 "of them at once. Scoring a video again from the start replaces its earlier scoring.")
CLASSIFIER_WORDS = ("A classifier belongs to the set-up it learned from (the apparatus, camera and light): on another "
                    "set-up, score a video by hand to see how it does there.")
DISCOVERY_MORE = ("The software splits every moment of every video into a number of recurring kinds of posture and "
                  "movement, without any scoring by a person. It is exploratory: a pattern is a number, not a named "
                  "behaviour, until you watch its bouts and give it a name. It is fitted several times from "
                  "different starts; read only the patterns that came back in most fits.")
DISCOVERY_KINDS = (("patterns", "Patterns of posture and movement"), ("syllables", "Movement syllables"),
                   ("pairs", "Motifs of the pair"))
DISCOVERY_KIND_WORDS = (
    ("pairs", "What two animals do together (distance, nose to nose, body or tail base, facing, approach, each "
              "one's speed), with the pair as one subject. On CalMS21's resident-intruder videos these motifs lined "
              "up with an expert's investigation, mount and attack three times as well as one animal's own patterns "
              "(NMI 0.30 against 0.10)."),
    ("patterns", "Windows of a few tenths of a second described by speed, turning and the body's shape; works "
                 "with any tracking."),
    ("syllables", "Sub-second movements found from the pose points, as keypoint-MoSeq finds them (its model, "
                  "rebuilt in Vole): finer than patterns, and they need pose points on every video. Measured on "
                  "public drug studies: they found the drug's effect and no effect between like animals."))
GROUPS_CAUTION = ("A difference beyond the grey band is worth following up with new animals; it is not proof. With "
                  "few animals per group and many measures, the largest difference is large by chance alone.")
GROUPS_MORE = ("Effect size (Hedges' g): how far apart the groups are, in units of the spread between animals; 0.2 is "
               "small, 0.8 large. The line through each dot is its 95% interval, from resampling the animals. The "
               "grey band is the largest difference that shuffling the animals between the groups gives among all "
               "these measures (in 95 of 100 shufflings): a row beyond it is highlighted. p: how often shuffling gave "
               "a difference this large for this measure alone. q: the same, corrected for comparing many measures "
               "at once.")
PQ_TIP = ("p: how often shuffling the animals between the two groups gave a difference at least this large for this "
          "measure. q: the same, corrected for comparing many measures at once (below 0.05 is the usual line).")
MEASURE_HEADERS = ["Behaviour", "Time\n(s)", "% of\nthe time", "Bouts", "Mean\nbout (s)", "Longest\nbout (s)",
                   "First bout\nafter (s)", "Animal\nseen"]
BOUT_HEADERS = ["Video", "Start", "End", "Length", "You"]
MAX_BOUT_ROWS = 500
INCLUDE_WORDS = (("patterns", "Patterns found without labels"), ("behaviours", "Named behaviours"),
                 ("measures", "The test's measures"), ("posture", "Posture and gait"))


def measure_row(name: str, result: dict) -> list[str]:
    """One row of the measures table for a behaviour's result on one video."""
    if "error" in result:
        return [name, "–", "–", "–", "–", "–", "–", "–"]
    m = result["measures"]
    bouts = int(m["bouts"])
    return [name, number(m["seconds"]), number(m["percent"]), str(bouts), number(m["mean_bout_s"]),
            number(m["longest_bout_s"]), number(m["latency_s"]) if bouts else "none",
            f"{100 * result.get('known_share', math.nan):.0f}%"]


def _finite(x: float | None) -> bool:
    return x is not None and isinstance(x, (int, float)) and math.isfinite(x)


class BehaviourScoringDialog(ScoreByHandDialog):
    """The scoring window for behaviours: also says which behaviours are on now."""

    def _refresh(self) -> None:
        super()._refresh()
        on = [b.words for b in self.scheme.behaviours if self.score.is_on(b.label)]
        th = theme.current()
        if on:
            self.state_label.setText("On now: " + ", ".join(on))
            self.state_label.setStyleSheet(f"color: {th.accent_text}; background: {th.accent}; border-radius: 8px;"
                                           " padding: 8px; font-size: 12pt; font-weight: 700;")
        else:
            self.state_label.setText(self.prompt)
            self.state_label.setStyleSheet(f"color: {th.muted}; background: {th.sunken}; border-radius: 8px;"
                                           " padding: 8px; font-size: 11pt;")


# ---------------------------------------------------------------------- the Groups tab's drawings
class EffectBar(QWidget):
    """One row's effect size: a dot with its 95% interval, on a shared scale, against a grey band from minus to
    plus the largest difference chance gives (the shuffled-groups line)."""

    def __init__(self, g: float, low: float, high: float, chance: float, scale: float, above: bool) -> None:
        super().__init__()
        self.g, self.low, self.high, self.chance, self.scale, self.above = g, low, high, chance, scale, above
        self.setMinimumWidth(180)
        self.setFixedHeight(26)
        tip = (f"Effect size {self.g:+.2f} (95% interval {self.low:+.2f} to {self.high:+.2f}); chance alone gives "
               f"up to ±{self.chance:.2f} among these measures." if _finite(g) and _finite(low) and _finite(high)
               else "The effect size cannot be worked out (no spread between animals).")
        self.setToolTip(tip)

    def _x(self, v: float) -> float:
        w = self.width() - 16
        return 8 + (min(max(v, -self.scale), self.scale) + self.scale) / (2 * self.scale) * w

    def paintEvent(self, event: QPaintEvent) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        th = theme.current()
        h = self.height()
        band = QColor(th.muted)
        band.setAlpha(45)
        if _finite(self.chance):
            p.fillRect(QRectF(self._x(-self.chance), 3, self._x(self.chance) - self._x(-self.chance), h - 6), band)
        p.setPen(QPen(QColor(th.muted), 1))
        p.drawLine(QPointF(self._x(0.0), 2), QPointF(self._x(0.0), h - 2))
        if not _finite(self.g):
            p.end()
            return
        colour = QColor(th.accent if self.above else th.text)
        if _finite(self.low) and _finite(self.high):
            p.setPen(QPen(colour, 2))
            p.drawLine(QPointF(self._x(self.low), h / 2), QPointF(self._x(self.high), h / 2))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(colour)
        p.drawEllipse(QPointF(self._x(self.g), h / 2), 5, 5)
        p.end()


class DotPlot(QWidget):
    """Each animal's value of one measure, a dot per animal in a column per group, with each group's mean."""

    def __init__(self) -> None:
        super().__init__()
        self.values: list[tuple[str, str, float]] = []
        self.groups: tuple[str, str] = ("", "")
        self.percent = False
        self.setMinimumHeight(220)

    def set_values(self, values: list[tuple[str, str, float]], groups: tuple[str, str], percent: bool = False) -> None:
        self.values, self.groups, self.percent = values, groups, percent
        self.setToolTip("\n".join(f"{n} ({g}): {self._fmt(v)}" for n, g, v in values))
        self.update()

    def _fmt(self, v: float) -> str:
        return f"{100 * v:.1f}%" if self.percent else f"{v:.3g}"

    def paintEvent(self, event: QPaintEvent) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        th = theme.current()
        if not self.values:
            p.setPen(QColor(th.muted))
            p.drawText(QRectF(0, 0, self.width(), self.height()), int(Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap),
                       "Choose a row to see each animal's value.")
            p.end()
            return
        vals = [v for _, _, v in self.values]
        lo, hi = min(vals), max(vals)
        pad = (hi - lo) * 0.08 or abs(hi) * 0.1 or 1.0
        lo, hi = lo - pad, hi + pad
        left, top, bottom = 64, 10, self.height() - 26
        width = self.width() - left - 10

        def y(v: float) -> float:
            return bottom - (v - lo) / (hi - lo) * (bottom - top)

        p.setPen(QColor(th.muted))
        p.drawLine(QPointF(left, top), QPointF(left, bottom))
        for v in (lo + pad, (lo + hi) / 2, hi - pad):
            p.drawText(QRectF(0, y(v) - 9, left - 6, 18), int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter),
                       self._fmt(v))
        colours = (theme.CUSTOM_PALETTE[1], theme.CUSTOM_PALETTE[0])
        for gi, g in enumerate(self.groups):
            cx = left + width * (0.28 + 0.44 * gi)
            mine = [v for _, gg, v in self.values if gg == g]
            p.setPen(QColor(th.text))
            p.drawText(QRectF(cx - 70, bottom + 4, 140, 20), int(Qt.AlignmentFlag.AlignCenter),
                       p.fontMetrics().elidedText(f"{g} ({len(mine)})", Qt.TextElideMode.ElideRight, 136))
            if not mine:
                continue
            ordered = sorted(mine)
            for k, v in enumerate(ordered):  # spread dots that sit close together sideways
                dx = ((k % 5) - 2) * 7
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(colours[gi]))
                p.drawEllipse(QPointF(cx + dx, y(v)), 4.5, 4.5)
            mean = sum(mine) / len(mine)
            p.setPen(QPen(QColor(th.text), 2))
            p.drawLine(QPointF(cx - 26, y(mean)), QPointF(cx + 26, y(mean)))
        p.end()


# ---------------------------------------------------------------------- the window
class BehavioursWindow(QWidget):
    """The study's behaviours in three steps: what is found and adding it, watching it, and what separates the
    groups."""

    def __init__(self, session: Session, parent: QWidget | None = None) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.session = session
        self.setWindowTitle("Behaviours")
        self.setObjectName("page")
        self.resize(1280, 860)
        self._theme_shown = ""
        self.busy: str = ""  # what runs in the background now ("" nothing)
        self.training: str | None = None  # the behaviour being trained
        self.trained_words: dict[str, str] = {}  # behaviour -> the words after its training here
        self.suggested: dict[str, list[tuple[str, float, float]]] = {}
        self.bout_items: list[tuple[str, float, float]] = []  # the bouts listed: subject, start, stop
        self.selected: int | None = None  # the bout chosen in the list
        self._filling = False
        self._more_buttons: list[QPushButton] = []
        self.ask = self._ask  # replaced in tests: (question) -> bool
        self.choose_open = self._choose_open  # replaced in tests: () -> path or ""
        self.choose_save = self._choose_save  # replaced in tests: (suggested name) -> path or ""

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        head = QWidget()
        head.setObjectName("pageBody")
        hl = QVBoxLayout(head)
        hl.setContentsMargins(24, 16, 24, 6)
        hl.setSpacing(6)
        top = QHBoxLayout()
        top.addWidget(label("Behaviours", "pageTitle", wrap=False))
        top.addSpacing(18)
        self.tab_buttons: list[QPushButton] = []
        for i, words in enumerate(("1  Behaviours", "2  Watch", "3  Groups")):
            if i:
                top.addWidget(label("·", "muted", wrap=False))
            b = QPushButton(words)
            b.setObjectName("stepButton")
            b.setCheckable(True)
            b.setAutoExclusive(True)
            b.clicked.connect(lambda _=False, k=i: self.show_tab(k))
            top.addWidget(b)
            self.tab_buttons.append(b)
        self.tab_buttons[0].setToolTip("Add behaviours, teach your own, score by hand, find patterns without labels")
        self.tab_buttons[1].setToolTip("Watch each behaviour and pattern on the video, bout by bout")
        self.tab_buttons[2].setToolTip("What separates two groups of animals")
        top.addStretch(1)
        self.find_button = QPushButton("Find on all videos")
        self.find_button.setObjectName("primary")
        self.find_button.setToolTip("Find every behaviour on every finished video (about a second per video)")
        self.find_button.clicked.connect(self.find_all)
        top.addWidget(self.find_button)
        self.save_button = QPushButton("Save the tables")
        self.save_button.setToolTip("Write the behaviours, patterns and group differences (group_differences.csv) as "
                                    "tables in the results folder; Export results on the Results step writes them too")
        self.save_button.clicked.connect(self.save_files)
        top.addWidget(self.save_button)
        hl.addLayout(top)
        status_row = QHBoxLayout()
        self.busy_bar = QProgressBar()
        self.busy_bar.setRange(0, 0)
        self.busy_bar.setFixedWidth(120)
        self.busy_bar.setVisible(False)
        status_row.addWidget(self.busy_bar)
        self.status = label("", "muted")
        status_row.addWidget(self.status, 1)
        self.intro = label(INTRO, "pageIntro")
        hl.addWidget(self.intro)
        hl.addLayout(status_row)
        outer.addWidget(head)

        self.stack = QStackedWidget()
        outer.addWidget(self.stack, 1)
        self.stack.addWidget(self._behaviours_tab())
        self.stack.addWidget(self._watch_tab())
        self.stack.addWidget(self._groups_tab())

        session.changed.connect(self._session_changed)
        self.show_tab(0)
        self.refresh()

    # ------------------------------------------------------------------ building
    @staticmethod
    def _scroll(widget: QWidget) -> QScrollArea:
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setFrameShape(QFrame.Shape.NoFrame)
        area.setWidget(widget)
        return area

    MORE_STYLE = "QPushButton {{ border: none; background: transparent; padding: 0; color: {}; text-align: left; }}"

    def _more(self, text: str, button_words: str = "more") -> QWidget:
        """A small "more" link that shows a longer explanation beneath it."""
        box = QWidget()
        lay = QVBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        button = QPushButton(f"{button_words} ▸")
        button.setFlat(True)
        button.setCheckable(True)
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        button.setStyleSheet(self.MORE_STYLE.format(theme.current().accent))
        self._more_buttons.append(button)
        words = label(text, "muted")
        words.setVisible(False)

        def toggled(on: bool) -> None:
            words.setVisible(on)
            button.setText(f"{'less' if on else button_words} {'▾' if on else '▸'}")

        button.toggled.connect(toggled)
        row = QHBoxLayout()
        row.addWidget(button)
        row.addStretch(1)
        lay.addLayout(row)
        lay.addWidget(words)
        return box

    def show_tab(self, i: int) -> None:
        self.stack.setCurrentIndex(i)
        for k, b in enumerate(self.tab_buttons):
            b.setChecked(k == i)
        if i != 1:
            self.player.pause()
        if i == 2:
            self._show_groups_choice()

    # ---- tab 1: behaviours
    def _behaviours_tab(self) -> QWidget:
        self.left = QWidget()  # the whole tab (its buttons are found here in the tests)
        self.left.setObjectName("pageBody")
        columns = QHBoxLayout(self.left)
        columns.setContentsMargins(24, 8, 24, 18)
        columns.setSpacing(14)
        first = QVBoxLayout()
        first.setSpacing(12)
        listed, ll = card()
        ll.addWidget(label("Behaviours in this study", "sectionTitle"))
        self.empty_words = label("None yet: add a rule or teach a behaviour.", "muted")
        ll.addWidget(self.empty_words)
        self.rows_box = QVBoxLayout()
        self.rows_box.setSpacing(10)
        ll.addLayout(self.rows_box)
        ll.addWidget(self._more(STANDING_LEGEND, "What the coloured marks mean"))
        first.addWidget(listed)
        first.addWidget(self._score_card())
        first.addStretch(1)
        second = QVBoxLayout()
        second.setSpacing(12)
        second.addWidget(self._add_card())
        second.addWidget(self._discovery_card())
        second.addStretch(1)
        columns.addLayout(first, 5)
        columns.addLayout(second, 6)
        self.behaviours_area = self._scroll(self.left)
        return self.behaviours_area

    def _score_card(self) -> QWidget:
        score, sl = card()
        sl.addWidget(label("Score behaviours by hand", "sectionTitle"))
        sl.addWidget(label("Press a behaviour's key when it starts and again when it stops.", "muted"))
        sl.addWidget(self._more(SCORING_WORDS))
        row = QHBoxLayout()
        self.score_choice = QComboBox()
        self.score_choice.setToolTip("The video to score")
        self.score_choice.currentIndexChanged.connect(self._score_choice_changed)
        row.addWidget(self.score_choice, 1)
        self.score_button = QPushButton("Score behaviours by hand…")
        self.score_button.clicked.connect(lambda: self.score_video())
        row.addWidget(self.score_button)
        sl.addLayout(row)
        self.score_words = label("", "muted")
        sl.addWidget(self.score_words)
        return score

    def _add_card(self) -> QWidget:
        box, al = card()
        al.addWidget(label("Add a behaviour", "sectionTitle"))
        self.pose_hint = label(self.session.behaviour_pose_hint(), "muted")
        self.pose_hint.setVisible(bool(self.pose_hint.text()))
        al.addWidget(self.pose_hint)
        al.addWidget(label("<b>A rule</b>, ready to use without training", ""))
        self.rules_box = QVBoxLayout()
        self.rules_box.setSpacing(10)
        al.addLayout(self.rules_box)

        al.addSpacing(6)
        row = QHBoxLayout()
        row.addWidget(label("<b>A classifier someone shared</b> (.vole-classifier.json)", ""), 1)
        self.open_button = QPushButton("Open a classifier file…")
        self.open_button.setToolTip("A behaviour taught in Vole and saved as a file. " + CLASSIFIER_WORDS)
        self.open_button.clicked.connect(self.open_classifier)
        row.addWidget(self.open_button)
        al.addLayout(row)

        al.addSpacing(6)
        al.addWidget(label("<b>Teach a new behaviour</b>: name it, score it by hand on two videos or more, then train.",
                           ""))
        row = QHBoxLayout()
        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("Name, for example sniffing")
        self.key_edit = QLineEdit()
        self.key_edit.setPlaceholderText("Key")
        self.key_edit.setToolTip("The key you press to score it: a letter or digit (one is chosen if left empty)")
        self.key_edit.setMaxLength(1)
        self.key_edit.setFixedWidth(60)
        self.teach_button = QPushButton("Add to teach")
        self.teach_button.clicked.connect(self.teach)
        self.name_edit.returnPressed.connect(self.teach)
        row.addWidget(self.name_edit, 1)
        row.addWidget(self.key_edit)
        row.addWidget(self.teach_button)
        al.addLayout(row)
        self.add_error = label("", "error")
        self.add_error.setVisible(False)
        al.addWidget(self.add_error)
        return box

    def _discovery_card(self) -> QWidget:
        box, dl = card()
        dl.addWidget(label("Find patterns without labels (exploratory)", "sectionTitle"))
        dl.addWidget(label("Recurring kinds of posture and movement, found over all videos together without any "
                           "scoring.", "muted"))
        dl.addWidget(self._more(DISCOVERY_MORE))
        kind = QHBoxLayout()
        kind.addWidget(label("Find", "", wrap=False))
        self.discover_kind = QComboBox()
        for method, words in DISCOVERY_KINDS:
            self.discover_kind.addItem(words, method)
        self.discover_kind.setToolTip("Patterns: windows of posture and movement, from any tracking. Syllables: "
                                      "sub-second movements from the pose points (keypoint-MoSeq's model)")
        self.discover_kind.currentIndexChanged.connect(lambda _i: self._show_discover_kind())
        kind.addWidget(self.discover_kind)
        kind.addStretch(1)
        dl.addLayout(kind)
        self.discover_kind_words = label("", "muted")
        dl.addWidget(self.discover_kind_words)
        row = QHBoxLayout()
        self.n_patterns_label = label("Number of patterns", "", wrap=False)
        row.addWidget(self.n_patterns_label)
        self.n_patterns = QSpinBox()
        self.n_patterns.setRange(4, 40)
        self.n_patterns.setValue(20)
        self.n_patterns.setToolTip("More patterns split movement more finely into rarer, shorter kinds")
        row.addWidget(self.n_patterns)
        self.discover_button = QPushButton("Find patterns on all videos")
        self.discover_button.clicked.connect(self.discover)
        row.addWidget(self.discover_button)
        row.addStretch(1)
        dl.addLayout(row)
        dl.addWidget(label("More patterns: finer, rarer kinds of movement; fewer: broad ones (walking, resting).",
                           "muted"))
        self.discovery_words = label("", "muted")
        self.discovery_words.setVisible(False)
        dl.addWidget(self.discovery_words)
        self.patterns_view = QTableWidget(0, 5)
        self.patterns_view.setHorizontalHeaderLabels(["Pattern", "% of\ntime", "Typical\nbout (s)", "Came\nback",
                                                      "Looks like"])
        self.patterns_view.verticalHeader().setVisible(False)
        self.patterns_view.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.patterns_view.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.patterns_view.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.patterns_view.setWordWrap(True)
        self.patterns_view.setShowGrid(False)
        hh = self.patterns_view.horizontalHeader()
        for c in range(4):
            hh.setSectionResizeMode(c, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        self.patterns_view.setMinimumHeight(300)
        hh.sectionResized.connect(lambda *_: self.patterns_view.resizeRowsToContents())
        self.patterns_view.setToolTip("Double-click a pattern to watch its bouts")
        self.patterns_view.cellDoubleClicked.connect(lambda r, _c: self._watch_pattern_row(r))
        self.patterns_view.setVisible(False)
        dl.addWidget(self.patterns_view)
        row = QHBoxLayout()
        self.watch_pattern_button = QPushButton("Watch this pattern")
        self.watch_pattern_button.setToolTip("Its bouts on every video, the most typical first")
        self.watch_pattern_button.clicked.connect(lambda: self._watch_pattern_row(self.patterns_view.currentRow()))
        self.watch_pattern_button.setVisible(False)
        row.addWidget(self.watch_pattern_button)
        row.addStretch(1)
        dl.addLayout(row)
        return box

    # ---- tab 2: watch
    def _watch_tab(self) -> QWidget:
        tab = QWidget()
        tab.setObjectName("pageBody")
        self.watch_tab = tab
        columns = QHBoxLayout(tab)
        columns.setContentsMargins(24, 8, 24, 18)
        columns.setSpacing(14)

        left = QWidget()
        left.setObjectName("pageBody")
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 6, 0)
        ll.setSpacing(8)
        self.video_title = label("", "sectionTitle")
        ll.addWidget(self.video_title)
        self.player = BehaviourPlayer(self.session)
        self.player.view.setMinimumHeight(380)
        ll.addWidget(self.player)
        self._player_key: str | None = None
        self.lanes_row = QHBoxLayout()
        self.lanes_row.addWidget(label("Lanes:", "muted", wrap=False))
        self.lane_boxes: dict[str, QCheckBox] = {}
        self.lanes_holder = QHBoxLayout()
        self.lanes_row.addLayout(self.lanes_holder)
        self.lanes_row.addStretch(1)
        ll.addLayout(self.lanes_row)
        self.strips = BehaviourStrips()
        self.strips.seek.connect(self.player.seek_time)
        self.player.moved.connect(self.strips.set_position)
        ll.addWidget(self.strips)
        self.clips_box = QCheckBox("Small clips of this pattern side by side")
        self.clips_box.setToolTip("Its most typical bouts from different videos, looping: the quickest way to judge "
                                  "whether a pattern is one thing")
        self.clips_box.toggled.connect(self._show_clips)
        ll.addWidget(self.clips_box)
        self.overview = OverviewClips(self.session)
        self.overview.watch.connect(self.watch_bout)
        self.overview.setVisible(False)
        ll.addWidget(self.overview)
        self.measures_button = QPushButton("Measures on this video ▸")
        self.measures_button.setCheckable(True)
        self.measures_button.toggled.connect(self._show_measures)
        row = QHBoxLayout()
        row.addWidget(self.measures_button)
        row.addStretch(1)
        ll.addLayout(row)
        self.measures_box = QWidget()
        ml = QVBoxLayout(self.measures_box)
        ml.setContentsMargins(0, 0, 0, 0)
        ml.setSpacing(6)
        self.table = QTableWidget(0, len(MEASURE_HEADERS))
        self.table.setHorizontalHeaderLabels(MEASURE_HEADERS)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.table.setShowGrid(False)
        self.table.setWordWrap(True)
        self.table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for c in range(1, len(MEASURE_HEADERS)):
            hh.setSectionResizeMode(c, QHeaderView.ResizeMode.ResizeToContents)
        ml.addWidget(self.table)
        ml.addWidget(label("Over the analysis window. “Animal seen”: the share of the window in which the animal was "
                           "found; a behaviour cannot be seen while the animal is lost.", "muted"))
        self.comparison_title = label("Compared with your scoring", "sectionTitle")
        ml.addWidget(self.comparison_title)
        self.comparison = label("", "")
        self.comparison.setTextFormat(Qt.TextFormat.RichText)
        ml.addWidget(self.comparison)
        self.kappa_words = label("Kappa measures agreement moment by moment beyond what chance would give: 1 is "
                                 "perfect, 0 no better than chance; two careful people usually reach 0.6 to 0.8.",
                                 "muted")
        ml.addWidget(self.kappa_words)
        self.measures_box.setVisible(False)
        ll.addWidget(self.measures_box)
        ll.addStretch(1)
        self.watch_area = self._scroll(left)
        columns.addWidget(self.watch_area, 1)

        side = QWidget()
        side.setObjectName("pageBody")
        side.setFixedWidth(390)
        sl = QVBoxLayout(side)
        sl.setContentsMargins(0, 0, 0, 0)
        sl.setSpacing(8)
        sl.addWidget(label("Video", "sectionTitle"))
        self.video_list = QListWidget()
        self.video_list.currentRowChanged.connect(lambda _: self.show_video())
        sl.addWidget(self.video_list)
        sl.addWidget(label("Watch", "sectionTitle"))
        self.chooser = QComboBox()
        self.chooser.setToolTip("A behaviour (its bouts on this video) or a pattern (its bouts on every video, "
                                "the most typical first)")
        self.chooser.currentIndexChanged.connect(lambda _: self._chosen())
        sl.addWidget(self.chooser)
        self.pattern_box = QWidget()
        pl = QVBoxLayout(self.pattern_box)
        pl.setContentsMargins(0, 0, 0, 0)
        pl.setSpacing(4)
        self.pattern_words = label("", "")
        pl.addWidget(self.pattern_words)
        self.care_words = label("Read with care: this pattern did not come back in most fits.", "warning")
        pl.addWidget(self.care_words)
        self.pattern_name = QLineEdit()
        self.pattern_name.setPlaceholderText("Your name for it, from watching its bouts")
        self.pattern_name.editingFinished.connect(self._named)
        pl.addWidget(self.pattern_name)
        self.pattern_box.setVisible(False)
        sl.addWidget(self.pattern_box)
        self.bout_table = QTableWidget(0, len(BOUT_HEADERS))
        self.bout_table.setHorizontalHeaderLabels(BOUT_HEADERS)
        self.bout_table.verticalHeader().setVisible(False)
        self.bout_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.bout_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.bout_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.bout_table.setShowGrid(False)
        hh = self.bout_table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for c in range(1, len(BOUT_HEADERS)):
            hh.setSectionResizeMode(c, QHeaderView.ResizeMode.ResizeToContents)
        hh.setStretchLastSection(True)
        self.bout_table.itemSelectionChanged.connect(self._bout_row_chosen)
        sl.addWidget(self.bout_table, 1)
        nav = QHBoxLayout()
        self.prev_bout = QPushButton("‹ Previous")
        self.prev_bout.setToolTip("The bout before (P)")
        self.next_bout = QPushButton("Next ›")
        self.next_bout.setToolTip("The next bout (N)")
        self.prev_bout.clicked.connect(lambda: self.jump(-1))
        self.next_bout.clicked.connect(lambda: self.jump(1))
        nav.addWidget(self.prev_bout)
        nav.addWidget(self.next_bout)
        self.counter = label("", "muted", wrap=False)
        nav.addWidget(self.counter, 1)
        sl.addLayout(nav)
        verdict = QHBoxLayout()
        self.agree_button = QPushButton("Yes, it is")
        self.agree_button.setToolTip("The bout chosen is this behaviour (Y)")
        self.agree_button.clicked.connect(lambda: self.judge(True))
        self.disagree_button = QPushButton("No, it is not")
        self.disagree_button.setToolTip("The bout chosen is not this behaviour (X)")
        self.disagree_button.clicked.connect(lambda: self.judge(False))
        verdict.addWidget(self.agree_button)
        verdict.addWidget(self.disagree_button)
        verdict.addStretch(1)
        sl.addLayout(verdict)
        self.check_words = label("", "muted")
        sl.addWidget(self.check_words)
        sl.addWidget(label("Keys: N next, P previous, Y yes, X no, Space play or pause.", "muted"))
        columns.addWidget(side)

        for key, fn in (("N", lambda: self.jump(1)), ("P", lambda: self.jump(-1)), ("Y", lambda: self.judge(True)),
                        ("X", lambda: self.judge(False)), ("Space", self.player.toggle_play)):
            sc = QShortcut(QKeySequence(key), tab)
            sc.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            sc.activated.connect(fn)
        return tab

    # ---- tab 3: groups
    def _groups_tab(self) -> QWidget:
        tab = QWidget()
        tab.setObjectName("pageBody")
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(24, 8, 24, 18)
        lay.setSpacing(10)
        box, bl = card()
        bl.addWidget(label("What separates my groups", "sectionTitle"))
        row = QHBoxLayout()
        row.addWidget(label("Group A", "", wrap=False))
        self.group_a = QComboBox()
        row.addWidget(self.group_a)
        row.addSpacing(10)
        row.addWidget(label("Group B", "", wrap=False))
        self.group_b = QComboBox()
        row.addWidget(self.group_b)
        row.addSpacing(16)
        self.include_boxes: dict[str, QCheckBox] = {}
        for key, words in INCLUDE_WORDS:
            b = QCheckBox(words)
            b.setChecked(True)
            row.addWidget(b)
            self.include_boxes[key] = b
        row.addStretch(1)
        self.compare_button = QPushButton("Compare")
        self.compare_button.setObjectName("primary")
        self.compare_button.setToolTip("Rank every number by how far apart the two groups are (a few seconds)")
        self.compare_button.clicked.connect(self.compare)
        row.addWidget(self.compare_button)
        bl.addLayout(row)
        self.groups_needed = label("", "warning")
        bl.addWidget(self.groups_needed)
        bl.addWidget(label(GROUPS_CAUTION, "muted"))
        bl.addWidget(self._more(GROUPS_MORE, "How to read the table"))
        lay.addWidget(box)
        self.groups_result = label("", "")
        lay.addWidget(self.groups_result)
        self.groups_warning = label("", "warning")
        self.groups_warning.setVisible(False)
        lay.addWidget(self.groups_warning)
        body = QHBoxLayout()
        body.setSpacing(14)
        self.diff_table = QTableWidget(0, 6)
        self.diff_table.setHorizontalHeaderLabels(["Measure", "Mean\ngroup A", "Mean\ngroup B",
                                                   "Effect size\nB vs A", "p · q", "Note"])
        self.diff_table.verticalHeader().setVisible(False)
        self.diff_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.diff_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.diff_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.diff_table.setShowGrid(False)
        self.diff_table.setWordWrap(True)
        hh = self.diff_table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for c in (1, 2, 4):
            hh.setSectionResizeMode(c, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(3, QHeaderView.ResizeMode.Fixed)
        hh.resizeSection(3, 230)
        hh.setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
        self.diff_table.itemSelectionChanged.connect(self._diff_row_chosen)
        body.addWidget(self.diff_table, 1)
        side, sl = card()
        side.setFixedWidth(330)
        self.dot_title = label("Each animal", "sectionTitle")
        sl.addWidget(self.dot_title)
        self.dots = DotPlot()
        sl.addWidget(self.dots)
        self.dot_words = label("", "muted")
        sl.addWidget(self.dot_words)
        self.watch_typical = QPushButton("Watch typical bouts")
        self.watch_typical.setToolTip("Open this pattern or behaviour on the Watch step, its bouts listed")
        self.watch_typical.clicked.connect(self._watch_diff_row)
        self.watch_typical.setVisible(False)
        sl.addWidget(self.watch_typical)
        sl.addStretch(1)
        body.addWidget(side)
        lay.addLayout(body, 1)
        return tab

    # ------------------------------------------------------------------ the behaviour rows
    @staticmethod
    def _clear(layout: QVBoxLayout) -> None:
        while layout.count():
            item = layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.hide()
                widget.setParent(None)  # gone at once, not at the next turn of the event loop
                widget.deleteLater()
            elif item.layout() is not None:
                BehavioursWindow._clear(item.layout())

    def _dot(self, colour: str, words: str) -> QWidget:
        lab = label(f'<span style="color:{colour}; font-size:13pt;">&#9679;</span> {words}', "", wrap=False)
        lab.setTextFormat(Qt.TextFormat.RichText)
        return lab

    def _behaviour_row(self, name: str, colour: str) -> QWidget:
        s = self.session
        src = s.behaviours.source(name)
        frame = QFrame()
        frame.setObjectName("behaviourRow")
        th = theme.current()
        frame.setStyleSheet(f"#behaviourRow {{ background: {th.sunken}; border-radius: 8px; }}")
        lay = QVBoxLayout(frame)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(6)
        head = QHBoxLayout()
        title = label(f'<span style="color:{colour}; font-size:13pt;">&#9632;</span> <b>{name.capitalize()}</b>'
                      f' &nbsp;<span style="color:{th.muted};">key {src.key}</span>', "", wrap=False)
        title.setTextFormat(Qt.TextFormat.RichText)
        head.addWidget(title)
        standing = s.behaviour_standing(name)
        head.addWidget(self._dot(STANDING_COLOURS[standing], STANDING_WORDS[standing]))
        head.addStretch(1)
        remove = QPushButton("Remove")
        remove.setToolTip(f"Stop finding {name} in this study")
        remove.clicked.connect(lambda _=False, n=name: self.remove(n))
        head.addWidget(remove)
        lay.addLayout(head)
        lay.addWidget(label(s.behaviour_words(name), "muted"))
        if src.kind == "trained":
            self._training_part(name, lay)
        return frame

    def _training_part(self, name: str, lay: QVBoxLayout) -> None:
        s = self.session
        n = len(s.behaviour_scored_videos(name))
        problem = s.behaviour_training_problem(name)
        if self.training == name:
            row = QHBoxLayout()
            bar = QProgressBar()
            bar.setRange(0, 0)
            bar.setFixedWidth(120)
            row.addWidget(bar)
            row.addWidget(label("Training… this takes from seconds to a few minutes; you can keep working.", ""), 1)
            lay.addLayout(row)
            return
        if problem:
            lay.addWidget(label(problem[0].upper() + problem[1:] + ".", "warning"))
            return
        trained = name in s.behaviours.classifiers
        row = QHBoxLayout()
        train = QPushButton("Train again" if trained else "Train")
        if not trained:
            train.setObjectName("primary")
        train.setToolTip(f"Learn {name} from your scoring on {n} videos; the videos are split in up to five parts, each kept aside in turn to check it")
        train.setEnabled(not self.busy)
        train.clicked.connect(lambda _=False, b=name: self.train(b))
        row.addWidget(train)
        row.addWidget(label(f"Scored on {n} videos.", "muted"), 1)
        lay.addLayout(row)
        if not trained:
            return
        row = QHBoxLayout()
        suggest = QPushButton("Suggest stretches to score")
        suggest.setToolTip("Stretches where the classifier is least sure: scoring them teaches it the most")
        suggest.setEnabled(not self.busy)
        suggest.clicked.connect(lambda _=False, b=name: self.suggest(b))
        save = QPushButton("Save this classifier…")
        save.setToolTip(CLASSIFIER_WORDS)
        save.clicked.connect(lambda _=False, b=name: self.save_classifier(b))
        row.addWidget(suggest)
        row.addWidget(save)
        row.addStretch(1)
        lay.addLayout(row)
        names = dict(s.behaviour_subjects())
        for key, a, b in self.suggested.get(name, []):
            line = QHBoxLayout()
            line.addWidget(label(f"{names.get(key, Path(key).name)}, {clock(a)} to {clock(b)}", ""), 1)
            go = QPushButton("Score…")
            go.setEnabled(not self.busy)
            go.clicked.connect(lambda _=False, k=key, t=a, n=name: self.score_video(k, t, [n]))
            line.addWidget(go)
            lay.addLayout(line)

    # ------------------------------------------------------------------ showing
    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if (event.type() in (QEvent.Type.StyleChange, QEvent.Type.PaletteChange) and hasattr(self, "rows_box")
                and theme.current().name != self._theme_shown):
            self._show_behaviours()  # the colours written into the rows follow the theme
            self._show_groups()
            self._show_discovery()
            for b in self._more_buttons:
                b.setStyleSheet(self.MORE_STYLE.format(theme.current().accent))

    def _session_changed(self, what: str) -> None:
        if what in ("behaviours", "results", "measures", "manual", "fit", "assay", "videos"):
            self.refresh()
        elif what == "subjects":  # groups typed on the Videos step: which groups can be compared
            self._show_groups_choice()

    def closeEvent(self, event) -> None:  # noqa: ANN001
        self.player.shutdown()
        self.overview.stop()
        super().closeEvent(event)

    def refresh(self) -> None:
        problem = self.session.behaviours_problem()
        self.find_button.setEnabled(problem is None and not self.busy and bool(self.session.behaviours.sources))
        self.save_button.setEnabled(not self.busy and (bool(self.session.behaviours.results)
                                                       or getattr(self.session, "discovery", None) is not None
                                                       or getattr(self.session, "group_comparison", None) is not None))
        keys = self.session.behaviour_subjects()
        current = self.current_key()
        rows = [k for k, _ in keys]
        for widget in (self.video_list, self.score_choice):
            widget.blockSignals(True)
        self.video_list.clear()
        self.score_choice.clear()
        for key, name in keys:
            item = QListWidgetItem(name)
            item.setData(Qt.ItemDataRole.UserRole, key)
            self.video_list.addItem(item)
            self.score_choice.addItem(name, key)
        at = rows.index(current) if current in rows else (0 if rows else -1)
        self.video_list.setCurrentRow(at)
        self.score_choice.setCurrentIndex(at)
        for widget in (self.video_list, self.score_choice):
            widget.blockSignals(False)
        row_h = self.video_list.sizeHintForRow(0) if rows else 20
        self.video_list.setFixedHeight(min(max(len(rows), 2), 5) * row_h + 8)
        self._show_behaviours()
        self._show_discovery()
        self._show_discover_kind()
        self._fill_chooser()
        self.show_video()
        self._show_check()
        self._show_groups_choice()
        self._show_groups()
        if problem and not self.busy:
            self.status.setText(problem)

    def _show_behaviours(self) -> None:
        s = self.session
        names = s.behaviours.behaviours()
        colours = behaviour_colours(names)
        self._theme_shown = theme.current().name
        self._clear(self.rows_box)
        for n in names:
            self.rows_box.addWidget(self._behaviour_row(n, colours[n]))
        self.empty_words.setVisible(not names)
        self._clear(self.rules_box)
        have = {src.rule_id for src in s.behaviours.sources}
        th = theme.current()
        for info in s.behaviour_rules():
            frame = QWidget()
            lay = QVBoxLayout(frame)
            lay.setContentsMargins(0, 0, 0, 0)
            lay.setSpacing(3)
            head = QHBoxLayout()
            title = label(f"{info.behaviour.capitalize()}", "", wrap=False)
            title.setStyleSheet("font-weight: 600;")
            head.addWidget(title)
            head.addWidget(self._dot(STANDING_COLOURS[info.standing], STANDING_WORDS[info.standing]))
            head.addStretch(1)
            add = QPushButton("Added" if info.rule_id in have else "Add")
            add.setEnabled(info.rule_id not in have and info.behaviour not in names)
            add.clicked.connect(lambda _=False, r=info.rule_id: self.add_rule(r))
            head.addWidget(add)
            lay.addLayout(head)
            looks = label(f"Looks for: {info.words}.", "muted")
            looks.setToolTip(f"How it did: {info.checked}.")
            lay.addWidget(looks)
            if info.standing == "poor":
                warn = label("Not recommended: it disagreed with people where it was checked. Use it only if you "
                             "check its bouts against your own scoring.", "")
                warn.setStyleSheet(f"color: {th.error_text}; font-weight: 600;")
                lay.addWidget(warn)
            self.rules_box.addWidget(frame)
        self.score_button.setEnabled(bool(names) and self.current_key() is not None and not self.busy)

    def current_key(self) -> str | None:
        item = self.video_list.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item is not None else None

    def _score_choice_changed(self, i: int) -> None:
        if 0 <= i < self.video_list.count() and i != self.video_list.currentRow():
            self.video_list.setCurrentRow(i)

    def show_video(self) -> None:
        s = self.session
        key = self.current_key()
        names = s.behaviours.behaviours()
        colours = behaviour_colours(names)
        if self.score_choice.currentIndex() != self.video_list.currentRow():
            self.score_choice.blockSignals(True)
            self.score_choice.setCurrentIndex(self.video_list.currentRow())
            self.score_choice.blockSignals(False)
        self.score_button.setEnabled(bool(names) and key is not None and not self.busy)
        self._show_lane_boxes(names)
        if key is None:
            if self._player_key is not None:
                self._player_key = None
                self.player.open(None)
            self.video_title.setText("No finished video yet")
            self.strips.set_data(None, [])
            self.table.setRowCount(0)
            self.comparison.setText("")
            self.comparison_title.setVisible(False)
            self.kappa_words.setVisible(False)
            self.score_words.setText("")
            self._fill_bouts()
            return
        self.video_title.setText(dict(s.behaviour_subjects()).get(key, Path(key).name))
        if key != self._player_key:
            self._player_key = key
            self.player.open(key)
        result = s.behaviour_result(key)
        strips = s.behaviour_strips(key)
        found = [n for n in names if n in result]
        lanes = s.pattern_lanes(key)
        shown = found or any(strips[n]["person"] for n in names) or lanes
        self.strips.set_data(s.behaviour_window(key) if shown else None,
                             [(n, colours[n], strips[n]) for n in names if n in result or strips[n]["person"]], lanes,
                             f"{self._noun().capitalize()}s")
        self.table.setRowCount(len(found))
        for i, n in enumerate(found):
            for c, text in enumerate(measure_row(n.capitalize(), result[n])):
                item = QTableWidgetItem(text)
                if c:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                if "error" in result[n]:
                    item.setToolTip(result[n]["error"])
                self.table.setItem(i, c, item)
        self.table.resizeRowsToContents()
        self.table.setFixedHeight(self.table.horizontalHeader().height() + sum(
            self.table.rowHeight(i) for i in range(self.table.rowCount())) + 4)
        self.table.setVisible(bool(found))
        lines = []
        for n in names:
            words = s.behaviour_comparison_words(key, n).replace(
                ", kappa nan.", "; kappa cannot be worked out when neither of you found it.")
            if words:
                lines.append(f'<span style="color:{colours[n]};">&#9632;</span> <b>{n.capitalize()}</b>: {words}')
        self.comparison.setText("<br>".join(lines))
        self.comparison_title.setVisible(bool(lines))
        self.kappa_words.setVisible(any("kappa" in line for line in lines))
        done = s.behaviour_scored_stretch(key)
        if not names:
            self.score_words.setText("Add a behaviour first: scoring by hand is for the behaviours in the list.")
        elif done is None:
            self.score_words.setText("This video is not scored by hand yet.")
        else:
            self.score_words.setText(f"Scored by hand from {clock(done[0])} to {clock(done[1])} of this video.")
        if not self._filling and self.chosen_kind() == "behaviour":
            self._fill_bouts()  # a behaviour's bouts are this video's
        if not found and names and not self.busy:
            self.status.setText("Press “Find on all videos” to find the behaviours.")
        elif found and not self.busy and self.status.text().startswith("Press “Find"):
            self.status.setText("")

    def _show_lane_boxes(self, names: list[str]) -> None:
        wanted = [*names] + ([PATTERNS_LANE] if getattr(self.session, "discovery", None) is not None else [])
        if list(self.lane_boxes) == wanted:
            return
        hidden = {n for n, b in self.lane_boxes.items() if not b.isChecked()}
        self._clear(self.lanes_holder)
        self.lane_boxes = {}
        for n in wanted:
            b = QCheckBox(n.capitalize())
            b.setChecked(n not in hidden)
            b.toggled.connect(self._lanes_ticked)
            self.lanes_holder.addWidget(b)
            self.lane_boxes[n] = b
        self._lanes_ticked()

    def _lanes_ticked(self) -> None:
        self.strips.set_hidden({n for n, b in self.lane_boxes.items() if not b.isChecked()})

    def _show_measures(self, on: bool) -> None:
        self.measures_box.setVisible(on)
        self.measures_button.setText(f"Measures on this video {'▾' if on else '▸'}")

    def _show_clips(self, on: bool) -> None:
        self.overview.setVisible(on)
        if on:
            kind, value = self.chosen()
            self.overview.show_pattern(value if kind == "pattern" else None)
        else:
            self.overview.show_pattern(None)

    # ------------------------------------------------------------------ watching bout by bout
    def chosen(self) -> tuple[str | None, object]:
        """What the bout list is for: ("behaviour", name), ("pattern", number) or (None, None)."""
        data = self.chooser.currentData()
        return (data[0], data[1]) if data else (None, None)

    def chosen_kind(self) -> str | None:
        return self.chosen()[0]

    def _fill_chooser(self) -> None:
        s = self.session
        names = s.behaviours.behaviours()
        items: list[tuple[str, tuple[str, object]]] = [(n.capitalize(), ("behaviour", n)) for n in names]
        for row in sorted(s.discovery_table(), key=lambda r: (not r["stable"], -r["share"])):  # stable, common first
            j = int(row["pattern"])
            items.append((f"{s.pattern_label(j)} · {100 * row['share']:.1f}% of time"
                          + ("" if row["stable"] else " · read with care"), ("pattern", j)))
        current = self.chooser.currentData()
        if [self.chooser.itemData(i) for i in range(self.chooser.count())] == [d for _, d in items]:
            for i, (text, _) in enumerate(items):
                self.chooser.setItemText(i, text)
            return
        self.chooser.blockSignals(True)
        self.chooser.clear()
        for text, data in items:
            self.chooser.addItem(text, data)
        at = next((i for i, (_, d) in enumerate(items) if d == current), 0 if items else -1)
        self.chooser.setCurrentIndex(at)
        self.chooser.blockSignals(False)
        self._chosen()

    def choose(self, kind: str, value: object) -> bool:
        """Choose a behaviour or pattern to watch; False when it is not in the list."""
        for i in range(self.chooser.count()):
            if self.chooser.itemData(i) == (kind, value):
                if self.chooser.currentIndex() == i:
                    self._chosen()
                else:
                    self.chooser.setCurrentIndex(i)
                return True
        return False

    def _chosen(self) -> None:
        kind, value = self.chosen()
        s = self.session
        self.pattern_box.setVisible(kind == "pattern")
        if kind == "pattern":
            j = int(value)
            stable = next((r["stable"] for r in s.discovery_table() if int(r["pattern"]) == j), True)
            self.pattern_words.setText(f"Looks like: {s.pattern_words(j)}.")
            self.care_words.setVisible(not stable)
            self.pattern_name.setText(s.pattern_names().get(j, ""))
        self.clips_box.setVisible(getattr(s, "discovery", None) is not None)
        self.clips_box.setEnabled(kind == "pattern")
        if self.clips_box.isChecked():
            self.overview.show_pattern(value if kind == "pattern" else None)
        self._fill_bouts()

    def _named(self) -> None:
        kind, value = self.chosen()
        if kind != "pattern":
            return
        text = self.pattern_name.text().strip()
        if text != self.session.pattern_names().get(int(value), ""):
            self.session.set_pattern_name(int(value), text)
            self._fill_chooser()
            self._show_discovery()
            if self.player.mark is not None and self.selected is not None:
                start, stop, _, colour = self.player.mark
                self.player.mark = (start, stop, self.session.pattern_label(int(value)), colour)

    def _bout_name_colour(self) -> tuple[str, str]:
        kind, value = self.chosen()
        if kind == "pattern":
            return self.session.pattern_label(int(value)), pattern_colour(int(value))
        if kind == "behaviour":
            names = self.session.behaviours.behaviours()
            return str(value).capitalize(), behaviour_colours(names).get(str(value), "#555555")
        return "", "#555555"

    def _fill_bouts(self) -> None:
        """The bouts of the behaviour (on this video) or pattern (on every video) chosen."""
        s = self.session
        kind, value = self.chosen()
        key = self.current_key()
        if kind == "behaviour" and key:
            strip = s.behaviour_strips(key).get(str(value)) or {}
            items = [(key, float(a), float(b)) for a, b in (strip.get("software") or [])]
        elif kind == "pattern":
            items = [(k, float(a), float(b)) for k, a, b in s.pattern_bouts(int(value))]
        else:
            items = []
        self.bout_items = items
        self.selected = None
        self.player.clear_mark()
        self.strips.set_mark(None)
        names = dict(s.behaviour_subjects())
        groups = s.discovery_groups()
        checks = s.bout_checks(key, str(value)) if kind == "behaviour" and key else {}
        shown = items[:MAX_BOUT_ROWS]
        self.bout_table.blockSignals(True)
        self.bout_table.clearSelection()
        self.bout_table.setRowCount(len(shown))
        self.bout_table.setColumnHidden(0, kind != "pattern")
        self.bout_table.setColumnHidden(4, kind != "behaviour")
        for r, (k, a, b) in enumerate(shown):
            video = names.get(k, Path(k).name) + (f" ({groups[k]})" if k in groups else "")
            verdict = checks.get(f"{a:.3f}")
            cells = [video, clock_fine(a), clock_fine(b), f"{b - a:.1f} s",
                     "yes" if verdict is True else "no" if verdict is False else ""]
            for c, text in enumerate(cells):
                item = QTableWidgetItem(text)
                if c:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.bout_table.setItem(r, c, item)
        self.bout_table.blockSignals(False)
        self._show_check()

    def _bout_row_chosen(self) -> None:
        rows = self.bout_table.selectionModel().selectedRows()
        if rows and rows[0].row() != self.selected:
            self.go_to_bout(rows[0].row())

    def go_to_bout(self, i: int) -> None:
        """Show bout ``i`` of the list: its video opened if another, from two seconds before it to two seconds
        after it, its span marked on the strips and its name on the picture while it lasts."""
        if not 0 <= i < len(self.bout_items):
            return
        key, a, b = self.bout_items[i]
        self.selected = i
        if key != self.current_key():
            self._open_subject(key)
        self.bout_table.blockSignals(True)
        if i < self.bout_table.rowCount():
            self.bout_table.selectRow(i)
            self.bout_table.scrollToItem(self.bout_table.item(i, 1))
        self.bout_table.blockSignals(False)
        name, colour = self._bout_name_colour()
        self.player.watch(a, b, name, colour)
        self.strips.set_mark((a, b))
        self._show_check()

    def _open_subject(self, key: str) -> None:
        self._filling = True  # a pattern's list spans videos: opening another keeps it
        try:
            for row in range(self.video_list.count()):
                if self.video_list.item(row).data(Qt.ItemDataRole.UserRole) == key:
                    self.video_list.setCurrentRow(row)
                    break
        finally:
            self._filling = False

    def watch_bout(self, key: str, start_s: float, stop_s: float) -> None:
        """Watch one bout (from an overview clip): chosen in the list when it is there."""
        for i, (k, a, _) in enumerate(self.bout_items):
            if k == key and abs(a - start_s) < 1e-6:
                self.go_to_bout(i)
                return
        if key != self.current_key():
            self._open_subject(key)
        name, colour = self._bout_name_colour()
        self.player.watch(start_s, stop_s, name, colour)
        self.strips.set_mark((start_s, stop_s))

    def watch(self, subject: str, t: float) -> None:
        """Show a moment of a recording in the player."""
        self._open_subject(subject)
        self.player.seek_time(t)

    def jump(self, direction: int) -> None:
        """The next (or previous) bout in the list, by item: the two seconds shown before a bout never send
        Next back to the bout already shown."""
        if not self.bout_items:
            return
        kind, _ = self.chosen()
        if kind == "behaviour":
            starts = [a for _, a, _ in self.bout_items]
            stops = [b for _, _, b in self.bout_items]
            stops_watched = [b + 2.0 for b in stops]  # still "within" a bout while its two seconds after play
            k = step_item(starts, stops_watched, self.selected, self.player.now(), direction, lead_s=2.0)
        else:
            k = (0 if direction > 0 else None) if self.selected is None else self.selected + direction
        if k is not None and 0 <= k < len(self.bout_items):
            self.go_to_bout(k)

    def judge(self, agree: bool) -> None:
        """The person's verdict on the bout chosen in the list (by its place in the list, not by where the video
        is), then on to the next bout."""
        kind, value = self.chosen()
        if kind != "behaviour" or self.selected is None:
            return
        key, a, _ = self.bout_items[self.selected]
        self.session.set_bout_check(key, str(value), a, agree)
        item = self.bout_table.item(self.selected, 4)
        if item is not None:
            item.setText("yes" if agree else "no")
        if self.selected + 1 < len(self.bout_items):
            self.go_to_bout(self.selected + 1)
        else:
            self._show_check()

    def _show_check(self) -> None:
        kind, value = self.chosen()
        n = len(self.bout_items)
        i = self.selected
        noun = "bout" if n == 1 else "bouts"
        where = " on every video" if kind == "pattern" else ""
        self.counter.setText(f"bout {i + 1} of {n}" if i is not None else f"{n} {noun}{where}")
        judging = kind == "behaviour"
        for b in (self.agree_button, self.disagree_button):
            b.setVisible(judging)
            b.setEnabled(judging and i is not None)
        self.prev_bout.setEnabled(n > 0)
        self.next_bout.setEnabled(n > 0)
        key = self.current_key()
        if judging and key:
            self.check_words.setText(self.session.bout_check_words(key, str(value)))
            verdict = (self.session.bout_checks(key, str(value)).get(f"{self.bout_items[i][1]:.3f}")
                       if i is not None else None)
            self.agree_button.setText("Yes, it is ✓" if verdict is True else "Yes, it is")
            self.disagree_button.setText("No, it is not ✓" if verdict is False else "No, it is not")
        elif kind == "pattern":
            more = f" The first {MAX_BOUT_ROWS} are listed." if n > MAX_BOUT_ROWS else ""
            self.check_words.setText("The most typical bouts come first (closest to its usual length, one video at a "
                                     f"time). Watch several and give the {self._noun()} a name if it is one thing."
                                     + more)
        elif not self.chooser.count():
            self.check_words.setText("Add a behaviour or find patterns on the Behaviours step to watch them here.")
        else:
            self.check_words.setText("")

    # ------------------------------------------------------------------ patterns found without labels
    def _noun(self) -> str:
        """What the patterns on show are called: "syllable" or "pattern"."""
        return {"syllables": "syllable", "pairs": "motif"}.get(self.session.discovery_method(), "pattern")

    def _show_discovery(self) -> None:
        s = self.session
        noun = self._noun()
        self.watch_pattern_button.setText(f"Watch this {noun}")
        self.clips_box.setText(f"Small clips of this {noun} side by side")
        self.care_words.setText(f"Read with care: this {noun} did not come back in most fits.")
        found = getattr(s, "discovery", None) is not None
        self.discovery_words.setText(s.discovery_words() if found else "")
        self.discovery_words.setVisible(found)
        rows = s.discovery_table()
        self.patterns_view.setVisible(bool(rows))
        self.watch_pattern_button.setVisible(bool(rows))
        self.patterns_view.setRowCount(len(rows))
        for r, row in enumerate(rows):
            j = int(row["pattern"])
            cells = [s.pattern_label(j), f"{100 * row['share']:.1f}", number(row["median_bout_s"], 2),
                     "yes" if row["stable"] else "no", s.pattern_words(j)]
            for c, text in enumerate(cells):
                item = QTableWidgetItem(text)
                item.setData(Qt.ItemDataRole.UserRole, j)
                if c == 0:
                    item.setForeground(QColor(pattern_colour(j)).darker(115) if theme.current().name == "light"
                                       else QColor(pattern_colour(j)))
                    font = QFont(item.font())
                    font.setBold(True)
                    item.setFont(font)
                if 1 <= c <= 3:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                if not row["stable"]:
                    item.setToolTip("Did not come back in most fits: read with care")
                self.patterns_view.setItem(r, c, item)
        self.patterns_view.resizeRowsToContents()

    def _watch_pattern_row(self, r: int) -> None:
        item = self.patterns_view.item(r, 0)
        if item is None:
            return
        self.show_tab(1)
        if self.choose("pattern", int(item.data(Qt.ItemDataRole.UserRole))) and self.bout_items:
            self.go_to_bout(0)

    def _show_discover_kind(self) -> None:
        """The choice of what to find: its words, the count's name, and whether syllables can be found here."""
        syl = self.discover_kind.currentData() == "syllables"
        pairs = self.discover_kind.currentData() == "pairs"
        why = self.session.syllables_unavailable() if syl else self.session.pairs_unavailable() if pairs else ""
        self.discover_kind_words.setText(why or dict(DISCOVERY_KIND_WORDS)[self.discover_kind.currentData()])
        self.discover_kind_words.setObjectName("warning" if why else "muted")
        self.discover_kind_words.style().unpolish(self.discover_kind_words)
        self.discover_kind_words.style().polish(self.discover_kind_words)
        self.n_patterns_label.setText("Most syllables" if syl else "Number of patterns")
        self.n_patterns.setToolTip("An upper bound: rarely used syllables are dropped" if syl else
                                   "More patterns split movement more finely into rarer, shorter kinds")
        self.discover_button.setText("Find syllables on all videos" if syl else "Find motifs on all videos" if pairs
                                     else "Find patterns on all videos")
        self.discover_button.setEnabled(not why and not self.busy and self.session.behaviours_problem() is None)

    def discover(self) -> None:
        if self.busy:
            return
        method = self.discover_kind.currentData()
        syl = method == "syllables"
        if (syl and self.session.syllables_unavailable()) or (method == "pairs" and self.session.pairs_unavailable()):
            self._show_discover_kind()
            return
        self._set_busy("Finding movement syllables from the pose points: fitted five times from different starts "
                       "(several minutes, longer with many videos)…" if syl else
                       "Finding patterns: fitted five times from different starts (a minute or more)…")
        n = self.n_patterns.value()
        what = "Syllables" if syl else "Motifs" if method == "pairs" else "Patterns"

        def done(_result: object) -> None:
            self._set_busy("")
            self.session.discovery_done()
            self.refresh()
            self.status.setText(f"{what} found: watch them on the Watch step; read the stable ones.")

        def failed(e: BaseException, _tb: str) -> None:
            self._set_busy("")
            self.status.setText(f"{what} could not be found: {e}")

        run_in_thread(lambda: self.session.run_discovery(n, method=method), done, failed)

    # ------------------------------------------------------------------ groups
    def _show_groups_choice(self) -> None:
        s = self.session
        groups = s.comparable_groups()
        for combo, default in ((self.group_a, 0), (self.group_b, 1)):
            was = combo.currentText()
            if [combo.itemText(i) for i in range(combo.count())] != groups:
                combo.blockSignals(True)
                combo.clear()
                combo.addItems(groups)
                combo.setCurrentIndex(groups.index(was) if was in groups else min(default, len(groups) - 1))
                combo.blockSignals(False)
        if len(groups) >= 2 and self.group_a.currentText() == self.group_b.currentText():
            self.group_b.setCurrentText(next(g for g in groups if g != self.group_a.currentText()))
        enough = len(groups) >= 2
        if enough:
            self.groups_needed.setVisible(False)
        else:
            have = sorted(set(s.comparison_groups().values()))
            self.groups_needed.setText(
                "Two groups of at least three animals each are needed. Give each video a group (for example saline "
                "or drug) in the Group column of the Videos step, then come back."
                + (f" Groups with two animals or more now: {', '.join(groups)}." if groups else
                   f" Groups typed so far: {', '.join(have)}." if have else ""))
            self.groups_needed.setVisible(True)
        has_discovery = getattr(s, "discovery", None) is not None
        self.include_boxes["patterns"].setEnabled(has_discovery)
        self.include_boxes["patterns"].setToolTip("" if has_discovery else "Find patterns on the Behaviours step first")
        self.include_boxes["behaviours"].setEnabled(bool(s.behaviours.results))
        self.include_boxes["behaviours"].setToolTip("" if s.behaviours.results else "Find behaviours first")
        has_pose = s.has_posture_points()
        self.include_boxes["posture"].setEnabled(has_pose)
        self.include_boxes["posture"].setToolTip(
            "Spine bend, stretch, width, stride frequency and length, from the pose points" if has_pose
            else "Needs the general pose model's points (Run step)")
        for b in (self.group_a, self.group_b):
            b.setEnabled(enough)
        self.compare_button.setEnabled(enough and not self.busy)

    def compare(self) -> None:
        if self.busy:
            return
        a, b = self.group_a.currentText(), self.group_b.currentText()
        if not a or not b or a == b:
            self.status.setText("Choose two different groups to compare.")
            return
        include = tuple(k for k, box in self.include_boxes.items() if box.isChecked() and box.isEnabled())
        if not include:
            self.status.setText("Tick at least one kind of number to compare.")
            return
        self._set_busy(f"Comparing {a} with {b}: shuffling the animals between the groups 2000 times…")

        def done(_result: object) -> None:
            self._set_busy("")
            self.status.setText(f"Compared {a} with {b}.")
            self._show_groups()

        def failed(e: BaseException, _tb: str) -> None:
            self._set_busy("")
            self.status.setText(f"The groups could not be compared: {e}.")

        run_in_thread(lambda: self.session.compare_two_groups(a, b, include), done, failed)

    def _show_groups(self) -> None:
        s = self.session
        c = getattr(s, "group_comparison", None)
        self.groups_result.setText(s.group_comparison_words().replace(" " + c.warning, "") if c is not None and c.warning
                                   else s.group_comparison_words())
        self.groups_result.setVisible(c is not None)
        self.groups_warning.setText(c.warning if c is not None else "")
        self.groups_warning.setVisible(bool(c is not None and c.warning))
        before = self._diff_row()
        self.diff_rows = list(c.rows) if c is not None else []
        self.diff_table.blockSignals(True)
        self.diff_table.clearSelection()
        self.diff_table.setRowCount(len(self.diff_rows))
        if c is not None:
            self.diff_table.setHorizontalHeaderLabels(["Measure", f"Mean\n{c.group_a}", f"Mean\n{c.group_b}",
                                                       f"Effect size\n{c.group_b} vs {c.group_a}",
                                                       "p · q", "Note"])
            head = self.diff_table.horizontalHeaderItem(4)
            if head is not None:
                head.setToolTip(PQ_TIP)
            head = self.diff_table.horizontalHeaderItem(3)
            if head is not None:
                head.setToolTip(f"How far {c.group_b} is from {c.group_a}, in units of the spread between animals "
                                "(Hedges' g): right of the middle line, higher in " + c.group_b + "; the grey band is "
                                "what chance alone gives")
            spans = [abs(v) for r in self.diff_rows for v in (r.g_low, r.g_high, r.hedges_g) if _finite(v)]
            scale = max([*spans, (c.chance_max_g if _finite(c.chance_max_g) else 0.0) * 1.15, 1.0])
            th = theme.current()
            small = QFont(self.diff_table.font())
            small.setPointSizeF(8.5)
            for r, row in enumerate(self.diff_rows):
                pct = row.kind == "pattern"

                def fmt(v: float, p: bool = pct) -> str:
                    return "–" if not _finite(v) else f"{100 * v:.1f}%" if p else f"{v:.3g}"

                kind_words = {"pattern": "pattern", "behaviour": "behaviour", "measure": "test measure"}.get(row.kind,
                                                                                                            row.kind)
                g_words = (f"g {row.hedges_g:+.2f} [{row.g_low:+.2f}, {row.g_high:+.2f}]"
                           if _finite(row.hedges_g) and _finite(row.g_low) and _finite(row.g_high) else "g –")
                cells = [f"{row.name}\n{kind_words} · {g_words}", fmt(row.mean_a), fmt(row.mean_b), "",
                         f"p {row.p:.3g}\nq {row.q:.3g}" if _finite(row.p) and _finite(row.q) else "–",
                         row.note]
                for col, text in enumerate(cells):
                    item = QTableWidgetItem(text)
                    if col in (1, 2):
                        item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                    if col == 4:
                        item.setFont(small)
                        item.setForeground(QColor(th.muted))
                        item.setToolTip(PQ_TIP)
                    if col == 5 and text:
                        item.setForeground(QColor(th.warning_text if th.name == "dark" else th.error_text))
                    if row.above_chance:
                        item.setBackground(QColor(th.accent_soft))
                        if col == 0:
                            font = QFont(item.font())
                            font.setBold(True)
                            item.setFont(font)
                    self.diff_table.setItem(r, col, item)
                bar = EffectBar(row.hedges_g, row.g_low, row.g_high, c.chance_max_g, scale, row.above_chance)
                self.diff_table.setCellWidget(r, 3, bar)
            self.diff_table.resizeRowsToContents()
            again = next((r for r, row in enumerate(self.diff_rows) if before is not None and row.name == before.name),
                         None)
            if again is not None:
                self.diff_table.selectRow(again)  # the row chosen stays chosen (a new theme, a refresh)
        self.diff_table.blockSignals(False)
        self._diff_row_chosen()

    def _diff_row(self):  # noqa: ANN202 - groups.Difference | None
        if not hasattr(self, "diff_rows"):
            return None
        rows = self.diff_table.selectionModel().selectedRows() if self.diff_table.selectionModel() else []
        if not rows or rows[0].row() >= len(getattr(self, "diff_rows", [])):
            return None
        return self.diff_rows[rows[0].row()]

    def _diff_row_chosen(self) -> None:
        s = self.session
        c = getattr(s, "group_comparison", None)
        row = self._diff_row()
        if c is None or row is None:
            self.dots.set_values([], ("", ""))
            self.dot_title.setText("Each animal")
            self.dot_words.setText("Choose a row to see each animal's value by group." if c is not None else
                                   "Compare two groups to see what separates them.")
            self.watch_typical.setVisible(False)
            return
        values = s.subject_group_values(row)
        self.dots.set_values(values, (c.group_a, c.group_b), percent=row.kind == "pattern")
        self.dot_title.setText(row.name)
        above = ("beyond what chance alone gives among these measures: worth following up with new animals, not proof"
                 if row.above_chance else "within what chance alone gives among these measures")
        self.dot_words.setText(f"A dot per animal; the bar is each group's mean. This difference is {above}."
                               + (f" {row.note[0].upper()}{row.note[1:]}." if row.note else ""))
        self.watch_typical.setVisible(self._diff_target(row) is not None)

    def _diff_target(self, row) -> tuple[str, object] | None:  # noqa: ANN001
        s = self.session
        if row.kind == "pattern" and getattr(s, "discovery", None) is not None:
            for j in range(1, s.discovery.n_patterns + 1):
                if row.name == f"{s.pattern_label(j)} (share of time)":
                    return "pattern", j
        if row.kind == "behaviour":
            name = row.name.removesuffix(" (% of the test)")
            if name in s.behaviours.behaviours():
                return "behaviour", name
        return None

    def _watch_diff_row(self) -> None:
        row = self._diff_row()
        target = self._diff_target(row) if row is not None else None
        if target is None:
            return
        self.show_tab(1)
        if self.choose(*target) and self.bout_items:
            self.go_to_bout(0)

    # ------------------------------------------------------------------ busy
    def _set_busy(self, what: str) -> None:
        self.busy = what
        self.busy_bar.setVisible(bool(what))
        if what:
            self.status.setText(what)
        self.find_button.setEnabled(not what and self.session.behaviours_problem() is None
                                    and bool(self.session.behaviours.sources))
        self.score_button.setEnabled(not what and bool(self.session.behaviours.sources))
        self._show_discover_kind()
        self.compare_button.setEnabled(not what and len(self.session.comparable_groups()) >= 2)
        s = self.session
        self.save_button.setEnabled(not what and (bool(s.behaviours.results) or getattr(s, "discovery", None) is not None
                                                  or getattr(s, "group_comparison", None) is not None))
        self._show_behaviours()

    # ------------------------------------------------------------------ adding and removing
    def _added(self, fn, *args) -> bool:  # noqa: ANN001
        try:
            fn(*args)
        except (ValueError, OSError, KeyError) as e:
            self.add_error.setText(f"Could not add it: {e}.")
            self.add_error.setVisible(True)
            return False
        self.add_error.setVisible(False)
        return True

    def add_rule(self, rule_id: str) -> None:
        if self._added(self.session.add_behaviour_rule, rule_id):
            self._find_after_adding()

    def open_classifier(self) -> None:
        path = self.choose_open()
        if path and self._added(self.session.add_behaviour_file, path):
            self._find_after_adding()

    def teach(self) -> None:
        name = self.name_edit.text().strip().lower()
        key = self.key_edit.text().strip()
        if self._added(self.session.add_behaviour_to_train, name, key):
            self.name_edit.clear()
            self.key_edit.clear()
            got = self.session.behaviours.source(name).key
            if key and got != key.upper():
                self.add_error.setText(f"The key {key.upper()} was taken; {name} is scored with {got}.")
                self.add_error.setVisible(True)

    def _find_after_adding(self) -> None:
        if self.session.behaviours.results and not self.busy:
            self.find_all()  # videos already searched: search them for the new behaviour too

    def remove(self, name: str) -> None:
        if name in self.session.behaviours.classifiers and self.session.behaviours.source(name).kind == "trained":
            if not self.ask(f"Remove {name}? Its classifier is lost unless you saved it; your scoring by hand is kept."):
                return
        self.suggested.pop(name, None)
        self.trained_words.pop(name, None)
        self.session.remove_behaviour(name)

    # ------------------------------------------------------------------ finding
    def save_files(self) -> list[Path]:
        """Write the behaviour, pattern and group tables into the results folder and say where."""
        folder = self.session.out_dir or self.session.default_out_dir()
        if folder is None:
            self.status.setText("Add a video first: the tables go into its results folder.")
            return []
        try:
            folder = Path(folder) / "behaviours"
            written = self.session.write_behaviour_files_in(folder)
        except OSError as exc:
            self.status.setText(f"The tables could not be written in {folder}: {exc}")
            return []
        names = ", ".join(p.name for p in written)
        self.status.setText(f"Saved in {folder}: {names}." if written else "Nothing to save yet: find the behaviours first.")
        return written

    def find_all(self) -> None:
        keys = [k for k, _ in self.session.behaviour_subjects()]
        if not keys or self.busy:
            return
        self._find_next(keys, 0)

    def _find_next(self, keys: list[str], i: int) -> None:
        if i >= len(keys):
            self._set_busy("")
            self.status.setText(f"Found the behaviours on {len(keys)} video{'s' if len(keys) != 1 else ''}.")
            self.session.changed.emit("behaviours")
            return
        self._set_busy(f"Finding the behaviours: video {i + 1} of {len(keys)}…")

        def failed(e: BaseException, _tb: str) -> None:
            self._set_busy("")
            self.status.setText(f"The behaviours could not be found: {e}")

        run_in_thread(lambda: self.session.detect_behaviours([keys[i]], emit=False),
                      lambda _: self._find_next(keys, i + 1), failed)

    # ------------------------------------------------------------------ training
    def train(self, name: str) -> None:
        if self.busy:
            return
        self.training = name
        self._set_busy(f"Training {name}…")

        def done(words: str) -> None:
            self.training = None
            self._set_busy("Finding it on every video…")
            self.session.behaviour_trained(name)
            self.trained_words[name] = words
            self.suggested.pop(name, None)
            self._set_busy("")
            self.status.setText(f"Trained {name}: how well it did is under its name.")
            self.refresh()

        def failed(e: BaseException, _tb: str) -> None:
            self.training = None
            self._set_busy("")
            self.status.setText(f"Training {name} did not work: {e}")

        run_in_thread(lambda: self.session.train_behaviour(name), done, failed)

    def suggest(self, name: str) -> None:
        self.suggested[name] = self.session.behaviour_suggestions(name)
        if not self.suggested[name]:
            self.status.setText(f"No stretch to suggest for {name}: no video has an unscored stretch of 10 s left.")
        self._show_behaviours()

    def save_classifier(self, name: str) -> None:
        safe = "".join(c if c.isalnum() else "_" for c in name)
        path = self.choose_save(f"{safe}.vole-classifier.json")
        if not path:
            return
        try:
            written = self.session.save_behaviour_classifier(name, path)
        except (OSError, ValueError) as e:
            self.status.setText(f"The classifier could not be saved: {e}")
            return
        self.status.setText(f"Saved the classifier for {name} as {written}.")

    # ------------------------------------------------------------------ scoring by hand
    def scoring_dialog(self, key: str, start_s: float | None = None,
                       behaviours: list[str] | None = None) -> BehaviourScoringDialog | None:
        """The scoring window for this video, at ``start_s`` (a suggested stretch) or the window's start,
        for ``behaviours`` (default all): only those get a scoring."""
        s = self.session
        entry = s.behaviour_video(key)
        window = s.behaviour_window(key)
        if entry is None or window is None or not s.behaviours.sources:
            return None
        names = s.behaviours.behaviours()
        dialog = BehaviourScoringDialog(entry.path, entry.index, window, scheme=s.behaviour_scheme(behaviours), parent=self,
                                        colours=behaviour_colours(names), subject=dict(s.behaviour_subjects()).get(key, entry.name), intro=SCORING_INTRO,
                                        question="Behaviours",
                                        prompt="Press a behaviour's key when it starts, and again when it stops")
        dialog.start_s = window[0]
        dialog.behaviours = behaviours
        if start_s is not None:
            dialog.start_s = s.behaviour_scoring_start(key, start_s, behaviours)
            dialog.seek_time(dialog.start_s)
            if abs(dialog.start_s - start_s) > 0.5:
                dialog.subject_label.setText(f"{entry.name}: scoring continues from {clock(dialog.start_s)}, where "
                                             "your scoring of this video stopped, so that what you scored is kept")
        return dialog

    def keep_scoring(self, key: str, dialog: BehaviourScoringDialog) -> None:
        """Keep what the person scored in the dialog (after it was accepted)."""
        if dialog.layer is None or dialog.scored_until is None:
            return
        window = self.session.behaviour_window(key)
        which = getattr(dialog, "behaviours", None)
        if window is not None and dialog.start_s <= window[0]:
            self.session.set_behaviour_score(key, dialog.layer, dialog.scored_until, which)
        else:
            self.session.continue_behaviour_score(key, dialog.layer, dialog.start_s, dialog.scored_until, which)

    def score_video(self, key: str | None = None, start_s: float | None = None,
                    behaviours: list[str] | None = None) -> None:
        key = key or self.current_key()
        if key is None or self.busy:
            return
        if behaviours is None:
            behaviours = self._choose_behaviours(self.session.behaviours.behaviours())
            if not behaviours:
                return
        dialog = self.scoring_dialog(key, start_s, behaviours)
        if dialog is None:
            return
        if dialog.exec():
            self.keep_scoring(key, dialog)

    # ------------------------------------------------------------------ choosing files
    def _choose_behaviours(self, names: list[str]) -> list[str]:
        """Which behaviours the person will watch for (only those get a scoring; the others are not
        counted as absent). One behaviour: no question."""
        if len(names) <= 1:
            return list(names)
        from PySide6.QtWidgets import QDialog, QDialogButtonBox

        d = QDialog(self)
        d.setWindowTitle("Which behaviours will you score?")
        lay = QVBoxLayout(d)
        lay.addWidget(label("Tick the behaviours you will watch for. Only these are scored: a behaviour you do not "
                            "watch for is not counted as absent.", "muted"))
        boxes = []
        for n in names:
            box = QCheckBox(n)
            box.setChecked(True)
            lay.addWidget(box)
            boxes.append(box)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(d.accept)
        buttons.rejected.connect(d.reject)
        lay.addWidget(buttons)
        if not d.exec():
            return []
        return [n for n, b in zip(names, boxes, strict=True) if b.isChecked()]

    def _ask(self, question: str) -> bool:
        return QMessageBox.question(self, "Behaviours", question) == QMessageBox.StandardButton.Yes

    def _choose_open(self) -> str:
        path, _ = QFileDialog.getOpenFileName(self, "Open a classifier file", str(self.session.out_dir or ""),
                                              "Vole classifier (*.vole-classifier.json)")
        return path

    def _choose_save(self, suggested: str) -> str:
        start = str(Path(self.session.out_dir) / suggested) if self.session.out_dir else suggested
        path, _ = QFileDialog.getSaveFileName(self, "Save this classifier", start,
                                              "Vole classifier (*.vole-classifier.json)")
        return path
