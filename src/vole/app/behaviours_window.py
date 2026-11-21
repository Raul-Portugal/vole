"""The Behaviours window (milestone "Behaviour", `docs/PHENOTYPING.md` 4.7): which behaviours the study
finds and where each comes from, adding rules, classifier files and behaviours to teach, scoring them by
hand, training, and each video's behaviours as strips, measures and a comparison with the person.

Opened from the Results step; it works on the session's side (`session_behaviours.py`) only.
"""

from __future__ import annotations

import math
from pathlib import Path

from PySide6.QtCore import QEvent, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import (
    QAbstractItemView,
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
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from . import theme
from .score_by_hand import ScoreByHandDialog
from .session import Session
from .threads import run_in_thread
from .widgets import card, label

STANDING_COLOURS = {"agrees": "#3A9E7A", "rough": "#E2B33C", "poor": "#D55E00", "unknown": "#8A9099"}
STANDING_WORDS = {"agrees": "agrees with people", "rough": "roughly right", "poor": "not recommended",
                  "unknown": "not known on your videos"}
STANDING_LEGEND = ("The mark beside each behaviour says how well it is known to work. Green: it agreed with "
                   "people about as well as people agree with each other, where it was checked. Amber: roughly; "
                   "check its bouts. Red: poorly; not recommended. Grey: not known on videos like yours until you "
                   "score one by hand.")
INTRO = ("Behaviours such as head dips, grooming or rearing, found on every video of this study. A rule needs no "
         "training; a behaviour of your own is taught by scoring it by hand on a few videos.")
SCORING_INTRO = ("Play the video. Press a behaviour's key when it starts and again when it stops; behaviours may "
                 "overlap. Everything you do not mark in the stretch you score counts as “not this behaviour”, so "
                 "watch for every behaviour in the list. Done keeps what is scored up to where you stopped.")
SCORING_WORDS = ("Each behaviour has a key: press it when the behaviour starts and again when it stops. In the "
                 "stretch you score, everything you do not mark counts as “not this behaviour”, so watch for all "
                 "of them at once. Scoring a video again from the start replaces its earlier scoring.")
CLASSIFIER_WORDS = ("A classifier belongs to the set-up it learned from (the apparatus, camera and light): on another "
                    "set-up, score a video by hand to see how it does there.")
MEASURE_HEADERS = ["Behaviour", "Time\n(s)", "% of\nthe time", "Bouts", "Mean\nbout (s)", "Longest\nbout (s)",
                   "First bout\nafter (s)", "Animal\nseen"]


def clock(seconds: float) -> str:
    """Video time as minutes and seconds, 1:05."""
    seconds = max(float(seconds), 0.0)
    m, s = divmod(int(round(seconds)), 60)
    return f"{m}:{s:02d}"


def number(value: float | None, digits: int = 1) -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "–"
    return f"{value:.{digits}f}"


def behaviour_colours(names: list[str]) -> dict[str, str]:
    return {n: theme.CUSTOM_PALETTE[i % len(theme.CUSTOM_PALETTE)] for i, n in enumerate(names)}


def measure_row(name: str, result: dict) -> list[str]:
    """One row of the measures table for a behaviour's result on one video."""
    if "error" in result:
        return [name, "–", "–", "–", "–", "–", "–", "–"]
    m = result["measures"]
    bouts = int(m["bouts"])
    return [name, number(m["seconds"]), number(m["percent"]), str(bouts), number(m["mean_bout_s"]),
            number(m["longest_bout_s"]), number(m["latency_s"]) if bouts else "none",
            f"{100 * result.get('known_share', math.nan):.0f}%"]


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


class BehaviourStrips(QWidget):
    """Each behaviour over the analysis window: the software's bouts and, beneath, the person's, with the
    stretch the person scored shown and the rest left blank."""

    TITLE_W = 170
    LANE_H = 14
    GAP = 4
    BLOCK_GAP = 10
    AXIS_H = 18

    seek = Signal(float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.window: tuple[float, float] | None = None
        self.rows: list[tuple[str, str, dict]] = []  # name, colour, strip
        self.position: float | None = None
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("Click to watch that moment in the player")
        self._resize()

    def set_position(self, t: float | None) -> None:
        self.position = t
        self.update()

    def mousePressEvent(self, event) -> None:  # noqa: ANN001
        if self.window is None:
            return
        a, b = self.window
        w = max(self.width() - self.TITLE_W - 8, 1)
        frac = min(max((event.position().x() - self.TITLE_W) / w, 0.0), 1.0)
        self.seek.emit(a + frac * (b - a))

    def set_data(self, window: tuple[float, float] | None, rows: list[tuple[str, str, dict]]) -> None:
        self.window, self.rows = window, rows
        self._resize()
        self.update()

    def _lanes(self) -> list[tuple[str, str, str, dict]]:
        """(behaviour, lane title, kind, strip) per lane; kind "software", "person" or "error"."""
        out = []
        for name, _, strip in self.rows:
            out.append((name, name, "error" if strip.get("error") else "software", strip))
            if strip.get("person") is not None:
                out.append((name, "you", "person", strip))
        return out

    def _resize(self) -> None:
        lanes = self._lanes()
        h = len(lanes) * (self.LANE_H + self.GAP) + max(len(self.rows) - 1, 0) * self.BLOCK_GAP + self.AXIS_H + 6
        self.setFixedHeight(max(h, 40))

    def _x(self, t: float) -> float:
        a, b = self.window or (0.0, 1.0)
        w = max(self.width() - self.TITLE_W - 8, 1)
        return self.TITLE_W + (min(max(t, a), b) - a) / max(b - a, 1e-9) * w

    def paintEvent(self, event: QPaintEvent) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        th = theme.current()
        colours = {n: c for n, c, _ in self.rows}
        right = self.width() - 8
        y = 2.0
        previous = None
        if not self.rows or self.window is None:
            p.setPen(QColor(th.muted))
            p.drawText(QRectF(0, 0, self.width(), self.height()), int(Qt.AlignmentFlag.AlignCenter),
                       "No behaviours found on this video yet.")
            p.end()
            return
        for name, title, kind, strip in self._lanes():
            if previous is not None and previous != name:
                y += self.BLOCK_GAP
            previous = name
            rect = QRectF(self.TITLE_W, y, right - self.TITLE_W, self.LANE_H)
            p.setPen(QColor(th.text if kind != "person" else th.muted))
            p.drawText(QRectF(0, y - 3, self.TITLE_W - 8, self.LANE_H + 6),
                       int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter),
                       p.fontMetrics().elidedText(title, Qt.TextElideMode.ElideRight, self.TITLE_W - 10))
            if kind == "error":
                waiting = strip["error"] == "not trained yet"
                p.setPen(QColor(th.muted if waiting else th.error_text))
                p.drawText(rect, int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
                           "Not trained yet" if waiting else f"Could not be found: {strip['error']}")
                y += self.LANE_H + self.GAP
                continue
            bg = QColor(th.text)
            bg.setAlpha(22)
            colour = QColor(colours[name])
            if kind == "person":
                stretch = strip.get("stretch")
                if stretch:  # the scored stretch: a light band; outside it nothing was scored
                    band = QColor(th.text)
                    band.setAlpha(45)
                    p.fillRect(QRectF(self._x(stretch[0]), y, self._x(stretch[1]) - self._x(stretch[0]), self.LANE_H),
                               band)
                pen = QPen(QColor(th.border))
                p.setPen(pen)
                p.drawRect(rect)
                bouts = strip.get("person") or []
                colour.setAlpha(200)
            else:
                p.fillRect(rect, bg)
                bouts = strip.get("software") or []
            for a, b in bouts:
                x0, x1 = self._x(a), self._x(b)
                p.fillRect(QRectF(x0, y + (3 if kind == "person" else 0), max(x1 - x0, 1.5),
                                  self.LANE_H - (6 if kind == "person" else 0)), colour)
            y += self.LANE_H + self.GAP
        # time axis
        a, b = self.window
        p.setPen(QColor(th.muted))
        p.drawLine(QPointF(self.TITLE_W, y + 2), QPointF(right, y + 2))
        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            t = a + frac * (b - a)
            x = self._x(t)
            p.drawLine(QPointF(x, y + 2), QPointF(x, y + 5))
            align = (Qt.AlignmentFlag.AlignLeft if frac == 0 else Qt.AlignmentFlag.AlignRight if frac == 1
                     else Qt.AlignmentFlag.AlignHCenter)
            box = QRectF(x - (0 if frac == 0 else 60 if frac == 1 else 30), y + 4, 60, self.AXIS_H)
            p.drawText(box, int(align | Qt.AlignmentFlag.AlignTop), clock(t))
        if self.position is not None and a <= self.position <= b:
            p.setPen(QPen(QColor(th.accent), 2))
            x = self._x(self.position)
            p.drawLine(QPointF(x, 0), QPointF(x, y + 2))
        p.end()


class BehavioursWindow(QWidget):
    """The study's behaviours: what is found, adding and teaching, and each video's results."""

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
        self.ask = self._ask  # replaced in tests: (question) -> bool
        self.choose_open = self._choose_open  # replaced in tests: () -> path or ""
        self.choose_save = self._choose_save  # replaced in tests: (suggested name) -> path or ""

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        head = QWidget()
        head.setObjectName("pageBody")
        hl = QVBoxLayout(head)
        hl.setContentsMargins(24, 18, 24, 6)
        hl.setSpacing(4)
        hl.addWidget(label("Behaviours", "pageTitle"))
        hl.addWidget(label(INTRO, "pageIntro"))
        outer.addWidget(head)

        columns = QHBoxLayout()
        columns.setContentsMargins(24, 8, 24, 18)
        columns.setSpacing(14)
        outer.addLayout(columns, 1)

        # ---- left: the behaviours and adding them
        self.left = QWidget()
        self.left.setObjectName("pageBody")
        self.left_layout = QVBoxLayout(self.left)
        self.left_layout.setContentsMargins(0, 0, 6, 0)
        self.left_layout.setSpacing(12)
        listed, ll = card()
        ll.addWidget(label("Behaviours in this study", "sectionTitle"))
        self.empty_words = label("None yet: add a rule or teach a behaviour below.", "muted")
        ll.addWidget(self.empty_words)
        self.rows_box = QVBoxLayout()
        self.rows_box.setSpacing(10)
        ll.addLayout(self.rows_box)
        ll.addWidget(label(STANDING_LEGEND, "muted"))
        self.left_layout.addWidget(listed)
        self.left_layout.addWidget(self._add_card())
        self.left_layout.addStretch(1)
        columns.addWidget(self._scroll(self.left), 5)

        # ---- right: the videos
        self.right = QWidget()
        self.right.setObjectName("pageBody")
        rl = QVBoxLayout(self.right)
        rl.setContentsMargins(0, 0, 6, 0)
        rl.setSpacing(12)
        videos, vl = card()
        top = QHBoxLayout()
        top.addWidget(label("Videos", "sectionTitle"), 1)
        self.find_button = QPushButton("Find on all videos")
        self.find_button.setObjectName("primary")
        self.find_button.setToolTip("Find every behaviour on every finished video (about a second per video)")
        self.find_button.clicked.connect(self.find_all)
        top.addWidget(self.find_button)
        self.save_button = QPushButton("Save the tables")
        self.save_button.setToolTip("Write the behaviours (and patterns, if found) as tables in the results folder; "
                                    "Export results on the Results step writes them too")
        self.save_button.clicked.connect(self.save_files)
        top.addWidget(self.save_button)
        vl.addLayout(top)
        self.video_list = QListWidget()
        self.video_list.currentRowChanged.connect(lambda _: self.show_video())
        vl.addWidget(self.video_list)
        busy_row = QHBoxLayout()
        self.busy_bar = QProgressBar()
        self.busy_bar.setRange(0, 0)
        self.busy_bar.setFixedWidth(120)
        self.busy_bar.setVisible(False)
        busy_row.addWidget(self.busy_bar)
        self.status = label("", "muted")
        busy_row.addWidget(self.status, 1)
        vl.addLayout(busy_row)
        rl.addWidget(videos)

        this, tl = card()
        self.video_title = label("", "sectionTitle")
        tl.addWidget(self.video_title)
        tl.addWidget(label("Coloured blocks are the bouts the software found; where you scored by hand, your bouts "
                           "are on the line beneath (“you”), and the shaded part is the stretch you scored.", "muted"))
        from .behaviour_player import BehaviourPlayer

        self.player = BehaviourPlayer(self.session)
        tl.addWidget(self.player)
        self._player_key: str | None = None
        self.strips = BehaviourStrips()
        self.strips.seek.connect(self.player.seek_time)
        self.player.moved.connect(self.strips.set_position)
        tl.addWidget(self.strips)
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
        tl.addWidget(self.table)
        tl.addWidget(label("Measures over the analysis window. “Animal seen” is the share of the window in which "
                           "the animal was found: a behaviour cannot be seen while the animal is lost.", "muted"))
        self.comparison_title = label("Compared with your scoring", "sectionTitle")
        tl.addWidget(self.comparison_title)
        self.comparison = label("", "")
        self.comparison.setTextFormat(Qt.TextFormat.RichText)
        tl.addWidget(self.comparison)
        self.kappa_words = label("Kappa measures agreement moment by moment beyond what chance would give: 1 is "
                                 "perfect, 0 no better than chance; two careful people usually reach 0.6 to 0.8.",
                                 "muted")
        tl.addWidget(self.kappa_words)
        rl.addWidget(this)

        score, sl = card()
        sl.addWidget(label("Score behaviours by hand", "sectionTitle"))
        sl.addWidget(label(SCORING_WORDS, "muted"))
        row = QHBoxLayout()
        self.score_button = QPushButton("Score behaviours by hand…")
        self.score_button.clicked.connect(lambda: self.score_video())
        row.addWidget(self.score_button)
        row.addStretch(1)
        sl.addLayout(row)
        self.score_words = label("", "muted")
        sl.addWidget(self.score_words)
        rl.addWidget(score)
        rl.addWidget(self._discovery_card())
        rl.addStretch(1)
        columns.addWidget(self._scroll(self.right), 7)

        session.changed.connect(self._session_changed)
        self.refresh()

    # ------------------------------------------------------------------ building
    @staticmethod
    def _scroll(widget: QWidget) -> QScrollArea:
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setFrameShape(QFrame.Shape.NoFrame)
        area.setWidget(widget)
        return area

    def _add_card(self) -> QWidget:
        box, al = card()
        al.addWidget(label("Add a behaviour", "sectionTitle"))
        self.pose_hint = label(self.session.behaviour_pose_hint(), "muted")
        self.pose_hint.setVisible(bool(self.pose_hint.text()))
        al.addWidget(self.pose_hint)
        al.addWidget(label("A rule, ready to use without training", "sectionTitle"))
        self.rules_box = QVBoxLayout()
        self.rules_box.setSpacing(10)
        al.addLayout(self.rules_box)

        al.addSpacing(6)
        al.addWidget(label("A classifier someone shared", "sectionTitle"))
        al.addWidget(label("A behaviour taught in Vole and saved as a file (.vole-classifier.json).", "muted"))
        row = QHBoxLayout()
        self.open_button = QPushButton("Open a classifier file…")
        self.open_button.clicked.connect(self.open_classifier)
        row.addWidget(self.open_button)
        row.addStretch(1)
        al.addLayout(row)

        al.addSpacing(6)
        al.addWidget(label("Teach a new behaviour", "sectionTitle"))
        al.addWidget(label("Name it, score it by hand on at least two videos, then train. The key is the one you "
                           "press to score it (a letter or digit; one is chosen if you leave it empty).", "muted"))
        row = QHBoxLayout()
        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("Name, for example sniffing")
        self.key_edit = QLineEdit()
        self.key_edit.setPlaceholderText("Key")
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
        train.setToolTip(f"Learn {name} from your scoring on {n} videos; one video at a time is kept aside to check it")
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
        lay.addWidget(label(CLASSIFIER_WORDS, "muted"))

    # ------------------------------------------------------------------ showing
    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if (event.type() in (QEvent.Type.StyleChange, QEvent.Type.PaletteChange) and hasattr(self, "rows_box")
                and theme.current().name != self._theme_shown):
            self._show_behaviours()  # the colours written into the rows follow the theme

    def _session_changed(self, what: str) -> None:
        if what in ("behaviours", "results", "measures", "manual", "fit", "assay"):
            self.refresh()

    def closeEvent(self, event) -> None:  # noqa: ANN001
        self.player.shutdown()
        for c in self.examples.clips:
            c.stop()
        super().closeEvent(event)

    def refresh(self) -> None:
        problem = self.session.behaviours_problem()
        self.find_button.setEnabled(problem is None and not self.busy and bool(self.session.behaviours.sources))
        self.save_button.setEnabled(not self.busy and (bool(self.session.behaviours.results)
                                                       or getattr(self.session, "discovery", None) is not None))
        keys = self.session.behaviour_subjects()
        current = self.current_key()
        self.video_list.blockSignals(True)
        self.video_list.clear()
        for key, name in keys:
            item = QListWidgetItem(name)
            item.setData(Qt.ItemDataRole.UserRole, key)
            self.video_list.addItem(item)
        rows = [k for k, _ in keys]
        self.video_list.setCurrentRow(rows.index(current) if current in rows else (0 if rows else -1))
        self.video_list.blockSignals(False)
        row_h = self.video_list.sizeHintForRow(0) if rows else 20
        self.video_list.setFixedHeight(min(max(len(rows), 2), 6) * row_h + 8)
        self._show_behaviours()
        self.show_video()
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
            title = label(f"<b>{info.behaviour.capitalize()}</b>", "", wrap=False)
            title.setTextFormat(Qt.TextFormat.RichText)
            head.addWidget(title)
            head.addWidget(self._dot(STANDING_COLOURS[info.standing], STANDING_WORDS[info.standing]))
            head.addStretch(1)
            add = QPushButton("Added" if info.rule_id in have else "Add")
            add.setEnabled(info.rule_id not in have and info.behaviour not in names)
            add.clicked.connect(lambda _=False, r=info.rule_id: self.add_rule(r))
            head.addWidget(add)
            lay.addLayout(head)
            lay.addWidget(label(f"Looks for: {info.words}.", ""))
            lay.addWidget(label(f"How it did: {info.checked}.", "muted"))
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

    def show_video(self) -> None:
        s = self.session
        key = self.current_key()
        names = s.behaviours.behaviours()
        colours = behaviour_colours(names)
        self.score_button.setEnabled(bool(names) and key is not None and not self.busy)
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
            return
        self.video_title.setText(f"On {dict(s.behaviour_subjects()).get(key, Path(key).name)}")
        if key != self._player_key:
            self._player_key = key
            self.player.open(key)
        else:
            self.player.set_behaviours()
            self.player._show_check()
        result = s.behaviour_result(key)
        strips = s.behaviour_strips(key)
        found = [n for n in names if n in result]
        self.strips.set_data(s.behaviour_window(key) if found or any(strips[n]["person"] for n in names) else None,
                             [(n, colours[n], strips[n]) for n in names if n in result or strips[n]["person"]])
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
        if not found and names and not self.busy:
            self.status.setText("Press “Find on all videos” to find the behaviours.")
        elif found and not self.busy and not self.status.text().startswith(("Found", "Training", "Trained")):
            self.status.setText("")

    def _set_busy(self, what: str) -> None:
        self.busy = what
        self.busy_bar.setVisible(bool(what))
        if what:
            self.status.setText(what)
        self.find_button.setEnabled(not what and self.session.behaviours_problem() is None
                                    and bool(self.session.behaviours.sources))
        self.score_button.setEnabled(not what and bool(self.session.behaviours.sources))
        if hasattr(self, "discover_button"):
            self.discover_button.setEnabled(not what and self.session.behaviours_problem() is None)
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
        """Write the behaviour and pattern tables into the results folder and say where."""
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
    def _discovery_card(self) -> QWidget:
        from PySide6.QtWidgets import QSpinBox

        box, dl = card()
        dl.addWidget(label("Discover patterns (exploratory)", "sectionTitle"))
        self.discovery_words = label(self.session.discovery_words(), "muted")
        dl.addWidget(self.discovery_words)
        row = QHBoxLayout()
        row.addWidget(label("Patterns", ""))
        self.n_patterns = QSpinBox()
        self.n_patterns.setRange(4, 40)
        self.n_patterns.setValue(20)
        row.addWidget(self.n_patterns)
        self.discover_button = QPushButton("Find patterns on all videos")
        self.discover_button.clicked.connect(self.discover)
        row.addWidget(self.discover_button)
        row.addStretch(1)
        dl.addLayout(row)
        self.patterns_view = QTableWidget(0, 5)
        self.patterns_view.setHorizontalHeaderLabels(["Pattern", "% of time", "Typical bout (s)", "Came back",
                                                      "Looks like"])
        self.patterns_view.verticalHeader().setVisible(False)
        self.patterns_view.horizontalHeader().setStretchLastSection(True)
        self.patterns_view.setMinimumHeight(220)
        self.patterns_view.setVisible(False)
        dl.addWidget(self.patterns_view)
        self.groups_words = label("", "muted")
        dl.addWidget(self.groups_words)
        from .behaviour_player import PatternExamples

        self.examples = PatternExamples(self.session)
        self.examples.watch.connect(self.watch)
        self.examples.setVisible(False)
        dl.addWidget(self.examples)
        return box

    def watch(self, subject: str, t: float) -> None:
        """Show a moment of a recording in the player (from a pattern's example clip)."""
        for row in range(self.video_list.count()):
            if self.video_list.item(row).data(Qt.ItemDataRole.UserRole) == subject:
                self.video_list.setCurrentRow(row)
                break
        self.player.seek_time(t)

    def _show_discovery(self) -> None:
        s = self.session
        self.discovery_words.setText(s.discovery_words())
        rows = s.discovery_table()
        self.patterns_view.setVisible(bool(rows))
        self.patterns_view.setRowCount(len(rows))
        for r, row in enumerate(rows):
            cells = [str(row["pattern"]), f"{100 * row['share']:.1f}",
                     number(row["median_bout_s"], 2), "yes" if row["stable"] else "no", row["looks_like"]]
            for c, text in enumerate(cells):
                self.patterns_view.setItem(r, c, QTableWidgetItem(text))
        self.groups_words.setText(s.discovery_comparison_words())
        self.examples.refresh()

    def discover(self) -> None:
        if self.busy:
            return
        self._set_busy("Finding patterns: fitted five times from different starts (a minute or more)…")
        n = self.n_patterns.value()

        def done(_result: object) -> None:
            self._set_busy("")
            self.session.discovery_done()
            self._show_discovery()
            self.status.setText("Patterns found: read the stable ones, with their share of time and typical bout.")

        def failed(e: BaseException, _tb: str) -> None:
            self._set_busy("")
            self.status.setText(f"Patterns could not be found: {e}")

        run_in_thread(lambda: self.session.run_discovery(n), done, failed)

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
        from PySide6.QtWidgets import QCheckBox, QDialog, QDialogButtonBox, QVBoxLayout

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
