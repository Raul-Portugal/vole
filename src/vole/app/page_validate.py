"""Step 7: the two-minute check. The user clicks the animal on about 30 frames of their own video,
shown without any mark of the tracking, and sees how far the tracking was from their clicks."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from PySide6.QtCore import QRectF, Qt, QTimer
from PySide6.QtGui import QBrush, QImage, QKeyEvent, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QHeaderView,
    QPushButton,
    QScrollArea,
    QSlider,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from . import theme
from .assays import arm_letters, group_sequences
from .page_arena import VideoChooser
from .session import Session, VideoResult, format_duration
from .threads import FrameDecoder
from .widgets import (
    FrameView,
    Page,
    ZoneLanes,
    card,
    draw_animal,
    draw_arena,
    draw_corrected,
    draw_cross,
    label,
    polygon,
    qcolor,
    zone_colour,
    zone_group,
    zone_legend,
)

ZONE_WORDS = {"open": "open arm", "closed": "closed arm", "centre": "centre", "wall": "near the walls",
              "light": "light compartment", "dark": "dark compartment",
              "left": "left compartment", "right": "right compartment"}  # by zone group
T_ZONE_WORDS = {"left": "left arm", "right": "right arm", "start": "start arm", "centre": "junction"}
Y_ZONE_WORDS = {"arm_a": "arm A", "arm_b": "arm B", "arm_c": "arm C", "centre": "centre"}
STATE_WORDS = {"good": "found", "doubtful": "worth a look", "not_found": "not found", "not_analysed": "not found",
               "corrected": "found", "interpolated": "found"}
VIEW_MARGIN_PX = 24  # picture pixels around the maze in the check view


def zone_words(arena, zone: str | None) -> str:  # noqa: ANN001
    if zone is None:
        return {"water_maze": "outside the pool", "barnes_maze": "off the table"}.get(
            getattr(arena, "kind", ""), "outside the maze")
    if getattr(arena, "kind", "") == "y_maze":  # the arms are told apart
        return Y_ZONE_WORDS.get(zone, zone.replace("_", " "))
    if getattr(arena, "kind", "") == "zero_maze":
        return {"open": "open quarter", "closed": "closed quarter"}.get(zone_group(arena, zone), zone)
    if getattr(arena, "kind", "") == "t_maze":
        return T_ZONE_WORDS.get(zone_group(arena, zone), zone)
    if getattr(arena, "kind", "") in ("water_maze", "barnes_maze"):  # a quadrant; both adjacent ones read the same
        return {"target": "target quadrant", "adjacent": "adjacent quadrant",
                "opposite": "opposite quadrant"}.get(zone_group(arena, zone), zone.replace("_", " "))
    return ZONE_WORDS.get(zone_group(arena, zone), zone.replace("_", " "))


def place_words(arena, lab: str | None) -> str:  # noqa: ANN001
    """Words for a place as the hand scoring and the comparison name it: a zone group (``open``) or,
    in a Y-maze, an arm (``arm_a``)."""
    if lab is None:
        return "no zone yet"
    kind = getattr(arena, "kind", "")
    if kind == "y_maze":
        return Y_ZONE_WORDS.get(lab, lab.replace("_", " "))
    if kind == "zero_maze":
        return {"open": "open quarter", "closed": "closed quarter"}.get(lab, lab)
    if kind == "t_maze":
        return T_ZONE_WORDS.get(lab, lab)
    if kind in ("water_maze", "barnes_maze"):
        return {"target": "target quadrant", "adjacent": "adjacent quadrant",
                "opposite": "opposite quadrant"}.get(lab, lab.replace("_", " "))
    return ZONE_WORDS.get(lab, lab.replace("_", " "))


def zones_of(arena, lab: str | None) -> list[str]:  # noqa: ANN001
    """The arena's zones that make up a place as the comparison names it."""
    if lab is None:
        return []
    if getattr(arena, "kind", "") == "y_maze" and lab in arena.zones:
        return [lab]
    members = [z for z in arena.groups.get(lab, []) if z in arena.zones]
    return members or ([lab] if lab in arena.zones else [])


EXPLORE_COLOURS = {"object_1": "#E69F00", "object_2": "#0072B2", "cup_left": "#E69F00", "cup_right": "#0072B2",
                   "all_holes": "#009E73", "not_exploring": "#8A9099"}
EXPLORE_WORDS = {"object_1": "object 1", "object_2": "object 2", "cup_left": "the left cup",
                 "cup_right": "the right cup", "all_holes": "nose in a hole", "not_exploring": "not exploring"}


def exploration_words(comparison: dict[str, Any]) -> str:
    """The hand scoring of exploration against the software's, in plain sentences (seconds per object
    by each, how often they agree, kappa)."""
    import math

    t0, t1 = comparison["window_s"]
    share, kappa = comparison["agreement_share"], comparison["kappa"]
    if math.isnan(share):
        return "Nothing was scored by hand in the analysis window."
    text = (f"Over the {t1 - t0:.0f} s you scored, you and the software agreed on what the nose was "
            f"exploring {100 * share:.1f}% of the time")
    text += f" (Cohen's kappa {kappa:.2f})." if not math.isnan(kappa) else "."
    for lab, v in comparison["labels"].items():
        name = EXPLORE_WORDS.get(lab, lab.replace("_", " "))
        text += f" {name[:1].upper() + name[1:]}: you {v['manual_s']:.1f} s, software {v['automatic_s']:.1f} s."
    return text


# "Next difference" skips shorter ones: a person presses as the animal crosses a line, the software
# changes zone once the animal is far enough in by the zone rule.
MIN_DIFFERENCE_S = 1.0
WATCH_SPEEDS = (0.5, 1.0, 2.0, 4.0)


class ValidatePage(Page):
    def __init__(self, session: Session) -> None:
        super().__init__("Validate", "Check the tracking against your own eyes. Click the middle of the "
                                     "animal's body on each picture; it takes about two minutes.", scroll=False)
        self.session = session
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.key: str | None = None
        self._tracks = None  # the tracker's tracks of the video on show (a new run replaces them)
        self.decoder: FrameDecoder | None = None
        self.frames: list = []  # the CheckFrames of the video on show
        self.pos = 0  # which of them is on show during the check
        self.mode = "check"  # or "result"
        self.shown_frame: int | None = None  # the video frame whose picture is on show
        self._wanted: int | None = None
        self.selected: dict[str, Any] | None = None  # the row of the result table on show
        self.table_rows: list[dict[str, Any]] = []

        row = QHBoxLayout()
        row.setSpacing(16)
        left = QVBoxLayout()
        left.setSpacing(8)
        self.view = FrameView()
        self.view.overlays.append(self._draw_overlay)
        self.view.picked.connect(self.click)
        left.addWidget(self.view, 1)
        self.view_words = label("", "muted")
        left.addWidget(self.view_words)
        self.player = QWidget()
        controls = QHBoxLayout(self.player)
        controls.setContentsMargins(0, 0, 0, 0)
        self.play_button = QPushButton("Play")
        self.play_button.setFixedWidth(80)
        self.play_button.setToolTip("Play or pause (Space)")
        self.play_button.clicked.connect(self.toggle_play)
        self.speed_button = QPushButton("1×")
        self.speed_button.setFixedWidth(48)
        self.speed_button.setToolTip("Playing speed")
        self.speed_button.clicked.connect(self.next_speed)
        self.step_back = QPushButton("◀")
        self.step_fwd = QPushButton("▶")
        for b, n in ((self.step_back, -1), (self.step_fwd, 1)):
            b.setFixedWidth(38)
            b.setToolTip("Previous frame (Left)" if n < 0 else "Next frame (Right)")
            b.clicked.connect(lambda _=False, k=n: self.step(k))
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.valueChanged.connect(self.watch_frame)
        self.time_label = label("", "muted", wrap=False)
        self.time_label.setMinimumWidth(130)
        for w in (self.play_button, self.speed_button, self.step_back, self.step_fwd):
            controls.addWidget(w)
        controls.addWidget(self.slider, 1)
        controls.addWidget(self.time_label)
        left.addWidget(self.player)
        self.lanes = ZoneLanes()
        self.lanes.seek.connect(self.watch_time)
        left.addWidget(self.lanes)
        self.legend_holder = QWidget()
        self.legend_box = QVBoxLayout(self.legend_holder)
        self.legend_box.setContentsMargins(0, 0, 0, 0)
        left.addWidget(self.legend_holder)
        self.timeline = None  # the ZoneTimeline on show while watching
        self.speed = 1.0
        self.playing = False
        self._play_t0 = self._play_wall0 = 0.0
        self._timer = QTimer(self)
        self._timer.setInterval(15)
        self._timer.timeout.connect(self._tick)
        self._back_to = "check"  # the mode to go back to after watching
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Time", "Apart", "Your zone", "Tracked zone", "Tracking said"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setShowGrid(False)
        self.table.setMinimumHeight(150)
        self.table.setMaximumHeight(230)
        th = self.table.horizontalHeader()
        th.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        for c in range(5):
            th.setSectionResizeMode(c, QHeaderView.ResizeMode.Stretch if c == 4 else
                                    QHeaderView.ResizeMode.ResizeToContents)
        self.table.itemSelectionChanged.connect(self._row_selected)
        left.addWidget(self.table)
        row.addLayout(left, 1)

        side_inner = QWidget()
        side = QVBoxLayout(side_inner)
        side.setContentsMargins(0, 0, 6, 0)
        side.setSpacing(12)
        vids, vl = card(margins=14)
        vl.addWidget(label("Video", "sectionTitle"))
        self.chooser = VideoChooser()
        self.chooser.combo.currentIndexChanged.connect(lambda _: self._open())
        vl.addWidget(self.chooser)
        side.addWidget(vids)

        self.panels = QStackedWidget()
        self.panels.addWidget(self._check_panel())
        self.panels.addWidget(self._result_panel())
        self.panels.addWidget(self._watch_panel())
        side.addWidget(self.panels)
        side.addWidget(self._watch_card())
        side.addWidget(self._score_panel())
        side.addWidget(self._explore_panel())
        side.addStretch(1)
        self.side_scroll = scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(side_inner)
        scroll.setFixedWidth(340)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        row.addWidget(scroll)
        self.body_layout.addLayout(row, 1)

        self.status = label("", "muted")
        self.bar.addWidget(self.status, 1)
        self.next_button = QPushButton("Continue")
        self.next_button.setObjectName("primary")
        self.bar.addWidget(self.next_button)
        session.changed.connect(self._session_changed)
        self._set_mode("check")

    def _check_panel(self) -> QWidget:
        box, cl = card(margins=14)
        cl.addWidget(label("Where is the animal?", "sectionTitle"))
        self.progress = label("", "", wrap=False)
        self.progress.setObjectName("bigNumber")
        cl.addWidget(self.progress)
        cl.addWidget(label("Click the middle of the animal's body, not the head or the tail. The tracking "
                           "is hidden on purpose, so that it cannot sway you.", "muted"))
        self.no_animal_button = QPushButton("No animal in view   (N)")
        self.no_animal_button.setToolTip("No animal can be seen on this picture (key N)")
        self.no_animal_button.clicked.connect(self.no_animal)
        self.cannot_tell_button = QPushButton("Can't tell   (S)")
        self.cannot_tell_button.setToolTip("You cannot judge this picture; it is left out (key S)")
        self.cannot_tell_button.clicked.connect(self.cannot_tell)
        self.back_button = QPushButton("Back   (Backspace)")
        self.back_button.setToolTip("Go back to the previous picture to change your answer (key Backspace)")
        self.back_button.clicked.connect(self.back)
        for b in (self.no_animal_button, self.cannot_tell_button, self.back_button):
            cl.addWidget(b)
        self.answer_words = label("", "muted")
        cl.addWidget(self.answer_words)
        return box

    def _watch_card(self) -> QWidget:
        box, wl = card(margins=14)
        self.watch_box = box
        wl.addWidget(label("Look through the whole video", "sectionTitle"))
        wl.addWidget(label("Play the video with the tracking drawn on it and the zone the software puts "
                           "the animal in, by the rule you chose, on every frame.", "muted"))
        self.watch_button = QPushButton("Watch the whole video")
        self.watch_button.clicked.connect(self.watch)
        wl.addWidget(self.watch_button)
        return box

    def _watch_panel(self) -> QWidget:
        box, wl = card(margins=14)
        wl.addWidget(label("Where the animal is", "sectionTitle"))
        self.where_words = label("", "")
        self.where_words.setObjectName("bigNumber")
        wl.addWidget(self.where_words)
        self.where_detail = label("", "muted")
        wl.addWidget(self.where_detail)
        self.diff_box = QWidget()
        dl = QVBoxLayout(self.diff_box)
        dl.setContentsMargins(0, 6, 0, 0)
        dl.setSpacing(6)
        dl.addWidget(label("You and the software", "sectionTitle"))
        self.diff_words = label("", "")
        dl.addWidget(self.diff_words)
        nav = QHBoxLayout()
        self.prev_diff = QPushButton("‹ Previous")
        self.next_diff = QPushButton("Next ›")
        self.prev_diff.setToolTip("Go to the previous stretch where you and the software disagree (key P)")
        self.next_diff.setToolTip("Go to the next stretch where you and the software disagree (key D)")
        self.prev_diff.clicked.connect(lambda: self.jump_difference(-1))
        self.next_diff.clicked.connect(lambda: self.jump_difference(1))
        nav.addWidget(self.prev_diff)
        nav.addWidget(self.next_diff)
        dl.addLayout(nav)
        dl.addWidget(label(f"Next and Previous skip differences shorter than {MIN_DIFFERENCE_S:.0f} s. Those are "
                           "expected where the animal crosses a line: you press as it crosses, the software "
                           "changes zone once the animal is far enough in by the zone rule.", "muted"))
        wl.addWidget(self.diff_box)
        self.watch_note = label("", "muted")
        wl.addWidget(self.watch_note)
        self.leave_watch_button = QPushButton("Back to the check")
        self.leave_watch_button.clicked.connect(self.leave_watch)
        wl.addWidget(self.leave_watch_button)
        wl.addStretch(1)  # the panels share one height; keep this one's words together at the top
        return box

    def _score_panel(self) -> QWidget:
        box, sl = card(margins=14)
        sl.addWidget(label("Compare with your own scoring", "sectionTitle"))
        sl.addWidget(label("Optional. Score where the animal is by hand while the video plays, and see "
                           "how closely the software agrees with you.", "muted"))
        self.score_button = QPushButton("Score this video by hand")
        self.score_button.clicked.connect(self.score_by_hand)
        sl.addWidget(self.score_button)
        self.score_words = label("", "")
        self.score_words.setVisible(False)
        sl.addWidget(self.score_words)
        self.score_forget_button = QPushButton("Forget my scoring")
        self.score_forget_button.clicked.connect(lambda: self.set_score(None))
        self.score_forget_button.setVisible(False)
        sl.addWidget(self.score_forget_button)
        return box

    def score_by_hand(self) -> None:
        """Open the scoring window for the video on show; keep the scoring if the user finishes."""
        from PySide6.QtWidgets import QDialog

        from .score_by_hand import ScoreByHandDialog

        r = self._result()
        entry = self.session.video(self.key) if self.key else None
        if r is None or entry is None or r.analysis is None:
            return
        dialog = ScoreByHandDialog(entry.path, entry.index, tuple(r.analysis.result.window_s),
                                   scheme=self.session.scoring_scheme(), parent=self,
                                   colours=theme.zone_colours_for(self.session.arena(self.key)))
        if dialog.exec() == QDialog.DialogCode.Accepted and dialog.layer is not None:
            self.set_score(dialog.layer)
        self.setFocus()

    def set_score(self, layer) -> None:  # noqa: ANN001
        if self.key is not None:
            self.session.set_manual_score(self.key, layer)

    def _show_score(self) -> None:
        from vole.scoring import comparison_words, sequence_words

        r = self._result()
        c = r.score_comparison if r is not None else None
        self.score_words.setVisible(c is not None)
        self.score_forget_button.setVisible(r is not None and r.manual_score is not None)
        self.score_button.setText("Score this video again" if r is not None and r.manual_score is not None
                                  else "Score this video by hand")
        if c is not None:
            text = arm_letters(comparison_words(c, self.session.zone_words()))
            if r.sequence_comparison is not None:
                text += " " + group_sequences(sequence_words(r.sequence_comparison))
            self.score_words.setText(text)

    # ------------------------------------------------------------------ exploration by hand
    def _explore_panel(self) -> QWidget:
        box, el = card(margins=14)
        self.explore_box = box
        el.addWidget(label("Check the exploration by hand", "sectionTitle"))
        self.explore_intro = label("", "muted")
        el.addWidget(self.explore_intro)
        self.explore_button = QPushButton("Score the exploration by hand")
        self.explore_button.clicked.connect(self.score_exploration)
        el.addWidget(self.explore_button)
        self.explore_words = label("", "")
        self.explore_words.setVisible(False)
        el.addWidget(self.explore_words)
        self.explore_forget_button = QPushButton("Forget this scoring")
        self.explore_forget_button.clicked.connect(lambda: self.set_exploration(None))
        self.explore_forget_button.setVisible(False)
        el.addWidget(self.explore_forget_button)
        box.setVisible(False)
        return box

    def _explore_intro_text(self) -> str:
        kind = self.session.arena_kind
        keys = ", ".join(f"{b.key} for {EXPLORE_WORDS.get(b.label, b.label)}"
                         for b in self.session.exploration_scheme().behaviours[:-1])
        er = self.session.definition().exploration_rule
        d = f"{er.distance_cm:g}" if er is not None else "2"  # the test's own rule, as the measures use it
        if kind == "three_chamber":
            rule = f"The software counts the nose within {d} cm of a cup."
        elif kind == "hole_board":
            rule = "The software counts the nose over a hole."
        else:
            rule = (f"The software counts the animal as exploring an object when its nose is within {d} cm of the "
                    "object, its head points at the object and it is not on top of it.")
        return (f"Optional. Play a stretch of the video and press a key when the nose starts exploring ({keys}; "
                "X when it explores nothing); a key holds until you press another. A few minutes is enough. "
                + rule)

    def score_exploration(self) -> None:
        """Open the scoring window with the exploration keys; keep the scoring if the user finishes."""
        from PySide6.QtWidgets import QDialog

        from .score_by_hand import ScoreByHandDialog

        r = self._result()
        entry = self.session.video(self.key) if self.key else None
        if r is None or entry is None or r.analysis is None or not self.session.explores():
            return
        self.dialog = dialog = ScoreByHandDialog(
            entry.path, entry.index, tuple(r.analysis.result.window_s), scheme=self.session.exploration_scheme(),
            parent=self, colours=EXPLORE_COLOURS, question="What is the nose exploring?",
            intro="Play the video and press a key when the animal's nose starts exploring something, and X "
                  "when it stops. Your scoring is then compared with the software's.",
            prompt="Press a key to say what the nose is exploring")
        if dialog.exec() == QDialog.DialogCode.Accepted and dialog.layer is not None:
            self.set_exploration(dialog.layer)
        self.setFocus()

    def set_exploration(self, layer) -> None:  # noqa: ANN001
        if self.key is not None:
            self.session.set_explore_score(self.key, layer)

    def _show_explore(self) -> None:
        shown = self.session.explores()
        self.explore_box.setVisible(shown)
        if not shown:
            return
        self.explore_intro.setText(self._explore_intro_text())
        r = self._result()
        scored = r is not None and r.explore_score is not None
        c = self.session.exploration_comparison(self.key) if scored and self.key else None
        self.explore_words.setVisible(scored)
        self.explore_forget_button.setVisible(scored)
        self.explore_button.setText("Score again" if scored else "Score the exploration by hand")
        if scored:
            self.explore_words.setText(exploration_words(c) if c is not None else
                                       "Your scoring does not cover the analysis window.")

    def _result_panel(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(12)
        box, rl = card(margins=14)
        rl.addWidget(label("How close the tracking was", "sectionTitle"))
        self.result_words = label("", "")
        rl.addWidget(self.result_words)
        self.calm = label("Nothing stood out on these frames.", "muted")
        rl.addWidget(self.calm)
        from vole.validation import LIMITS

        rl.addWidget(label(LIMITS, "muted"))
        lay.addWidget(box)
        self.warnings_box = QWidget()
        self.warnings_layout = QVBoxLayout(self.warnings_box)
        self.warnings_layout.setContentsMargins(0, 0, 0, 0)
        self.warnings_layout.setSpacing(8)
        lay.addWidget(self.warnings_box)
        again, al = card(margins=14)
        al.addWidget(label("Pick a row of the table to see that picture with both marks: your mark as a "
                           "white cross, the tracking's body centre and outline in blue-green.", "muted"))
        self.again_button = QPushButton("Check again")
        self.again_button.setToolTip("Throw away your answers for this video and start the check again")
        self.again_button.clicked.connect(self.check_again)
        self.next_video_button = QPushButton("Check the next video")
        self.next_video_button.clicked.connect(self.next_video)
        al.addWidget(self.again_button)
        al.addWidget(self.next_video_button)
        lay.addWidget(again)
        return w

    # ------------------------------------------------------------------ opening
    def refresh(self) -> None:
        self._fill_chooser()
        r = self._result()
        stale = (r is not None and r.validation is None and self.key is not None
                 and self.session.check_frames(self.key) != self.frames)  # the test's start was moved
        if self.chooser.key() != self.key or (r is not None and r.tracks is not self._tracks) or stale:
            self._open()
        self._show_score()
        self._show_explore()
        self._update_bar()
        self.setFocus()

    def _fill_chooser(self) -> None:
        self.chooser.set_items([(v.key, v.name + ("  ✓" if r.validation is not None else ""))
                                for v, r in self.session.done_results()])

    def _session_changed(self, what: str) -> None:
        if what in ("validation", "results", "measures"):
            self._fill_chooser()
            self._update_bar()
        if what in ("manual", "measures", "results"):
            self._show_score()
            self._show_explore()
            if self.mode == "watch":
                self._refresh_timeline()
                self.view.update()

    def _result(self) -> VideoResult | None:
        return self.session.results.get(self.key) if self.key else None

    def _open(self) -> None:
        """Open the video picked in the chooser; while watching, go on watching the new one."""
        was_watching = self.mode == "watch"
        if was_watching:
            self._set_mode("check")
        self._open_video()
        if was_watching and self.key == self.chooser.key():
            self.watch()

    def _open_video(self) -> None:
        key = self.chooser.key()
        entry = self.session.video(key) if key else None
        r = self.session.results.get(key) if key else None
        if entry is None or r is None or r.tracks is None or r.analysis is None:
            return
        self.key, self._tracks = key, r.tracks
        if self.decoder is not None:
            self.decoder.stop()
        self.decoder = FrameDecoder(entry.path, entry.index, self)
        self.decoder.frame_ready.connect(self._show_frame)
        self.decoder.start()
        self.shown_frame = self._wanted = None
        self.view.set_image(None)
        arena = self.session.arena(self.key)
        if arena is not None:
            pts = np.concatenate(list(arena.zones.values()))
            (x0, y0) = np.maximum(pts.min(axis=0) - VIEW_MARGIN_PX, 0)
            (x1, y1) = np.minimum(pts.max(axis=0) + VIEW_MARGIN_PX, (entry.index.width, entry.index.height))
            self.view.set_view(QRectF(x0, y0, x1 - x0, y1 - y0))
        self.frames = self.session.check_frames(key)
        if r.validation is not None:
            self.show_result()
        else:
            unanswered = [i for i, f in enumerate(self.frames) if f.frame not in r.answers]
            self.pos = unanswered[0] if unanswered else len(self.frames)
            if self.pos >= len(self.frames) and self.frames:
                self.finish()
            else:
                self._set_mode("check")
                self._show_check_frame()

    def _set_mode(self, mode: str) -> None:
        if mode != "watch":
            self.pause()
        self.mode = mode
        self.panels.setCurrentIndex({"check": 0, "result": 1, "watch": 2}[mode])
        self.table.setVisible(mode == "result")
        watching = mode == "watch"
        self.player.setVisible(watching)
        self.lanes.setVisible(watching)
        self.legend_holder.setVisible(watching)
        self.watch_box.setVisible(not watching)
        self.view.set_picking(mode == "check")
        self.selected = None
        if mode != "result":
            self.view_words.setText("")

    # ------------------------------------------------------------------ the whole video
    def watch(self) -> None:
        """Show the whole video with the tracking and the software's zone on every frame, and,
        if the video was scored by hand, where the person and the software differ."""
        r = self._result()
        if r is None or r.analysis is None or self.key is None:
            return
        if self.mode != "watch":
            self._back_to = self.mode
        self._set_mode("watch")
        self.leave_watch_button.setText("Back to the check" if self._back_to == "check" else "Back to the result")
        while self.legend_box.count():
            item = self.legend_box.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        arena = self.session.arena(self.key)
        if arena is not None and arena.kind in theme.LEGENDS:
            self.legend_box.addWidget(zone_legend(arena.kind))
        elif arena is not None and arena.kind == "custom":  # a built test: its own zones in its own colours
            self.legend_box.addWidget(zone_legend("custom", arena.zone_names))
        index = self._index()
        self.slider.blockSignals(True)
        self.slider.setRange(0, index.n_frames - 1 if index is not None else 0)
        self.slider.blockSignals(False)
        self._refresh_timeline()
        self.watch_frame(self._frame_of(r.analysis.result.window_s[0]))
        self.setFocus()

    def _refresh_timeline(self) -> None:
        self.timeline = self.session.zone_timeline(self.key) if self.key else None
        self.lanes.set_timeline(self.timeline, colours=theme.zone_colours_for(self.session.arena(self.key)))
        tl = self.timeline
        scored = tl is not None and tl.hand is not None
        self.diff_box.setVisible(scored)
        if scored:
            every = tl.differences()
            long = tl.differences(MIN_DIFFERENCE_S)
            if tl.scored_s is None:
                self.diff_words.setText("Your scoring does not cover the analysis window.")
            elif not every:
                self.diff_words.setText("You agree on every frame you scored.")
            else:
                secs = sum(d["stop_s"] - d["start_s"] for d in every)
                n = len(every)
                self.diff_words.setText(
                    f"You disagree in {n} stretch{'es' if n != 1 else ''}, {secs:.1f} s in all; {len(long)} "
                    f"of them last {MIN_DIFFERENCE_S:.0f} s or more. They are red on the bottom strip.")
            self.prev_diff.setEnabled(bool(long))
            self.next_diff.setEnabled(bool(long))
            self.watch_note.setText("Under the video: the software's zone on the top strip, your scoring in "
                                    "the middle. Paler where the animal was not found; the shaded ends lie "
                                    "outside the analysis window.")
        else:
            self.watch_note.setText("If you mean to score this video by hand, do it before looking through it "
                                    "here, so that the software's zones cannot sway you. Under the video: the "
                                    "software's zone over time, paler where the animal was not found; the "
                                    "shaded ends lie outside the analysis window.")
        self._update_watch_words()

    def leave_watch(self) -> None:
        self.pause()
        r = self._result()
        if self._back_to == "result" and r is not None and r.validation is not None:
            self.show_result()
        else:
            self._set_mode("check")
            if self.pos >= len(self.frames) and self.frames:
                self.finish()
            else:
                self._show_check_frame()
        self.setFocus()

    def _index(self):  # noqa: ANN202
        entry = self.session.video(self.key) if self.key else None
        return entry.index if entry else None

    def _frame_of(self, t: float) -> int:
        index = self._index()
        return index.frame_at_time(t) if index is not None else 0

    def watch_frame(self, frame: int) -> None:
        index = self._index()
        if self.mode != "watch" or index is None:
            return
        frame = min(max(int(frame), 0), index.n_frames - 1)
        if frame != self._wanted:
            self._request(frame)

    def watch_time(self, t: float) -> None:
        self.watch_frame(self._frame_of(t))

    def step(self, n: int) -> None:
        self.pause()
        base = self._wanted if self._wanted is not None else 0
        self.watch_frame(base + n)

    def toggle_play(self) -> None:
        if self.playing:
            self.pause()
        else:
            self.play()

    def play(self) -> None:
        index = self._index()
        if index is None or self.mode != "watch":
            return
        self.playing = True
        self._play_t0 = float(index.time_s[self._wanted or 0])
        self._play_wall0 = time.monotonic()
        self.play_button.setText("Pause")
        self._timer.start()

    def pause(self) -> None:
        self.playing = False
        self._timer.stop()
        self.play_button.setText("Play")

    def next_speed(self) -> None:
        i = WATCH_SPEEDS.index(self.speed) if self.speed in WATCH_SPEEDS else 1
        self.speed = WATCH_SPEEDS[(i + 1) % len(WATCH_SPEEDS)]
        self.speed_button.setText(f"{self.speed:g}×")
        if self.playing:
            self.play()  # restart the clock at the new speed from the frame on show

    def _tick(self) -> None:
        index = self._index()
        if index is None:
            self.pause()
            return
        t = self._play_t0 + (time.monotonic() - self._play_wall0) * self.speed
        if t >= float(index.time_s[-1]):
            self.watch_frame(index.n_frames - 1)
            self.pause()
            return
        self.watch_frame(index.frame_at_time(t))

    def jump_difference(self, direction: int) -> None:
        """Go to the start of the next (or previous) stretch, at least MIN_DIFFERENCE_S long, where the
        hand scoring and the software disagree."""
        tl = self.timeline
        if tl is None or self.mode != "watch":
            return
        self.pause()
        frames = [d["frame"] for d in tl.differences(MIN_DIFFERENCE_S)]
        here = self._wanted if self._wanted is not None else -1
        pick = [f for f in frames if f > here] if direction > 0 else [f for f in frames if f < here]
        if not pick:
            self.status.setText("No more differences after this point." if direction > 0 else
                                "No differences before this point.")
            return
        self.watch_frame(pick[0] if direction > 0 else pick[-1])

    def _update_watch_words(self) -> None:
        tl, arena, frame = self.timeline, self.session.arena(self.key), self.shown_frame
        if self.mode != "watch" or tl is None or frame is None or arena is None:
            return
        index = self._index()
        if index is not None:
            t = float(index.time_s[frame])
            self.time_label.setText(f"{format_duration(t)} / {format_duration(index.timing().duration_s)}")
            self.lanes.set_position(t)
        row = tl.row_at(frame)
        if row is None:
            self.where_words.setText("—")
            self.where_detail.setText("This frame was not analysed.")
            self.view_words.setText("")
            return
        soft = tl.software[row]
        inside = tl.window_s[0] <= tl.time_s[row] < tl.window_s[1]
        words = place_words(arena, soft)
        self.where_words.setText(words[:1].upper() + words[1:] if soft is not None else "—")
        bits = []
        if not tl.found[row]:
            bits.append("The animal was not found on this frame; the software keeps the zone it was last seen in.")
        if not inside:
            bits.append("Outside the analysis window: this moment does not count.")
        self.where_detail.setText(" ".join(bits) if bits else "The software's zone, by the zone rule you chose.")
        words = f"Software: {place_words(arena, soft)}"
        if tl.hand is not None:
            hand = tl.hand[row]
            if tl.scored_s is not None and tl.scored_s[0] <= tl.time_s[row] < tl.scored_s[1]:
                words += f"   ·   You: {place_words(arena, hand)}"
                words += "   ·   different" if hand != soft else "   ·   the same"
            else:
                words += "   ·   You: not scored here"
        self.view_words.setText(words)

    def _request(self, frame: int) -> None:
        self._wanted = frame
        if self.decoder is not None:
            self.decoder.request(frame)
        self.view.update()

    def _show_frame(self, frame: int, image: QImage) -> None:
        if frame != self._wanted and self.mode != "watch":
            return  # an older request (while watching, any frame on its way is shown)
        self.shown_frame = frame
        self.view.set_image(image)
        if self.mode == "watch":
            self.slider.blockSignals(True)
            self.slider.setValue(frame)
            self.slider.blockSignals(False)
            self._update_watch_words()

    def _update_bar(self) -> None:
        done = self.session.done_results()
        n, checked = len(done), self.session.checked_videos()
        self.status.setText(f"{checked} of {n} video{'s' if n != 1 else ''} checked")
        if n and checked == n:
            self.next_button.setText("Continue")
        elif checked == 0:
            self.next_button.setText("Continue without checking")
        else:
            self.next_button.setText("Continue without checking the rest")
        unchecked = [v for v, r in done if r.validation is None and v.key != self.key]
        self.next_video_button.setVisible(bool(unchecked))

    # ------------------------------------------------------------------ the check
    def current_frame(self):  # noqa: ANN201
        return self.frames[self.pos] if 0 <= self.pos < len(self.frames) else None

    def _show_check_frame(self) -> None:
        f = self.current_frame()
        if f is None:
            return
        self.progress.setText(f"Picture {self.pos + 1} of {len(self.frames)}")
        self.back_button.setEnabled(self.pos > 0)
        r = self._result()
        earlier = r.answers.get(f.frame) if r is not None else None
        if earlier is None:
            self.answer_words.setText("")
        else:
            from vole.validation import CANNOT_TELL, NO_ANIMAL

            said = {NO_ANIMAL: "no animal in view", CANNOT_TELL: "can't tell"}.get(earlier.verdict)
            self.answer_words.setText(f"Your earlier answer: {said}. Answer again to change it." if said else
                                      "Your earlier mark is the small cross. Click again to change it.")
        self._request(f.frame)

    def _answer(self, verdict: str, x: float | None = None, y: float | None = None) -> None:
        from vole.validation import Answer

        f = self.current_frame()
        if self.mode != "check" or f is None or self.key is None:
            return
        if self.shown_frame != f.frame:
            return  # the picture is not on screen yet: an answer now would be a guess
        self.session.set_answer(self.key, Answer(f.frame, f.reason, verdict, x, y))
        self.pos += 1
        if self.pos >= len(self.frames):
            self.finish()
        else:
            self._show_check_frame()

    def click(self, x: float, y: float) -> None:
        from vole.validation import POSITION

        self._answer(POSITION, x, y)

    def no_animal(self) -> None:
        from vole.validation import NO_ANIMAL

        self._answer(NO_ANIMAL)

    def cannot_tell(self) -> None:
        from vole.validation import CANNOT_TELL

        self._answer(CANNOT_TELL)

    def back(self) -> None:
        if self.mode != "check" or self.pos <= 0:
            return
        self.pos -= 1
        self._show_check_frame()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if self.mode == "check" and event.key() == Qt.Key.Key_N:
            self.no_animal()
        elif self.mode == "check" and event.key() == Qt.Key.Key_S:
            self.cannot_tell()
        elif self.mode == "check" and event.key() == Qt.Key.Key_Backspace:
            self.back()
        elif self.mode == "watch" and event.key() == Qt.Key.Key_Space:
            self.toggle_play()
        elif self.mode == "watch" and event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            self.step(-1 if event.key() == Qt.Key.Key_Left else 1)
        elif self.mode == "watch" and event.key() in (Qt.Key.Key_D, Qt.Key.Key_P):
            self.jump_difference(1 if event.key() == Qt.Key.Key_D else -1)
        else:
            super().keyPressEvent(event)

    def finish(self) -> None:
        if self.key is None:
            return
        self.session.finish_check(self.key)
        self.show_result()

    def check_again(self) -> None:
        if self.key is None:
            return
        self.session.restart_check(self.key)
        self.frames = self.session.check_frames(self.key)
        self.pos = 0
        self._set_mode("check")
        self._show_check_frame()
        self.setFocus()

    def next_video(self) -> None:
        done = self.session.done_results()
        keys = [v.key for v, _ in done]
        start = keys.index(self.key) if self.key in keys else -1
        for k in keys[start + 1:] + keys[:start + 1]:
            if self.session.results[k].validation is None:
                self.chooser.combo.setCurrentIndex(self.chooser.combo.findData(k))
                self.setFocus()
                return

    # ------------------------------------------------------------------ the result
    def show_result(self) -> None:
        from vole.validation import words

        r = self._result()
        if r is None or r.validation is None:
            return
        self._set_mode("result")
        summary = r.validation
        self.result_words.setText(words(summary))
        while self.warnings_layout.count():
            item = self.warnings_layout.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        attention = summary.get("attention") or []
        for sentence in attention:
            self.warnings_layout.addWidget(label(sentence, "warning"))
        self.calm.setVisible(not attention)
        self._fill_table(summary)
        self._update_bar()
        if self.table.rowCount():
            self.table.selectRow(0)

    def _fill_table(self, summary: dict[str, Any]) -> None:
        from vole.validation import CANNOT_TELL, NO_ANIMAL

        arena = self.session.arena(self.key)
        scale = summary.get("px_per_cm")
        unit = "cm" if scale else "pixels"
        self.table.setHorizontalHeaderItem(1, QTableWidgetItem(f"Apart ({unit})"))
        rows = sorted(summary["frames"], key=lambda f: -(f["error_px"] if f["error_px"] is not None else -1.0))
        self.table_rows = rows
        self.table.setRowCount(len(rows))
        for i, f in enumerate(rows):
            if f["error_px"] is None:
                distance = ""
            else:
                distance = f"{f['error_px'] / scale:.2f}" if scale else f"{f['error_px']:.1f}"
            if f["verdict"] == NO_ANIMAL:
                yours = "no animal"
            elif f["verdict"] == CANNOT_TELL:
                yours = "can't tell"
            else:
                yours = zone_words(arena, f["zone_clicked"])
            tracked = zone_words(arena, f["zone_tracked"]) if f["tracked_x"] is not None else "no position"
            said = STATE_WORDS.get(f["state"] or "", "not found")
            t = f["time_s"]
            cells = [format_duration(t) if t is not None else "", distance, yours, tracked, said]
            for c, text in enumerate(cells):
                item = QTableWidgetItem(text)
                if c in (0, 1):
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.table.setItem(i, c, item)
        self.table.resizeRowsToContents()

    def _row_selected(self) -> None:
        rows = {i.row() for i in self.table.selectedIndexes()}
        if self.mode != "result" or not rows:
            return
        f = self.table_rows[min(rows)]
        self.selected = f
        bits = []
        if f["error_px"] is not None:
            scale = self._result().validation.get("px_per_cm") if self._result() else None
            bits.append(f"{f['error_px'] / scale:.2f} cm apart" if scale else f"{f['error_px']:.1f} pixels apart")
        t = f["time_s"]
        when = f"At {format_duration(t)}" if t is not None else "This picture"
        self.view_words.setText(f"{when}: your mark and the tracking are {bits[0]}." if bits else
                                f"{when}: {self._no_distance_words(f)}")
        self._request(int(f["frame"]))

    @staticmethod
    def _no_distance_words(f: dict[str, Any]) -> str:
        from vole.validation import CANNOT_TELL, NO_ANIMAL

        if f["verdict"] == NO_ANIMAL:
            return ("you saw no animal; the tracking found one." if f["tracked_x"] is not None else
                    "you saw no animal, and the tracking found none.")
        if f["verdict"] == CANNOT_TELL:
            return "you could not tell; this picture is left out."
        return "you marked the animal; the tracking did not find it."

    # ------------------------------------------------------------------ drawing
    def _draw_overlay(self, p: QPainter, s: float) -> None:
        r = self._result()
        if r is not None and self.mode == "watch" and self.shown_frame is not None:
            self._draw_watch_overlay(p, s, r)
            return
        if r is None or self.shown_frame is None or self.shown_frame != self._wanted:
            return
        if self.mode == "check":
            f = self.current_frame()
            a = r.answers.get(f.frame) if f is not None else None
            if a is not None and a.x is not None and a.frame == self.shown_frame:
                draw_cross(p, s, a.x, a.y, size=5.0)  # the earlier answer, to be redone
            return
        f = self.selected
        if f is None or int(f["frame"]) != self.shown_frame:
            return
        arena = self.session.arena(self.key)
        if arena is not None:
            draw_arena(p, arena, s, fill_alpha=0)
        tr = r.tracks
        row = int(np.searchsorted(tr.frame, self.shown_frame))
        if row < tr.n_frames and tr.frame[row] == self.shown_frame and tr.found(0)[row]:
            draw_animal(p, s, tr.outlines.get(row, 0), tr.point("body_centre")[row], tr.point("nose")[row])
        if f["x"] is not None:
            draw_cross(p, s, f["x"], f["y"])

    def _draw_watch_overlay(self, p: QPainter, s: float, r: VideoResult) -> None:
        """The zones, the one the software puts the animal in filled, and the animal as the measures
        see it (corrections included)."""
        from vole.tracks import FrameState

        arena = self.session.arena(self.key)
        tl = self.timeline
        if arena is None:
            return
        draw_arena(p, arena, s, fill_alpha=0)
        row = tl.row_at(self.shown_frame) if tl is not None else None
        if row is None:
            return
        for name in zones_of(arena, tl.software[row]):
            colour = zone_colour(arena, name)
            p.setPen(QPen(qcolor(colour, 255), 3.0 / s))
            p.setBrush(QBrush(qcolor(colour, 90)))
            p.drawPolygon(polygon(arena.zones[name]))
        tr = r.shown_tracks
        if tr is None or row >= tr.n_frames or not tr.found(0)[row]:
            return
        state = int(tr.state[row, 0])
        centre = tr.point("body_centre")[row]
        if state in (FrameState.CORRECTED, FrameState.INTERPOLATED):
            draw_corrected(p, s, centre, filled=state == FrameState.CORRECTED)
        else:
            draw_animal(p, s, tr.outlines.get(row, 0), centre, tr.point("nose")[row])

    def shutdown(self) -> None:
        self.pause()
        if self.decoder is not None:
            self.decoder.stop()
        self.decoder = None
        self.key = self._tracks = None
