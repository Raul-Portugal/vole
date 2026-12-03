"""Step 6: confirm when each test starts and look over the tracking."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from PySide6.QtCore import QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QImage, QKeyEvent, QKeySequence, QPainter, QPalette
from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSlider,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .page_arena import VideoChooser
from .page_social import ContactsCard, draw_animals, worst_state
from .session import Session, VideoResult, format_duration
from .stretches import MIN_DIFFERENCE_S, WATCH_SPEEDS
from .threads import FrameDecoder
from .widgets import (
    FrameView,
    Page,
    Timeline,
    ZoneLanes,
    card,
    draw_animal,
    draw_arena,
    draw_corrected,
    draw_points,
    label,
    points_legend,
    pose_point_names,
    state_legend,
    zone_legend,
)

READY_TEXT = "Every fix you make on the right can be undone."

CORRECTION_LIST_HEIGHT = 84  # a few lines; the list scrolls inside itself

NOT_FOUND_LIMIT = 0.05  # warn when the animal is missing from more than this share of the window


def window_quality(r: VideoResult) -> tuple[float, float]:
    """Share of the analysis window (by time, from timestamps) where the animal was not found,
    and where it was found but doubtful."""
    from vole.measures import frame_durations
    from vole.tracks import FrameState

    tracks, analysis = r.shown_tracks, r.analysis
    if tracks is None or analysis is None or tracks.n_frames == 0:
        return float("nan"), float("nan")
    t0, t1 = analysis.result.window_s
    inside = (tracks.time_s >= t0) & (tracks.time_s < t1)
    dt = frame_durations(tracks.time_s)
    total = float(dt[inside].sum())
    if total <= 0:
        return float("nan"), float("nan")
    state = tracks.state[:, 0]
    missing = float(dt[inside & (state == FrameState.NOT_FOUND)].sum()) / total
    result = analysis.result
    if result.definition.zone_rule.hidden_zone and "unknown_time" in result.values:
        # a covered compartment: time out of sight there is accounted for; only the rest is missing
        missing = float(result.values["unknown_time"]) / total
    doubtful = float(dt[inside & (state == FrameState.DOUBTFUL)].sum()) / total
    return missing, doubtful


def not_found_warning(missing: float) -> str:
    if not np.isfinite(missing) or missing <= NOT_FOUND_LIMIT:
        return ""
    return (f"The animal was not found in {missing * 100:.1f}% of the analysis window. Do not use the "
            "results for this video until the tracking has been checked: look at the red stretches "
            "of the timeline.")


def social_quality_words(r: VideoResult) -> str:
    """Animals sharing an arena: the share of the analysis window in which each was found."""
    animals = (r.analysis.record.get("animals") or []) if r.analysis is not None else []
    parts = []
    for a in animals:
        share = (a.get("quality") or {}).get("found_share")
        if share is not None:
            parts.append(f"{a['name']} {100 * share:.1f}%")
    return ("Found in the analysis window: " + ", ".join(parts) + ".") if parts else ""


def track_comparison_words(c: dict | None) -> str:
    """The tracking against the user's hand marks, in plain words (centimetres where the scale
    is known, pixels otherwise). Empty when there is no comparison."""
    if not c:
        return ""
    n = int(c.get("n_marks", 0))
    marked = f"You marked the animal on {n} frame{'s' if n != 1 else ''}."
    missing = int(c.get("n_tracker_missing", 0))
    compared = int(c.get("n_compared", 0))
    if compared == 0 or c.get("median_px") is None:
        return (marked + " The tracking had no position on any of them, so there is nothing to compare."
                if n else "You marked no frame where the animal could be seen.")
    scale = c.get("px_per_cm")
    if scale and np.isfinite(scale) and scale > 0:
        def dist(px: float) -> str:
            return f"{px / scale:.1f} cm"
    else:
        def dist(px: float) -> str:
            return f"{px:.0f} px"
    text = (f"{marked} The tracking was {dist(c['median_px'])} from your marks at the median, "
            f"{dist(c['p95_px'])} at the 95th percentile and {dist(c['max_px'])} at most.")
    if missing:
        text += (f" On {missing} of those frames the tracking had no position." if missing != 1 else
                 " On 1 of those frames the tracking had no position.")
    return text


class ClickableLabel(QLabel):
    """A line of text that goes somewhere when clicked."""

    clicked = Signal()

    def __init__(self, text: str) -> None:
        super().__init__(text)
        self.setWordWrap(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setContentsMargins(2, 2, 2, 2)

    def click(self) -> None:
        self.clicked.emit()

    def mouseReleaseEvent(self, event) -> None:  # noqa: ANN001
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.position().toPoint()):
            self.clicked.emit()
        super().mouseReleaseEvent(event)


class ReviewPage(Page):
    def __init__(self, session: Session) -> None:
        super().__init__("Review", "Confirm when each test starts, and look over the tracking. Red and yellow "
                                   "marks on the timeline show where to look.", scroll=False)
        self.session = session
        self.key: str | None = None
        self._tracks = None  # the tracks on show (a new run replaces them)
        self.decoder: FrameDecoder | None = None
        self.start_decoder: FrameDecoder | None = None
        self.current = 0
        self._requested = -1
        self.playing = False
        self._play_until: float | None = None
        self._marked_sel: int | None = None
        self._play_t0 = 0.0
        self._play_wall0 = 0.0
        self._timer = QTimer(self)
        self._timer.setInterval(15)
        self._timer.timeout.connect(self._tick)
        self._remeasure = QTimer(self)
        self._remeasure.setSingleShot(True)
        self._remeasure.setInterval(350)
        self._remeasure.timeout.connect(self._apply_start)
        self._pending_start: float | None = None

        row = QHBoxLayout()
        row.setSpacing(16)
        left = QVBoxLayout()
        left.setSpacing(8)
        self.view = FrameView()
        self.view.overlays.append(self._draw_overlay)
        self.view.picked.connect(self.move_centre_to)
        self.stretch_start: int | None = None  # video frames of a marked stretch
        self.stretch_end: int | None = None
        self._zone_tl = None  # the zone strip's data (vole.scoring.ZoneTimeline) of the video on show
        self._difference_sel: int | None = None
        self.speed = 1.0
        left.addWidget(self.view, 1)
        controls = QHBoxLayout()
        self.play_button = QPushButton("Play")
        self.play_button.setFixedWidth(80)
        self.play_button.clicked.connect(self.toggle_play)
        self.back_button = QPushButton("◀")
        self.fwd_button = QPushButton("▶")
        for b, step in ((self.back_button, -1), (self.fwd_button, 1)):
            b.setFixedWidth(38)
            b.setToolTip("Previous frame" if step < 0 else "Next frame")
            b.clicked.connect(lambda _=False, s=step: self.step(s))
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.valueChanged.connect(self._slider_moved)
        self.time_label = label("", "muted", wrap=False)
        self.time_label.setMinimumWidth(150)
        self.speed_button = QPushButton("1×")
        self.speed_button.setFixedWidth(44)
        self.speed_button.setToolTip("Playing speed: 0.5, 1, 2 or 4 times")
        self.speed_button.clicked.connect(self.next_speed)
        controls.addWidget(self.play_button)
        controls.addWidget(self.speed_button)
        controls.addWidget(self.back_button)
        controls.addWidget(self.fwd_button)
        controls.addWidget(self.slider, 1)
        controls.addWidget(self.time_label)
        left.addLayout(controls)
        # where the software puts the animal on the frame on show (and the person, once scored by hand)
        self.where_line = label("", "", wrap=False)
        left.addWidget(self.where_line)
        # what is drawn on the picture
        shows = QHBoxLayout()
        shows.addWidget(label("Show:", "muted", wrap=False))
        self.show_outline = QCheckBox("Outline and centre")
        self.show_points = QCheckBox("Pose points")
        self.show_zones = QCheckBox("Zones")
        for b in (self.show_outline, self.show_points, self.show_zones):
            b.setChecked(True)
            b.toggled.connect(lambda _=False: self.view.update())
            shows.addWidget(b)
        shows.addStretch(1)
        left.addLayout(shows)
        self.points_key = QHBoxLayout()  # the colours of the pose points, on lines of their own under "Show:"
        self.points_key.setContentsMargins(0, 0, 0, 0)
        left.addLayout(self.points_key)
        self._points_for: tuple | None = None
        self.timeline = Timeline(title="Tracking")
        self.timeline.seek.connect(self.seek_time)
        left.addWidget(self.timeline)
        # where the software puts the animal over the whole video, by the test's zone rule (corrections
        # included): a correction that moves the animal into another zone shows here at once; right under
        # the tracking strip, on the same time axis, the legends below both
        self.lanes = ZoneLanes()
        self.lanes.seek.connect(self.seek_time)
        left.addWidget(self.lanes)
        left.addWidget(state_legend())
        self.zone_legend_box = QHBoxLayout()
        left.addLayout(self.zone_legend_box)
        self._legend_for: tuple | None = None
        self.prev_problem = QPushButton("‹ Previous")
        self.next_problem = QPushButton("Next ›")
        self.prev_problem.setToolTip("Go to the previous stretch where the animal was not found or worth a look")
        self.next_problem.setToolTip("Go to the next stretch where the animal was not found or worth a look")
        self.prev_problem.clicked.connect(lambda: self.jump_problem(-1))
        self.next_problem.clicked.connect(lambda: self.jump_problem(1))
        # a pose run: the moments the model was least sure of the nose or the tail base (vole.pose.doubt)
        self.prev_pose = QPushButton("‹ Previous")
        self.next_pose = QPushButton("Next ›")
        self.prev_pose.setToolTip("Go to the previous moment the pose model was least sure of")
        self.next_pose.setToolTip("Go to the next moment the pose model was least sure of")
        self.prev_pose.clicked.connect(lambda: self.jump_pose(-1))
        self.next_pose.clicked.connect(lambda: self.jump_pose(1))
        self._pose_moments: list = []
        self._pose_sel: int | None = None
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
        self.quality = label("", "muted")
        vl.addWidget(self.quality)
        self.labelled_button = QPushButton("Save a labelled video…")
        self.labelled_button.setToolTip("A copy of this video with the tracking, the pose points, the zones and any "
                                        "behaviours found drawn on it (MP4), for talks and colleagues")
        self.labelled_button.clicked.connect(lambda: self.save_labelled_video())
        vl.addWidget(self.labelled_button)
        side.addWidget(vids)
        self.warning = label("", "warning")
        self.warning.setVisible(False)
        side.addWidget(self.warning)
        # animals sharing an arena: the contacts after which the names may have been exchanged
        self.contacts = ContactsCard(session)
        self.contacts.go_to.connect(self._go_to_contact)
        self.contacts.play_span.connect(self._play_contact)
        self.contacts.span.connect(self._contact_span)
        self.contacts.said.connect(self.status_say)
        self.contacts.setVisible(False)
        side.addWidget(self.contacts)

        start, sl = card(margins=14)
        sl.addWidget(label("1. Is this when the test starts?", "sectionTitle"))
        self.start_view = FrameView()
        self.start_view.setMinimumSize(260, 130)
        self.start_view.setMaximumHeight(130)
        self.start_view.overlays.append(self._draw_start_overlay)
        sl.addWidget(self.start_view)
        self.start_words = label("", "muted")
        sl.addWidget(self.start_words)
        at = QHBoxLayout()
        at.setSpacing(4)
        at.addWidget(label("Start at", "", wrap=False))
        self.start_spin = QDoubleSpinBox()
        self.start_spin.setDecimals(2)
        self.start_spin.setSuffix(" s")
        self.start_spin.setKeyboardTracking(False)
        self.start_spin.valueChanged.connect(lambda v: self.set_start(v))
        at.addWidget(self.start_spin, 1)
        for text, kind, amount, tip in (("−1 s", "s", -1, "One second earlier"), ("−1", "f", -1, "One frame earlier"),
                                        ("+1", "f", 1, "One frame later"), ("+1 s", "s", 1, "One second later")):
            b = QPushButton(text)
            b.setStyleSheet("padding: 4px 6px;")
            b.setToolTip(tip)
            b.clicked.connect(lambda _=False, k=kind, a=amount: self.nudge_start(k, a))
            at.addWidget(b)
        sl.addLayout(at)
        use = QHBoxLayout()
        use.setSpacing(6)
        self.use_player = QPushButton("Start here")
        self.use_player.setToolTip("Start the test at the frame shown in the player")
        self.use_player.clicked.connect(lambda: self.set_start(self._time_of(self.current)))
        self.reset_start = QPushButton("Undo: the software's start")
        self.reset_start.setToolTip("Go back to the start the software found")
        self.reset_start.clicked.connect(self.restore_start)
        use.addWidget(self.use_player)
        use.addWidget(self.reset_start)
        sl.addLayout(use)
        self.window_words = label("", "muted")
        sl.addWidget(self.window_words)
        side.addWidget(start)

        look, ll = card(margins=14)
        ll.addWidget(label("2. Look at the marked moments", "sectionTitle"))
        self.marked_words = label("", "muted")
        ll.addWidget(self.marked_words)
        nav = QHBoxLayout()
        nav.addWidget(self.prev_problem)
        self.marked_counter = label("", "muted", wrap=False)
        nav.addWidget(self.marked_counter, 1, Qt.AlignmentFlag.AlignCenter)
        nav.addWidget(self.next_problem)
        ll.addLayout(nav)
        self.pose_words = label("", "muted")
        ll.addWidget(self.pose_words)
        pnav = QHBoxLayout()
        pnav.addWidget(self.prev_pose)
        self.pose_counter = label("", "muted", wrap=False)
        pnav.addWidget(self.pose_counter, 1, Qt.AlignmentFlag.AlignCenter)
        pnav.addWidget(self.next_pose)
        self._pose_nav = [self.pose_words, self.prev_pose, self.pose_counter, self.next_pose]
        for w in self._pose_nav:
            w.setVisible(False)
        ll.addLayout(pnav)
        side.addWidget(look)
        side.addWidget(self._fix_card())
        side.addWidget(self._differences_card())
        self.blind_note = label("If you mean to score this video by hand or do the check on the Validate step, do "
                                "it before watching here: once you have seen the tracking and the zones, your own "
                                "judgement is no longer blind to them.", "muted")
        side.addWidget(self.blind_note)
        self._update_fix_controls()
        side.addStretch(1)
        self.side_scroll = scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(side_inner)
        scroll.setFixedWidth(340)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        row.addWidget(scroll)
        self.body_layout.addLayout(row, 1)

        self.status = label(READY_TEXT, "muted")
        self.bar.addWidget(self.status, 1)
        self.next_button = QPushButton("Continue")
        self.next_button.setObjectName("primary")
        self.bar.addWidget(self.next_button)
        session.changed.connect(self._session_changed)

    def _fix_card(self) -> QWidget:
        box, outer = card(margins=14)
        self.fix_title = label("3. Fix a frame only if it is wrong", "sectionTitle")
        outer.addWidget(self.fix_title)
        self.fix_words = label("When the outline or the centre is in the wrong place on a frame, or the animal is "
                               "marked where there is none. Most videos need no fix.", "muted")
        outer.addWidget(self.fix_words)
        self.fix_toggle = QToolButton()
        self.fix_toggle.setText("Show the fixing tools")
        self.fix_toggle.setCheckable(True)
        self.fix_toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.fix_toggle.setArrowType(Qt.ArrowType.RightArrow)
        self.fix_toggle.setStyleSheet("QToolButton { border: none; padding: 2px 0; }")
        self.fix_toggle.toggled.connect(self._toggle_fix)
        outer.addWidget(self.fix_toggle)
        self.fix_body = QWidget()
        fl = QVBoxLayout(self.fix_body)
        fl.setContentsMargins(0, 0, 0, 0)
        fl.setSpacing(8)
        outer.addWidget(self.fix_body)
        self.fix_body.setVisible(False)
        self.social_fix_words = label("With several animals, the fixes are your answers to the contacts above. "
                                      "They are listed here, and each can be taken back.", "muted")
        self.social_fix_words.setVisible(False)
        fl.addWidget(self.social_fix_words)
        self.move_button = QPushButton("Move the body centre")
        self.move_button.setCheckable(True)
        self.move_button.setToolTip("While this is on, click the video to put the body centre of the frame "
                                    "on show there")
        self.move_button.toggled.connect(self.set_move_mode)
        fl.addWidget(self.move_button)
        move_words = label("Click the middle of the body, not the tail.", "muted")
        fl.addWidget(move_words)
        self.hide_button = QPushButton("Animal not visible on this frame")
        self.hide_button.setToolTip("Say that the animal cannot be seen on the frame on show; it gets no position")
        self.hide_button.clicked.connect(self.not_visible_here)
        fl.addWidget(self.hide_button)

        stretch_title = label("A stretch of frames", "", wrap=False)
        fl.addWidget(stretch_title)
        ends = QGridLayout()
        ends.setHorizontalSpacing(6)
        self.stretch_start_button = QPushButton("Start of a stretch here")
        self.stretch_end_button = QPushButton("End of a stretch here")
        self.stretch_start_button.clicked.connect(self.mark_stretch_start)
        self.stretch_end_button.clicked.connect(self.mark_stretch_end)
        ends.addWidget(self.stretch_start_button, 0, 0)
        ends.addWidget(self.stretch_end_button, 1, 0)
        fl.addLayout(ends)
        self.stretch_words = label("No stretch marked. Mark its first and last frame with the buttons above.",
                                   "muted")
        fl.addWidget(self.stretch_words)
        self.stretch_hide_button = QPushButton("Not visible in this stretch")
        self.stretch_hide_button.setToolTip("The animal cannot be seen on any frame of the stretch")
        self.stretch_hide_button.clicked.connect(self.not_visible_in_stretch)
        self.stretch_line_button = QPushButton("Straight line across this stretch")
        self.stretch_line_button.setToolTip("Fill in the body centre on a straight line between the first and "
                                            "the last frame of the stretch")
        self.stretch_line_button.clicked.connect(self.line_across_stretch)
        self.stretch_forget_button = QPushButton("Forget the stretch")
        self.stretch_forget_button.clicked.connect(self.forget_stretch)
        for b in (self.stretch_hide_button, self.stretch_line_button, self.stretch_forget_button):
            fl.addWidget(b)
        # the fixes of one animal's position: not offered when several animals share the arena
        self._position_fixes = [self.move_button, move_words, self.hide_button, stretch_title,
                                self.stretch_start_button, self.stretch_end_button, self.stretch_words,
                                self.stretch_hide_button, self.stretch_line_button, self.stretch_forget_button]

        fl.addSpacing(4)
        undo = QHBoxLayout()
        undo.setSpacing(6)
        self.undo_button = QPushButton("Undo")
        self.undo_button.setToolTip("Take back the last fix (Ctrl+Z)")
        self.undo_button.clicked.connect(self.undo)
        self.redo_button = QPushButton("Redo")
        self.redo_button.setToolTip("Make the last fix you took back again (Ctrl+Y)")
        self.redo_button.clicked.connect(self.redo)
        undo.addWidget(self.undo_button)
        undo.addWidget(self.redo_button)
        undo.addStretch(1)
        fl.addLayout(undo)
        self.corrections_words = label("No corrections", "muted")
        fl.addWidget(self.corrections_words)
        # the fixes one by one, oldest first, in a small box that scrolls inside itself
        self.corrections_scroll = QScrollArea()
        self.corrections_scroll.setWidgetResizable(True)
        self.corrections_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.corrections_scroll.setFixedHeight(CORRECTION_LIST_HEIGHT)
        self.corrections_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        holder = QWidget()
        holder.setBackgroundRole(QPalette.ColorRole.Base)  # the card's own colour, in either theme
        holder.setAutoFillBackground(True)
        self.corrections_scroll.viewport().setBackgroundRole(QPalette.ColorRole.Base)
        self.corrections_list = QVBoxLayout(holder)
        self.corrections_list.setContentsMargins(0, 0, 0, 0)
        self.corrections_list.setSpacing(2)
        self.corrections_scroll.setWidget(holder)
        self.correction_rows: list[tuple[QPushButton, QPushButton]] = []
        self.no_corrections_line = label("Nothing fixed yet.", "muted")
        fl.addWidget(self.corrections_scroll)
        self.clear_button = QPushButton("Take back all")
        self.clear_button.setToolTip("Take back every fix on this video (Redo brings them back one by one)")
        self.clear_button.clicked.connect(self.clear_all)
        fl.addWidget(self.clear_button)
        return box

    def _toggle_fix(self, on: bool) -> None:
        self.fix_body.setVisible(on)
        self.fix_toggle.setArrowType(Qt.ArrowType.DownArrow if on else Qt.ArrowType.RightArrow)
        self.fix_toggle.setText("Hide the fixing tools" if on else "Show the fixing tools")
        if not on:
            self.move_button.setChecked(False)

    def _differences_card(self) -> QWidget:
        """Once the video is scored by hand: where the person and the software disagree, one by one."""
        box, dl = card(margins=14)
        self.diff_card = box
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
        self.diff_counter = label("", "muted", wrap=False)
        nav.addWidget(self.diff_counter, 1, Qt.AlignmentFlag.AlignCenter)
        nav.addWidget(self.next_diff)
        dl.addLayout(nav)
        dl.addWidget(label(f"Next and Previous skip differences shorter than {MIN_DIFFERENCE_S:.0f} s: those are "
                           "expected where the animal crosses a line (you press as it crosses, the software "
                           "changes zone once the animal is far enough in by the zone rule).", "muted"))
        box.setVisible(False)
        return box

    # ------------------------------------------------------------------ opening
    def refresh(self) -> None:
        self._apply_mode()
        self.chooser.set_items([(v.key, v.name) for v, _ in self.session.done_results()])
        r = self._result()
        if self.chooser.key() != self.key or (r is not None and r.tracks is not self._tracks):
            self._open()
        else:
            self._refresh_tracks()
            self._show_result()

    def _apply_mode(self) -> None:
        """One animal, or several sharing the arena: the contacts card instead of the fixes of one position."""
        social = self.session.is_social
        self.contacts.setVisible(social)
        self.social_fix_words.setVisible(social)
        self.fix_title.setText("Your answers" if social else "3. Fix a frame only if it is wrong")
        self.fix_words.setVisible(not social)
        if social:
            self.fix_toggle.setChecked(True)  # the answers are the list itself
        for w in self._position_fixes:
            w.setVisible(not social)
        if social:
            self.move_button.setChecked(False)

    def status_say(self, text: str) -> None:
        self.status.setText(text)

    def _go_to_contact(self, frame: int) -> None:
        self.pause()
        self.seek_frame(frame)

    def _play_contact(self, start_s: float, stop_s: float) -> None:
        """Play a contact from a second before it to just after it, then stop where the names are judged."""
        from .stretches import CONTACT_TAIL_S, lead_in

        self.pause()
        t0 = lead_in(start_s)
        self.seek_time(t0)
        self.play(from_s=t0, until_s=stop_s + CONTACT_TAIL_S)

    def _contact_span(self, span) -> None:  # noqa: ANN001 - (start_s, stop_s) or None
        self.timeline.set_stretch(*(span if span is not None else (None, None)))

    def _session_changed(self, what: str) -> None:
        if self.key is None:
            return
        if what == "corrections":
            if self.session.is_social:
                self.contacts.rebuild(self.contacts.selected_index())
            self._refresh_tracks()
        elif what == "manual":
            self._update_fix_controls()
            self._show_zones()  # a scoring by hand adds its strips and the differences
        elif what == "measures":
            self._show_result()

    def _refresh_tracks(self) -> None:
        """The corrected tracks changed: redraw the timeline and the frame on show (same frame)."""
        r = self._result()
        tracks = r.shown_tracks if r is not None else None
        if tracks is None:
            return
        state = worst_state(tracks.state) if self.session.is_social else tracks.state[:, 0]
        self.timeline.set_data(tracks.time_s, state, r.analysis.result.window_s if r.analysis else None)
        self._show_zones()
        self._update_fix_controls()
        self._show_marked()
        self._show_pose_doubt()
        self._show_point_key(tracks)
        self.view.update()

    def _pose_names(self, tracks) -> list[str]:  # noqa: ANN001
        pose = "pose_model" in tracks.attrs or str(tracks.attrs.get("tracker", "")).startswith("import:")
        return pose_point_names(list(tracks.keypoints), pose)

    def _show_point_key(self, tracks) -> None:  # noqa: ANN001
        names = self._pose_names(tracks) if tracks is not None else []
        self.show_points.setVisible(bool(names))
        if tuple(names) == self._points_for:
            return
        self._points_for = tuple(names)
        while self.points_key.count():
            w = self.points_key.takeAt(0).widget()
            if w is not None:
                w.hide()  # at once, not when deleted
                w.deleteLater()
        if names:
            self.points_key.addWidget(points_legend(names))

    def _result(self) -> VideoResult | None:
        return self.session.results.get(self.key) if self.key else None

    def _open(self) -> None:
        key = self.chooser.key()
        entry = self.session.video(key) if key else None
        r = self.session.results.get(key) if key else None
        if entry is None or r is None or r.tracks is None:
            return
        if key == self.key and r.tracks is self._tracks:
            return
        self.pause()
        self.key, self._tracks = key, r.tracks
        for d in (self.decoder, self.start_decoder):
            if d is not None:
                d.stop()
        self.decoder = FrameDecoder(entry.path, entry.index, self)
        self.decoder.frame_ready.connect(self._show_frame)
        self.decoder.start()
        self.start_decoder = FrameDecoder(entry.path, entry.index, self)
        self.start_decoder.frame_ready.connect(lambda _i, img: self.start_view.set_image(img))
        self.start_decoder.start()
        n = entry.index.n_frames
        self.slider.blockSignals(True)
        self.slider.setRange(0, n - 1)
        self.slider.blockSignals(False)
        self.stretch_start = self.stretch_end = None
        self._show_stretch()
        self._refresh_tracks()
        self.start_spin.blockSignals(True)
        self.start_spin.setRange(0.0, float(entry.index.time_s[-1]))
        self.start_spin.blockSignals(False)
        arena = self.session.arena(self.key)
        if arena is not None:
            pts = np.concatenate(list(arena.zones.values()))
            (x0, y0), (x1, y1) = pts.min(axis=0) - 10, pts.max(axis=0) + 10
            self.start_view.set_view(QRectF(x0, y0, x1 - x0, y1 - y0))
        self._show_result()
        self.seek_frame(self._frame_of(r.analysis.result.window_s[0]) if r.analysis else 0)
        if self.session.is_social:  # opens on the first contact still to check, if any
            self.contacts.set_video(key)

    def _show_zones(self) -> None:
        """The zone strip: the software's zone over the whole video (and, once scored by hand, the
        person's and where they differ), drawn from the measures as they are now."""
        from . import theme

        timeline = self.session.zone_timeline(self.key) if self.key and not self.session.is_social else None
        self._zone_tl = timeline
        self._difference_sel = None
        self._show_differences()
        self._update_where()
        self.lanes.setVisible(timeline is not None)
        for k in range(self.zone_legend_box.count()):
            w = self.zone_legend_box.itemAt(k).widget()
            if w is not None:
                w.setVisible(timeline is not None)
        if timeline is not None:
            arena = self.session.arena(self.key)
            self.lanes.set_timeline(timeline, titles=("Zone", "You", "Differ"),
                                    colours=theme.zone_colours_for(arena))
            which = (arena.kind, tuple(arena.zone_names)) if arena is not None else None
            if which != self._legend_for:  # the key to the strip's colours
                while self.zone_legend_box.count():
                    w = self.zone_legend_box.takeAt(0).widget()
                    if w is not None:
                        w.deleteLater()
                if arena is not None:
                    self.zone_legend_box.addWidget(zone_legend(arena.kind) if arena.kind in theme.LEGENDS
                                                   else zone_legend("custom", arena.zone_names))
                self._legend_for = which

    def _show_result(self) -> None:
        r = self._result()
        if r is None or r.analysis is None:
            return
        self._show_zones()
        w0, w1 = r.analysis.result.window_s
        self.timeline.set_window((w0, w1))
        found = r.tracks.attrs.get("trial_start_s")
        if found is None:
            self.start_words.setText("The software could not find the start (the animal was never steadily "
                                     "in view). Set it by hand.")
        elif abs((r.start_s if r.start_s is not None else found) - found) < 1e-6:
            self.start_words.setText(f"Found at {format_duration(found)}: the first moment the animal is in "
                                     "the maze with no hand in view.")
        else:
            self.start_words.setText(f"Set by you. The software found {format_duration(found)}.")
        self.window_words.setText(f"The analysis covers {format_duration(w0)} to {format_duration(w1)}.")
        self.start_spin.blockSignals(True)
        self.start_spin.setValue(w0)
        self.start_spin.blockSignals(False)
        if self.start_decoder is not None:
            self.start_decoder.request(self._frame_of(w0))
        missing, doubtful = window_quality(r)
        if self.session.is_social:
            self.quality.setText(social_quality_words(r))
        elif np.isfinite(missing):
            self.quality.setText(f"Animal found in {100 * (1 - missing):.1f}% of the analysis window; "
                                 f"{100 * doubtful:.1f}% is worth a look.")
        warning = not_found_warning(missing)
        self.warning.setText(warning)
        self.warning.setVisible(bool(warning))
        self.start_view.update()

    # ------------------------------------------------------------------ time and frames
    def _index(self):  # noqa: ANN202
        entry = self.session.video(self.key) if self.key else None
        return entry.index if entry else None

    def _frame_of(self, t: float) -> int:
        index = self._index()
        return index.frame_at_time(t) if index is not None else 0

    def _time_of(self, frame: int) -> float:
        index = self._index()
        return float(index.time_s[frame]) if index is not None else 0.0

    def seek_frame(self, frame: int) -> None:
        index = self._index()
        if index is None or self.decoder is None:
            return
        frame = min(max(int(frame), 0), index.n_frames - 1)
        if frame != self._requested:
            self._requested = frame
            self.decoder.request(frame)

    def seek_time(self, t: float) -> None:
        self.seek_frame(self._frame_of(t))

    def step(self, n: int) -> None:
        self.pause()
        self.seek_frame(self.current + n)

    def _slider_moved(self, value: int) -> None:
        self.seek_frame(value)

    def _show_frame(self, frame: int, image: QImage) -> None:
        self.current = frame
        self.view.set_image(image)
        self.slider.blockSignals(True)
        self.slider.setValue(frame)
        self.slider.blockSignals(False)
        index = self._index()
        if index is not None:
            t = float(index.time_s[frame])
            self.time_label.setText(f"{format_duration(t)} / {format_duration(index.timing().duration_s)}")
            self.timeline.set_position(t)
            self.lanes.set_position(t)
        self._update_where()
        marked = getattr(self, "_marked", None)
        if marked is not None and len(marked) and getattr(self, "_marked_sel", None) is None:
            seen = int(np.sum(marked <= frame))
            self.marked_counter.setText(f"{seen} of {len(marked)}" if seen else f"– of {len(marked)}")

    # ------------------------------------------------------------------ playback
    def toggle_play(self) -> None:
        if self.playing:
            self.pause()
        else:
            self.play()

    def play(self, from_s: float | None = None, until_s: float | None = None) -> None:
        """Play from where the video is (or from ``from_s``), up to ``until_s`` if given."""
        if self._index() is None:
            return
        self.playing = True
        self._play_until = until_s
        self._play_t0 = self._time_of(self.current) if from_s is None else float(from_s)
        self._play_speed = self.speed
        self._play_wall0 = time.monotonic()
        self.play_button.setText("Pause")
        self._timer.start()

    def next_speed(self) -> None:
        speeds = WATCH_SPEEDS
        i = speeds.index(self.speed) if self.speed in speeds else 1
        self.speed = speeds[(i + 1) % len(speeds)]
        self.speed_button.setText(f"{self.speed:g}×")
        if self.playing:
            until = self._play_until
            self.pause()
            self.play(until_s=until)  # the clock starts again at the new speed from the frame on show

    def pause(self) -> None:
        self.playing = False
        self._play_until = None
        self._timer.stop()
        self.play_button.setText("Play")

    def _tick(self) -> None:
        index = self._index()
        if index is None:
            self.pause()
            return
        t = self._play_t0 + (time.monotonic() - self._play_wall0) * getattr(self, "_play_speed", 1.0)
        until = getattr(self, "_play_until", None)
        if until is not None and t >= until:
            self.seek_frame(index.frame_at_time(until))
            self.pause()
            return
        if t >= float(index.time_s[-1]):
            self.seek_frame(index.n_frames - 1)
            self.pause()
            return
        self.seek_frame(index.frame_at_time(t))

    def marked_stretches(self) -> list[tuple[int, int]]:
        """Every stretch where the animal was not found or worth a look, in the analysis window (outside it
        nothing is measured, so nothing needs looking at), as (first, last) video frame."""
        from vole.tracks import FrameState

        from .stretches import runs

        r = self._result()
        tracks = r.shown_tracks if r is not None else None
        if tracks is None:
            return []
        state = worst_state(tracks.state) if self.session.is_social else tracks.state[:, 0]
        bad = (state == FrameState.NOT_FOUND) | (state == FrameState.DOUBTFUL)
        if r.analysis is not None:
            w0, w1 = r.analysis.result.window_s
            bad &= (tracks.time_s >= w0) & (tracks.time_s <= w1)
        return [(int(tracks.frame[a]), int(tracks.frame[b])) for a, b in runs(bad)]

    def marked_starts(self) -> np.ndarray:
        """The first frame of every marked stretch (``marked_stretches``)."""
        return np.array([a for a, _ in self.marked_stretches()], np.int64)

    def _show_marked(self) -> None:
        frames = self.marked_starts()
        self._marked = frames
        self._marked_sel = None
        n = len(frames)
        if n == 0:
            self.marked_words.setText("Nothing marked in the analysis window: the animal was found on every frame "
                                      "and the software was sure of it.")
            self.marked_counter.setText("")
        else:
            self.marked_words.setText(f"{n} moment{'s' if n != 1 else ''} in the analysis window where the animal "
                                      "was not found or the software was unsure (red and yellow on the strip). "
                                      "Step through them; most are fine.")
            seen = int(np.sum(frames <= self.current))
            self.marked_counter.setText(f"{seen} of {n}" if seen else f"– of {n}")
        self.prev_problem.setEnabled(n > 0)
        self.next_problem.setEnabled(n > 0)

    def _show_pose_doubt(self) -> None:
        """A pose run: list the moments the model was least sure of the nose or the tail base, least sure first
        (a sample: the peaks say which moments are likeliest to be wrong, not how many are)."""
        from vole.pose.doubt import doubtful_moments, has_pose_doubt

        r = self._result()
        tracks = r.shown_tracks if r is not None else None
        on = tracks is not None and has_pose_doubt(tracks)
        for w in self._pose_nav:
            w.setVisible(on)
        self._pose_moments, self._pose_sel = [], None
        if not on:
            return
        window = r.analysis.result.window_s if r.analysis is not None else None
        self._pose_moments, total = doubtful_moments(tracks, n=20, window_s=window)
        n = len(self._pose_moments)
        if n == 0:
            self.pose_words.setText("Pose points: the model was sure of the nose and the tail base throughout "
                                    "the analysis window.")
        else:
            some = f"the {n} it was least sure of, least sure first" if total > n else "least sure first"
            self.pose_words.setText(f"Pose points: {total} moment{'s' if total != 1 else ''} where the model was "
                                    f"unsure of the nose or the tail base; {some}. Check that both are on the "
                                    "animal; most are fine.")
        self.pose_counter.setText(f"– of {n}" if n else "")
        self.prev_pose.setEnabled(n > 0)
        self.next_pose.setEnabled(n > 0)

    def jump_pose(self, direction: int) -> None:
        """Go to the next (or previous) doubtful pose moment, in the order of the list (least sure first): to
        its least sure frame, with the moment marked on the strip."""
        n = len(self._pose_moments)
        if n == 0 or self._index() is None:
            return
        self.pause()
        k = 0 if self._pose_sel is None and direction > 0 else (n - 1 if self._pose_sel is None else
                                                               self._pose_sel + direction)
        if not 0 <= k < n:
            self.status.setText("That was the last moment on the list." if direction > 0
                                else "That was the first moment on the list.")
            return
        self._pose_sel = k
        m = self._pose_moments[k]
        self.seek_frame(m.worst_frame)
        if self.stretch_start is None and self.stretch_end is None:  # not while the user marks one to fix
            self.timeline.set_stretch(m.start_s, m.stop_s)
        self.pose_counter.setText(f"{k + 1} of {n}")
        who = ""
        r = self._result()
        if r is not None and self.session.is_social and r.shown_tracks is not None:
            who = f"{r.shown_tracks.individuals[m.individual]}: "
        self.status.setText(f"Pose moment {k + 1} of {n}, {who}{m.words}, at {format_duration(m.worst_s)} "
                            f"(unsure from {format_duration(m.start_s)} to {format_duration(m.stop_s)}).")

    def _show_differences(self) -> None:
        tl = self._zone_tl
        scored = tl is not None and tl.hand is not None
        self.diff_card.setVisible(scored)
        if not scored:
            return
        every, long = tl.differences(), tl.differences(MIN_DIFFERENCE_S)
        if tl.scored_s is None:
            self.diff_words.setText("Your scoring does not cover the analysis window.")
        elif not every:
            self.diff_words.setText("You agree on every frame you scored.")
        else:
            secs = sum(d["stop_s"] - d["start_s"] for d in every)
            n = len(every)
            self.diff_words.setText(f"You disagree in {n} stretch{'es' if n != 1 else ''}, {secs:.1f} s in all; "
                                    f"{len(long)} of them last {MIN_DIFFERENCE_S:.0f} s or more (red on the Differ "
                                    "strip).")
        self.prev_diff.setEnabled(bool(long))
        self.next_diff.setEnabled(bool(long))
        self.diff_counter.setText("")

    def jump_difference(self, direction: int) -> None:
        """Go to the next (or previous) stretch of at least MIN_DIFFERENCE_S where the scoring by hand and the
        software disagree: a second before it begins, marked on the strip."""
        from .stretches import lead_in, step

        tl = self._zone_tl
        if tl is None or tl.hand is None:
            return
        self.pause()
        diffs = tl.differences(MIN_DIFFERENCE_S)
        k = step([d["start_s"] for d in diffs], [d["stop_s"] for d in diffs], self._difference_sel,
                 self._time_of(self.current), direction)
        if k is None:
            self.status.setText("No more differences after this point." if direction > 0 else
                                "No differences before this point.")
            return
        self._difference_sel = k
        d = diffs[k]
        self.seek_time(lead_in(d["start_s"]))
        if self.stretch_start is None and self.stretch_end is None:
            self.timeline.set_stretch(d["start_s"], d["stop_s"])
        self.diff_counter.setText(f"{k + 1} of {len(diffs)}")
        self.status.setText(f"Difference {k + 1} of {len(diffs)}: from {format_duration(d['start_s'])} to "
                            f"{format_duration(d['stop_s'])}, shown from a second before.")

    def _update_where(self) -> None:
        """The line under the video: the zone the software puts the animal in on the frame on show, and the
        person's, once scored by hand."""
        from .page_validate import place_words

        tl, arena = self._zone_tl, self.session.arena(self.key) if self.key else None
        if tl is None or arena is None:
            self.where_line.setText("")
            return
        row = tl.row_at(self.current)
        if row is None:
            self.where_line.setText("This frame was not analysed.")
            return
        soft = tl.software[row]
        words = f"Software: {place_words(arena, soft)}"
        if not tl.found[row]:
            words += " (animal not found here: the zone it was last in)"
        if not tl.window_s[0] <= tl.time_s[row] < tl.window_s[1]:
            words += "  ·  outside the analysis window"
        if tl.hand is not None:
            if tl.scored_s is not None and tl.scored_s[0] <= tl.time_s[row] < tl.scored_s[1]:
                hand = tl.hand[row]
                words += f"   ·   You: {place_words(arena, hand)}"
                words += "   ·   different" if hand != soft else "   ·   the same"
            else:
                words += "   ·   You: not scored here"
        self.where_line.setText(words)

    def jump_problem(self, direction: int) -> None:
        """Go to the next (or previous) stretch where the animal was doubtful or not found: a second before
        it begins, with the stretch marked on the strip."""
        from .stretches import lead_in, step

        r = self._result()
        tracks = r.shown_tracks if r is not None else None
        index = self._index()
        if tracks is None or index is None:
            return
        stretches = self.marked_stretches()
        self.pause()
        starts = [self._time_of(a) for a, _ in stretches]
        stops = [self._time_of(b) for _, b in stretches]
        k = step(starts, stops, getattr(self, "_marked_sel", None), self._time_of(self.current), direction)
        if k is None:
            self.status.setText("No more marked moments after this one." if direction > 0
                                else "No marked moments before this one.")
            return
        self._marked_sel = k
        window0 = r.analysis.result.window_s[0] if r.analysis is not None else 0.0
        self.seek_time(lead_in(starts[k], min(window0, starts[k])))
        if self.stretch_start is None and self.stretch_end is None:  # not while the user marks one to fix
            self.timeline.set_stretch(starts[k], stops[k])
        self.marked_counter.setText(f"{k + 1} of {len(stretches)}")
        self.status.setText(f"Marked moment {k + 1} of {len(stretches)}: from {format_duration(starts[k])} to "
                            f"{format_duration(stops[k])}, shown from a second before.")

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.matches(QKeySequence.StandardKey.Undo):
            self.undo()
        elif event.matches(QKeySequence.StandardKey.Redo) or (
                event.key() == Qt.Key.Key_Y and event.modifiers() & Qt.KeyboardModifier.ControlModifier):
            self.redo()
        elif self.session.is_social and event.key() == Qt.Key.Key_R and not event.modifiers():
            self.contacts.answer("right")
        elif self.session.is_social and event.key() == Qt.Key.Key_X and not event.modifiers():
            self.contacts.answer("exchanged")
        elif event.key() in (Qt.Key.Key_D, Qt.Key.Key_P) and not event.modifiers() and self.diff_card.isVisible():
            self.jump_difference(1 if event.key() == Qt.Key.Key_D else -1)
        elif event.key() == Qt.Key.Key_Space:
            self.toggle_play()
        elif event.key() == Qt.Key.Key_Left:
            self.step(-1)
        elif event.key() == Qt.Key.Key_Right:
            self.step(1)
        else:
            super().keyPressEvent(event)

    # ------------------------------------------------------------------ trial start
    def nudge_start(self, kind: str, amount: int) -> None:
        r = self._result()
        if r is None or r.analysis is None:
            return
        current = self._pending_start if self._pending_start is not None else r.analysis.result.window_s[0]
        frame = self._frame_of(current)
        if kind == "f":
            frame += amount
        else:
            frame = self._frame_of(self._time_of(frame) + amount)
        index = self._index()
        frame = min(max(frame, 0), index.n_frames - 1)
        self.set_start(self._time_of(frame))

    def set_start(self, t: float) -> None:
        """Move the trial start; the measures are recomputed from the same tracks."""
        self._pending_start = self._time_of(self._frame_of(t))
        self.start_spin.blockSignals(True)
        self.start_spin.setValue(self._pending_start)
        self.start_spin.blockSignals(False)
        if self.start_decoder is not None:
            self.start_decoder.request(self._frame_of(self._pending_start))
        self.start_words.setText("Recomputing the measures…")
        self._remeasure.start()

    def _apply_start(self) -> None:
        if self.key is None or self._pending_start is None:
            return
        t, self._pending_start = self._pending_start, None
        self.session.set_start(self.key, t)

    def restore_start(self) -> None:
        r = self._result()
        if r is None or r.tracks is None:
            return
        found = r.tracks.attrs.get("trial_start_s")
        self.set_start(found if found is not None else float(r.tracks.time_s[0]))

    def flush(self) -> None:
        """Apply a start change that is still waiting (used before leaving the page)."""
        if self._remeasure.isActive():
            self._remeasure.stop()
            self._apply_start()

    # ------------------------------------------------------------------ corrections
    def _correct(self, correction, done: str) -> bool:  # noqa: ANN001
        """Apply one correction; say what happened in the status line (never a dialog)."""
        from vole.corrections import CorrectionError

        if self.key is None:
            return False
        try:
            self.session.add_correction(self.key, correction)
        except CorrectionError as exc:
            self._say_error(exc)
            return False
        self.status.setText(done)
        return True

    def _say_error(self, exc: Exception) -> None:
        text = str(exc)
        self.status.setText(text[:1].upper() + text[1:] + ("" if text.endswith(".") else "."))

    def take_back_correction(self, index: int) -> bool:
        """Take back one correction of the list. A later correction that depends on it blocks this:
        the reason is shown in the status line and nothing changes."""
        from vole.corrections import CorrectionError

        if self.key is None:
            return False
        try:
            self.session.remove_correction(self.key, index)
        except CorrectionError as exc:
            self._say_error(exc)
            return False
        self.status.setText("Took back that fix. Redo brings it back at the end of the list.")
        return True

    def go_to_correction(self, index: int) -> None:
        r = self._result()
        if r is None or not 0 <= index < len(r.corrections):
            return
        self.pause()
        self.seek_frame(r.corrections[index].frame)

    def _rebuild_corrections(self) -> None:
        for line, take in self.correction_rows:
            line.deleteLater()
            take.deleteLater()
        self.correction_rows = []
        while self.corrections_list.count():
            item = self.corrections_list.takeAt(0)
            if item.layout() is not None:
                while item.layout().count():
                    w = item.layout().takeAt(0).widget()
                    if w is not None:
                        w.deleteLater()
                item.layout().deleteLater()
            elif item.widget() is not None and item.widget() is not self.no_corrections_line:
                item.widget().deleteLater()
        self.no_corrections_line.setParent(None)
        r = self._result()
        lines = self.session.correction_lines(self.key) if self.key and r is not None else []
        if not lines:
            self.corrections_list.addWidget(self.no_corrections_line)
            self.no_corrections_line.show()
            self.corrections_list.addStretch(1)
            return
        for i, text in enumerate(lines):
            row = QHBoxLayout()
            row.setSpacing(4)
            line = ClickableLabel(text)
            line.setProperty("fullText", text)
            line.setToolTip("Click to go to this frame.")
            line.clicked.connect(lambda i=i: self.go_to_correction(i))
            take = QPushButton("Take back")
            take.setToolTip("Take back only this fix")
            take.setStyleSheet("padding: 3px 6px;")
            take.clicked.connect(lambda _=False, i=i: self.take_back_correction(i))
            row.addWidget(line, 1)
            row.addWidget(take)
            self.corrections_list.addLayout(row)
            self.correction_rows.append((line, take))
        self.corrections_list.addStretch(1)

    def set_move_mode(self, on: bool) -> None:
        if self.move_button.isChecked() != on:
            self.move_button.setChecked(on)  # comes back here through toggled
            return
        if on:
            self.pause()
            self.status.setText("Click the middle of the animal's body on the video. Use ◀ ▶ to go to "
                                "another frame; click the button again when you are done.")
        else:
            self.status.setText(READY_TEXT)
        self.view.set_picking(on)

    def move_centre_to(self, x: float, y: float) -> None:
        """Put the body centre of the frame on show at (x, y) picture pixels."""
        from vole.corrections import set_point

        self._correct(set_point(self.current, x, y),
                      f"Body centre moved on the frame at {format_duration(self._time_of(self.current))}.")

    def not_visible_here(self) -> None:
        from vole.corrections import not_visible

        self.pause()
        self._correct(not_visible(self.current),
                      f"Marked as not visible at {format_duration(self._time_of(self.current))}.")

    def mark_stretch_start(self) -> None:
        self.pause()
        self.stretch_start = self.current
        self._show_stretch()

    def mark_stretch_end(self) -> None:
        self.pause()
        self.stretch_end = self.current
        self._show_stretch()

    def forget_stretch(self) -> None:
        self.stretch_start = self.stretch_end = None
        self._show_stretch()

    def stretch(self) -> tuple[int, int] | None:
        """The marked stretch as (first, last) video frame, if both ends are set."""
        if self.stretch_start is None or self.stretch_end is None:
            return None
        return min(self.stretch_start, self.stretch_end), max(self.stretch_start, self.stretch_end)

    def _show_stretch(self) -> None:
        a, b = self.stretch_start, self.stretch_end
        if self._index() is None or (a is None and b is None):
            self.stretch_words.setText("No stretch marked. Mark its first and last frame with the buttons above.")
            self.timeline.set_stretch(None, None)
        elif a is None or b is None:
            which = "starts" if a is not None else "ends"
            self.stretch_words.setText(f"Stretch: {which} at {format_duration(self._time_of(a if b is None else b))}. "
                                       f"Go to its other end and mark it.")
            self.timeline.set_stretch(self._time_of(a) if a is not None else None,
                                      self._time_of(b) if b is not None else None)
        else:
            f0, f1 = self.stretch()
            t0, t1 = self._time_of(f0), self._time_of(f1)
            self.stretch_words.setText(f"Stretch: {format_duration(t0)} to {format_duration(t1)} "
                                       f"({f1 - f0 + 1} frames)")
            self.timeline.set_stretch(t0, t1)
        self._update_fix_controls()

    def not_visible_in_stretch(self) -> None:
        from vole.corrections import not_visible

        span = self.stretch()
        if span is None:
            return
        if self._correct(not_visible(*span), "Marked as not visible across the stretch."):
            self.forget_stretch()

    def line_across_stretch(self) -> None:
        from vole.corrections import interpolate

        span = self.stretch()
        if span is None:
            return
        if span[0] == span[1]:
            self.status.setText("A straight line needs two different frames: mark the end of the stretch on a "
                                "later frame.")
            return
        if self._correct(interpolate(*span), "Filled in on a straight line across the stretch."):
            self.forget_stretch()

    def undo(self) -> None:
        if self.key is not None and self.session.undo_correction(self.key):
            self.status.setText("Took back the last fix.")

    def redo(self) -> None:
        if self.key is not None and self.session.redo_correction(self.key):
            self.status.setText("Made the fix again.")

    def clear_all(self) -> None:
        r = self._result()
        if self.key is None or r is None or not r.corrections:
            return
        n = len(r.corrections)
        self.session.clear_corrections(self.key)
        self.status.setText(f"Took back all {n} fixes. Redo brings them back one by one."
                            if n > 1 else "Took back the fix. Redo brings it back.")

    def _update_fix_controls(self) -> None:
        r = self._result()
        n = len(r.corrections) if r is not None else 0
        self.corrections_words.setText("No corrections" if n == 0 else
                                       f"{n} correction{'s' if n != 1 else ''}")
        self.undo_button.setEnabled(n > 0)
        self.clear_button.setEnabled(n > 0)
        if n > 0 and not self.fix_toggle.isChecked():
            self.fix_toggle.setChecked(True)  # fixes made: their list and Undo stay in view
        self.redo_button.setEnabled(r is not None and bool(r.undone))
        has = self.stretch() is not None
        for b in (self.stretch_hide_button, self.stretch_line_button):
            b.setEnabled(has)
        self.stretch_forget_button.setEnabled(self.stretch_start is not None or self.stretch_end is not None)
        self._rebuild_corrections()

    # ------------------------------------------------------------------ drawing
    def _animal_at(self, frame: int):  # noqa: ANN202
        """What to draw on a frame: ("tracker", outline, centre, nose), ("corrected" | "filled",
        centre), or None where the animal was not found."""
        from vole.tracks import FrameState

        r = self._result()
        tr = r.shown_tracks if r is not None else None
        if tr is None:
            return None
        row = int(np.searchsorted(tr.frame, frame))
        if row >= tr.n_frames or tr.frame[row] != frame or not tr.found(0)[row]:
            return None  # not found: nothing is drawn
        centre = tr.point("body_centre")[row]
        state = int(tr.state[row, 0])
        if state == FrameState.CORRECTED:
            return ("corrected", centre)
        if state == FrameState.INTERPOLATED:
            return ("filled", centre)
        return ("tracker", tr.outlines.get(row, 0), centre, tr.point("nose")[row])

    def _draw_overlay(self, p: QPainter, s: float) -> None:
        arena = self.session.arena(self.key)
        if arena is not None and self.show_zones.isChecked():
            draw_arena(p, arena, s, fill_alpha=25)
            self._fill_zone(p, s, arena)
        if self.session.is_social:  # every animal, in its own colour, with its name
            r = self._result()
            if r is not None and r.shown_tracks is not None:
                # with a pose model every animal's points too (they were computed, but not drawn, before)
                names = self._pose_names(r.shown_tracks) if self.show_points.isChecked() else []
                draw_animals(p, s, r.shown_tracks, self.current, names, outlines=self.show_outline.isChecked())
            return
        animal = self._animal_at(self.current)
        if animal is None:
            return
        if animal[0] == "tracker":
            if self.show_outline.isChecked():
                draw_animal(p, s, *animal[1:])
            r = self._result()
            tr = r.shown_tracks if r is not None else None
            names = self._pose_names(tr) if tr is not None else []
            if names and self.show_points.isChecked():
                row = int(np.searchsorted(tr.frame, self.current))
                xy = np.stack([tr.point(n)[row] for n in names])
                draw_points(p, s, names, xy)
        else:
            draw_corrected(p, s, animal[1], filled=animal[0] == "corrected")

    def labelled_video_inputs(self) -> dict | None:
        """What the labelled video of the video on show draws: the corrected tracks, the zones with the one the
        animal is in filled on each row, the pose points, and behaviours or patterns found (words while they
        last). None when there is nothing to draw."""
        from .page_validate import zones_of
        from .widgets import zone_colour

        r = self._result()
        entry = self.session.video(self.key) if self.key else None
        if r is None or entry is None or r.shown_tracks is None:
            return None
        tracks = r.shown_tracks
        arena = self.session.arena(self.key)
        zones = dict(arena.zones) if arena is not None else None
        filled = None
        tl = self._zone_tl
        if tl is not None and arena is not None:
            filled = [[] for _ in range(tracks.n_frames)]
            for row in range(min(len(tl.software), tracks.n_frames)):
                filled[row] = [z for z in zones_of(arena, tl.software[row]) if z in arena.zones]
        colours = ({z: zone_colour(arena, z) for z in arena.zones} if arena is not None else None)
        window = r.analysis.result.window_s if r.analysis is not None else (None, None)
        return {"video": entry.path, "tracks": tracks, "zones": zones, "filled_per_row": filled,
                "zone_colours": colours, "point_names": self._pose_names(tracks) or ["nose"],
                "labels": self.session.video_labels(str(entry.path)), "start_s": window[0], "stop_s": window[1]}

    def save_labelled_video(self, path: str | None = None) -> None:
        """Ask where (unless ``path``), then write the labelled video in a thread; the status line follows it."""
        from PySide6.QtWidgets import QFileDialog

        from vole.labelled_video import write_labelled_video

        from .threads import run_in_thread

        inputs = self.labelled_video_inputs()
        if inputs is None:
            return
        if path is None:
            folder = self.session.out_dir or Path(inputs["video"]).parent
            suggested = str(Path(folder) / f"{Path(inputs['video']).stem}_labelled.mp4")
            path, _ = QFileDialog.getSaveFileName(self, "Save a labelled video", suggested, "MP4 video (*.mp4)")
            if not path:
                return
        self.labelled_button.setEnabled(False)
        self.status.setText("Writing the labelled video (the analysis window)…")
        self._labelled_progress = 0.0

        def work() -> str:
            return str(write_labelled_video(inputs.pop("video"), inputs.pop("tracks"), path,
                                            progress=lambda f: setattr(self, "_labelled_progress", f), **inputs))

        def done(out: str) -> None:
            self.labelled_button.setEnabled(True)
            self.status.setText(f"Labelled video saved: {out}")

        def failed(exc: BaseException, _tb: str) -> None:
            self.labelled_button.setEnabled(True)
            self.status.setText(f"The labelled video could not be written: {exc}")

        run_in_thread(work, done, failed)

    def _fill_zone(self, p: QPainter, s: float, arena) -> None:  # noqa: ANN001
        """The zone the software puts the animal in on this frame, by the test's zone rule, filled."""
        from PySide6.QtGui import QBrush, QPen

        from . import theme
        from .page_validate import zones_of
        from .widgets import polygon, qcolor, zone_colour

        tl = self._zone_tl
        row = tl.row_at(self.current) if tl is not None else None
        if row is None:
            return
        for name in zones_of(arena, tl.software[row]):
            if name not in arena.zones:
                continue
            colour = zone_colour(arena, name)
            p.setPen(QPen(qcolor(colour, 255), 3.0 / s))
            p.setBrush(QBrush(qcolor(colour, 80 if theme.current().name == "dark" else 70)))
            p.drawPolygon(polygon(arena.zones[name]))

    def _draw_start_overlay(self, p: QPainter, s: float) -> None:
        arena = self.session.arena(self.key)
        if arena is not None:
            draw_arena(p, arena, s, fill_alpha=0)

    def shutdown(self) -> None:
        self.pause()
        self.move_button.setChecked(False)
        for d in (self.decoder, self.start_decoder):
            if d is not None:
                d.stop()
        self.decoder = self.start_decoder = None
        self.key = self._tracks = None
