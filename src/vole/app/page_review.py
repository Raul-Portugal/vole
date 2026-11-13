"""Step 6: confirm when each test starts and look over the tracking."""

from __future__ import annotations

import time

import numpy as np
from PySide6.QtCore import QRectF, Qt, QTimer
from PySide6.QtGui import QImage, QKeyEvent, QKeySequence, QPainter
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QGridLayout,
    QHBoxLayout,
    QPushButton,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from .page_arena import VideoChooser
from .session import Session, VideoResult, format_duration
from .threads import FrameDecoder
from .widgets import (
    FrameView,
    Page,
    Timeline,
    card,
    draw_animal,
    draw_arena,
    draw_corrected,
    label,
    state_legend,
)

READY_TEXT = "Every fix you make on the right can be undone."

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
    doubtful = float(dt[inside & (state == FrameState.DOUBTFUL)].sum()) / total
    return missing, doubtful


def not_found_warning(missing: float) -> str:
    if not np.isfinite(missing) or missing <= NOT_FOUND_LIMIT:
        return ""
    return (f"The animal was not found in {missing * 100:.1f}% of the analysis window. Do not use the "
            "results for this video until the tracking has been checked: look at the red stretches "
            "of the timeline.")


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
        controls.addWidget(self.play_button)
        controls.addWidget(self.back_button)
        controls.addWidget(self.fwd_button)
        controls.addWidget(self.slider, 1)
        controls.addWidget(self.time_label)
        left.addLayout(controls)
        self.timeline = Timeline()
        self.timeline.seek.connect(self.seek_time)
        left.addWidget(self.timeline)
        left.addWidget(state_legend())
        nav = QHBoxLayout()
        nav.addStretch(1)
        nav.addWidget(label("Frames to check:", "muted", wrap=False))
        self.prev_problem = QPushButton("‹ Previous")
        self.next_problem = QPushButton("Next ›")
        self.prev_problem.setToolTip("Go to the previous stretch where the animal was not found or worth a look")
        self.next_problem.setToolTip("Go to the next stretch where the animal was not found or worth a look")
        self.prev_problem.clicked.connect(lambda: self.jump_problem(-1))
        self.next_problem.clicked.connect(lambda: self.jump_problem(1))
        nav.addWidget(self.prev_problem)
        nav.addWidget(self.next_problem)
        left.addLayout(nav)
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
        side.addWidget(vids)
        self.warning = label("", "warning")
        self.warning.setVisible(False)
        side.addWidget(self.warning)

        start, sl = card(margins=14)
        sl.addWidget(label("Is this when the test starts?", "sectionTitle"))
        self.start_view = FrameView()
        self.start_view.setMinimumSize(260, 130)
        self.start_view.setMaximumHeight(130)
        self.start_view.overlays.append(self._draw_start_overlay)
        sl.addWidget(self.start_view)
        self.start_words = label("", "muted")
        sl.addWidget(self.start_words)
        steps = QGridLayout()
        steps.setHorizontalSpacing(6)
        for col, (text, kind, amount) in enumerate((("−1 s", "s", -1), ("−1 frame", "f", -1),
                                                    ("+1 frame", "f", 1), ("+1 s", "s", 1))):
            b = QPushButton(text)
            b.setStyleSheet("padding: 5px 4px;")
            b.clicked.connect(lambda _=False, k=kind, a=amount: self.nudge_start(k, a))
            steps.addWidget(b, col // 2, col % 2)
        sl.addLayout(steps)
        at = QHBoxLayout()
        at.addWidget(label("Start at", "", wrap=False))
        self.start_spin = QDoubleSpinBox()
        self.start_spin.setDecimals(2)
        self.start_spin.setSuffix(" s")
        self.start_spin.setKeyboardTracking(False)
        self.start_spin.valueChanged.connect(lambda v: self.set_start(v))
        at.addWidget(self.start_spin, 1)
        sl.addLayout(at)
        use = QVBoxLayout()
        use.setSpacing(6)
        self.use_player = QPushButton("Start at the frame in the player")
        self.use_player.setToolTip("Start the test at the frame shown in the player")
        self.use_player.clicked.connect(lambda: self.set_start(self._time_of(self.current)))
        self.reset_start = QPushButton("Back to the start the software found")
        self.reset_start.setToolTip("Go back to the start the software found")
        self.reset_start.clicked.connect(self.restore_start)
        use.addWidget(self.use_player)
        use.addWidget(self.reset_start)
        sl.addLayout(use)
        self.window_words = label("", "muted")
        sl.addWidget(self.window_words)
        side.addWidget(start)
        side.addWidget(self._fix_card())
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
        box, fl = card(margins=14)
        fl.addWidget(label("Fix the tracking", "sectionTitle"))
        self.move_button = QPushButton("Move the body centre")
        self.move_button.setCheckable(True)
        self.move_button.setToolTip("While this is on, click the video to put the body centre of the frame "
                                    "on show there")
        self.move_button.toggled.connect(self.set_move_mode)
        fl.addWidget(self.move_button)
        fl.addWidget(label("Click the middle of the body, not the tail.", "muted"))
        self.hide_button = QPushButton("Animal not visible on this frame")
        self.hide_button.setToolTip("Say that the animal cannot be seen on the frame on show; it gets no position")
        self.hide_button.clicked.connect(self.not_visible_here)
        fl.addWidget(self.hide_button)

        fl.addSpacing(4)
        fl.addWidget(label("A stretch of frames", "", wrap=False))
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
        self.clear_button = QPushButton("Take back all")
        self.clear_button.setToolTip("Take back every fix on this video (Redo brings them back one by one)")
        self.clear_button.clicked.connect(self.clear_all)
        fl.addWidget(self.clear_button)
        self._update_fix_controls()
        return box

    # ------------------------------------------------------------------ opening
    def refresh(self) -> None:
        self.chooser.set_items([(v.key, v.name) for v, _ in self.session.done_results()])
        r = self._result()
        if self.chooser.key() != self.key or (r is not None and r.tracks is not self._tracks):
            self._open()
        else:
            self._refresh_tracks()
            self._show_result()

    def _session_changed(self, what: str) -> None:
        if self.key is None:
            return
        if what == "corrections":
            self._refresh_tracks()
        elif what == "measures":
            self._show_result()

    def _refresh_tracks(self) -> None:
        """The corrected tracks changed: redraw the timeline and the frame on show (same frame)."""
        r = self._result()
        tracks = r.shown_tracks if r is not None else None
        if tracks is None:
            return
        self.timeline.set_data(tracks.time_s, tracks.state[:, 0],
                               r.analysis.result.window_s if r.analysis else None)
        self._update_fix_controls()
        self.view.update()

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
        arena = self.session.arena()
        if arena is not None:
            pts = np.concatenate(list(arena.zones.values()))
            (x0, y0), (x1, y1) = pts.min(axis=0) - 10, pts.max(axis=0) + 10
            self.start_view.set_view(QRectF(x0, y0, x1 - x0, y1 - y0))
        self._show_result()
        self.seek_frame(self._frame_of(r.analysis.result.window_s[0]) if r.analysis else 0)

    def _show_result(self) -> None:
        r = self._result()
        if r is None or r.analysis is None:
            return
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
        if np.isfinite(missing):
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

    # ------------------------------------------------------------------ playback
    def toggle_play(self) -> None:
        if self.playing:
            self.pause()
        else:
            self.play()

    def play(self) -> None:
        if self._index() is None:
            return
        self.playing = True
        self._play_t0 = self._time_of(self.current)
        self._play_wall0 = time.monotonic()
        self.play_button.setText("Pause")
        self._timer.start()

    def pause(self) -> None:
        self.playing = False
        self._timer.stop()
        self.play_button.setText("Play")

    def _tick(self) -> None:
        index = self._index()
        if index is None:
            self.pause()
            return
        t = self._play_t0 + (time.monotonic() - self._play_wall0)
        if t >= float(index.time_s[-1]):
            self.seek_frame(index.n_frames - 1)
            self.pause()
            return
        self.seek_frame(index.frame_at_time(t))

    def jump_problem(self, direction: int) -> None:
        """Go to the next (or previous) stretch where the animal was doubtful or not found."""
        from vole.tracks import FrameState

        r = self._result()
        tracks = r.shown_tracks if r is not None else None
        if tracks is None:
            return
        state = tracks.state[:, 0]
        bad = (state == FrameState.NOT_FOUND) | (state == FrameState.DOUBTFUL)
        starts = np.flatnonzero(bad & ~np.concatenate([[False], bad[:-1]]))
        frames = tracks.frame[starts]
        self.pause()
        if direction > 0:
            later = frames[frames > self.current]
            if len(later):
                self.seek_frame(int(later[0]))
            else:
                self.status.setText("No more frames to check after this one.")
        else:
            earlier = frames[frames < self.current]
            if len(earlier):
                self.seek_frame(int(earlier[-1]))
            else:
                self.status.setText("No frames to check before this one.")

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.matches(QKeySequence.StandardKey.Undo):
            self.undo()
        elif event.matches(QKeySequence.StandardKey.Redo) or (
                event.key() == Qt.Key.Key_Y and event.modifiers() & Qt.KeyboardModifier.ControlModifier):
            self.redo()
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
            text = str(exc)
            self.status.setText(text[:1].upper() + text[1:] + ("" if text.endswith(".") else "."))
            return False
        self.status.setText(done)
        return True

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
        self.redo_button.setEnabled(r is not None and bool(r.undone))
        has = self.stretch() is not None
        for b in (self.stretch_hide_button, self.stretch_line_button):
            b.setEnabled(has)
        self.stretch_forget_button.setEnabled(self.stretch_start is not None or self.stretch_end is not None)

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
        arena = self.session.arena()
        if arena is not None:
            draw_arena(p, arena, s, fill_alpha=25)
        animal = self._animal_at(self.current)
        if animal is None:
            return
        if animal[0] == "tracker":
            draw_animal(p, s, *animal[1:])
        else:
            draw_corrected(p, s, animal[1], filled=animal[0] == "corrected")

    def _draw_start_overlay(self, p: QPainter, s: float) -> None:
        arena = self.session.arena()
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
