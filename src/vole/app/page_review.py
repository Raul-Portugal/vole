"""Step 6: confirm when each test starts and look over the tracking."""

from __future__ import annotations

import time

import numpy as np
from PySide6.QtCore import QRectF, Qt, QTimer
from PySide6.QtGui import QImage, QKeyEvent, QPainter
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
from .widgets import FrameView, Page, Timeline, card, draw_animal, draw_arena, label, state_legend

NOT_FOUND_LIMIT = 0.05  # warn when the animal is missing from more than this share of the window


def window_quality(r: VideoResult) -> tuple[float, float]:
    """Share of the analysis window (by time, from timestamps) where the animal was not found,
    and where it was found but doubtful."""
    from vole.measures import frame_durations
    from vole.tracks import FrameState

    tracks, analysis = r.tracks, r.analysis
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
        nav = QHBoxLayout()
        nav.addWidget(state_legend(), 1)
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
        side.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(side_inner)
        scroll.setFixedWidth(340)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        row.addWidget(scroll)
        self.body_layout.addLayout(row, 1)

        self.status = label("Corrections to the tracking are not available yet.", "muted")
        self.bar.addWidget(self.status, 1)
        self.next_button = QPushButton("Continue")
        self.next_button.setObjectName("primary")
        self.bar.addWidget(self.next_button)
        session.changed.connect(self._session_changed)

    # ------------------------------------------------------------------ opening
    def refresh(self) -> None:
        self.chooser.set_items([(v.key, v.name) for v, _ in self.session.done_results()])
        r = self._result()
        if self.chooser.key() != self.key or (r is not None and r.tracks is not self._tracks):
            self._open()
        else:
            self._show_result()

    def _session_changed(self, what: str) -> None:
        if what == "measures" and self.key is not None:
            self._show_result()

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
        self.timeline.set_data(r.tracks.time_s, r.tracks.state[:, 0],
                               r.analysis.result.window_s if r.analysis else None)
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
        if r is None or r.tracks is None:
            return
        state = r.tracks.state[:, 0]
        bad = (state == FrameState.NOT_FOUND) | (state == FrameState.DOUBTFUL)
        starts = np.flatnonzero(bad & ~np.concatenate([[False], bad[:-1]]))
        frames = r.tracks.frame[starts]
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
        if event.key() == Qt.Key.Key_Space:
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

    # ------------------------------------------------------------------ drawing
    def _animal_at(self, frame: int):  # noqa: ANN202
        r = self._result()
        if r is None or r.tracks is None:
            return None
        tr = r.tracks
        row = int(np.searchsorted(tr.frame, frame))
        if row >= tr.n_frames or tr.frame[row] != frame or not tr.found(0)[row]:
            return None  # not found: nothing is drawn
        return (tr.outlines.get(row, 0), tr.point("body_centre")[row], tr.point("nose")[row])

    def _draw_overlay(self, p: QPainter, s: float) -> None:
        arena = self.session.arena()
        if arena is not None:
            draw_arena(p, arena, s, fill_alpha=25)
        animal = self._animal_at(self.current)
        if animal is not None:
            draw_animal(p, s, *animal)

    def _draw_start_overlay(self, p: QPainter, s: float) -> None:
        arena = self.session.arena()
        if arena is not None:
            draw_arena(p, arena, s, fill_alpha=0)

    def shutdown(self) -> None:
        self.pause()
        for d in (self.decoder, self.start_decoder):
            if d is not None:
                d.stop()
        self.decoder = self.start_decoder = None
        self.key = self._tracks = None
