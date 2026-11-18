"""Score by hand: watch the video and press a key each time the animal moves to another part
of the maze (or, in a compartment test, each time one mouse starts or stops moving). The scoring
is returned as a behaviour layer to compare with the software's."""

from __future__ import annotations

import time
from pathlib import Path

from PySide6.QtCore import QRectF, Qt, QTimer
from PySide6.QtGui import QCloseEvent, QImage, QKeyEvent
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QHBoxLayout,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
)

from vole.scoring import (
    IMMOBILE,
    MOBILE,
    ManualScore,
    ScoringScheme,
    layer_seconds,
    plus_maze_scheme,
)
from vole.tracks import IntervalLayer

from . import theme
from .session import format_duration
from .threads import FrameDecoder
from .widgets import FrameView, card, label

SPEEDS = (0.5, 1.0, 2.0, 4.0)
DONE_TEXT = "Done"
CONFIRM_TEXT = "Stop here and keep what is scored?"
INTRO = ("Play the video and press a key each time the animal moves to another part of the maze. Your "
         "scoring is then compared with the software's.")
QUESTION = "Where is the animal?"
PROMPT = "Press a key to say where the animal is"
TALLY_NAMES = {"open": "open arms", "closed": "closed arms", "centre": "centre", "arm_a": "arm A",
               "arm_b": "arm B", "arm_c": "arm C"}


class ScoreByHandDialog(QDialog):
    def __init__(self, video_path: Path, index, window_s: tuple[float, float],  # noqa: ANN001
                 scheme: ScoringScheme | None = None, scorer: str = "", parent=None,  # noqa: ANN001
                 colours: dict[str, str] | None = None, crop: QRectF | None = None, subject: str = "",
                 intro: str = INTRO, question: str = QUESTION, prompt: str = PROMPT) -> None:
        """``crop`` shows only that part of the picture (picture pixels: one mouse's compartment);
        ``subject`` is a line saying who is being scored; ``intro``, ``question`` and ``prompt``
        replace the words for scoring where the animal is (a compartment test scores still or
        moving)."""
        super().__init__(parent)
        self.colours = dict(colours or {})  # label -> colour where not the usual (a built test's zones)
        self.prompt = prompt
        self.setWindowTitle(f"Score by hand: {subject}" if subject else "Score by hand")
        self.resize(1100, 720)
        self.index = index
        self.window_s = (float(window_s[0]), float(window_s[1]))
        self.scheme = scheme or plus_maze_scheme()
        self.score = ManualScore(self.scheme, scorer)
        self.layer: IntervalLayer | None = None
        self.scored_until: float | None = None
        self.playing = False
        self.reached_end = False
        self._confirming = False
        self._t = self.window_s[0]
        self._play_t0 = self._t
        self._play_wall0 = 0.0
        self._requested = -1
        self._shown = -1  # the frame whose picture is on screen (-1: none yet)
        self._closed = False

        self._timer = QTimer(self)
        self._timer.setInterval(15)
        self._timer.timeout.connect(self._tick)

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(10)
        self.subject_label = label(subject, "sectionTitle")
        self.subject_label.setVisible(bool(subject))
        root.addWidget(self.subject_label)
        root.addWidget(label(intro, "muted"))

        body = QHBoxLayout()
        body.setSpacing(14)
        left = QVBoxLayout()
        left.setSpacing(8)
        self.view = FrameView()
        if crop is not None:
            self.view.set_view(QRectF(crop))
        left.addWidget(self.view, 1)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(8)
        left.addWidget(self.progress)
        controls = QHBoxLayout()
        self.play_button = QPushButton("Play")
        self.play_button.setToolTip("Play or pause (Space)")
        self.play_button.setFixedWidth(80)
        self.play_button.clicked.connect(self.toggle_play)
        self.speed_combo = QComboBox()
        for s in SPEEDS:
            self.speed_combo.addItem(f"{s:g}×", s)
        self.speed_combo.setCurrentIndex(SPEEDS.index(1.0))
        self.speed_combo.setToolTip("Playing speed")
        self.speed_combo.currentIndexChanged.connect(self._speed_changed)
        self.back_button = QPushButton("Back 5 s")
        self.back_button.setToolTip("Go back 5 seconds and score that stretch again (Left arrow)")
        self.back_button.clicked.connect(lambda: self.back())
        self.undo_button = QPushButton("Undo last key")
        self.undo_button.setToolTip("Forget the last key you pressed (Ctrl+Z)")
        self.undo_button.clicked.connect(self.undo)
        self.time_label = label("", "muted", wrap=False)
        self.time_label.setMinimumWidth(220)
        for w in (self.play_button, self.speed_combo, self.back_button, self.undo_button):
            controls.addWidget(w)
        controls.addStretch(1)
        controls.addWidget(self.time_label)
        left.addLayout(controls)
        body.addLayout(left, 1)

        side, sl = card(margins=14)
        side.setFixedWidth(290)
        sl.addWidget(label(question, "sectionTitle"))
        self.legend_labels: dict[str, object] = {}
        for b in self.scheme.behaviours:
            lab = label("", "")
            lab.setTextFormat(Qt.TextFormat.RichText)
            self.legend_labels[b.label] = lab
            sl.addWidget(lab)
        if any(b.label == "arm_a" for b in self.scheme.behaviours):  # a Y-maze
            sl.addWidget(label("Press X each time the animal is back in the middle: only then does going "
                               "back into the same arm count as a new entry.", "muted"))
        self.state_label = label("", "")
        self.state_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.state_label.setMinimumHeight(80)
        sl.addWidget(self.state_label)
        sl.addWidget(label("Scored so far", "sectionTitle"))
        self.tally_label = label("", "")
        self.tally_label.setTextFormat(Qt.TextFormat.RichText)
        sl.addWidget(self.tally_label)
        sl.addStretch(1)
        sl.addWidget(label("Space plays or pauses. Left arrow goes back 5 s. Ctrl+Z undoes the last key.",
                           "muted"))
        body.addWidget(side)
        root.addLayout(body, 1)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self.reject)
        self.done_button = QPushButton(DONE_TEXT)
        self.done_button.setObjectName("primary")
        self.done_button.clicked.connect(self._done_clicked)
        buttons.addWidget(self.cancel_button)
        buttons.addWidget(self.done_button)
        root.addLayout(buttons)

        for w in (self.play_button, self.speed_combo, self.back_button, self.undo_button,
                  self.cancel_button, self.done_button):
            w.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self.decoder = FrameDecoder(video_path, index, self)
        self.decoder.frame_ready.connect(self._show_frame)
        self.decoder.start()
        self._refresh()
        self._request_frame()

    # ------------------------------------------------------------------ time
    def current_time(self) -> float:
        return self._t

    def seek_time(self, t: float) -> None:
        t0, t1 = self.window_s
        self._t = min(max(float(t), t0), t1)
        self.reached_end = self._t >= t1
        if self.playing:
            self._play_t0, self._play_wall0 = self._t, time.monotonic()
        self._request_frame()
        self._refresh()

    def _speed(self) -> float:
        return float(self.speed_combo.currentData() or 1.0)

    def _speed_changed(self) -> None:
        if self.playing:
            self._play_t0, self._play_wall0 = self._t, time.monotonic()

    def _request_frame(self) -> None:
        if self._closed:
            return
        frame = self.index.frame_at_time(self._t)
        if frame != self._requested:
            self._requested = frame
            self.decoder.request(frame)

    def _show_frame(self, frame: int, image: QImage) -> None:
        self._shown = int(frame)
        self.view.set_image(image)

    def frame_on_screen(self) -> int:
        """The frame the person is looking at. While playing, the picture on screen can trail the
        playing clock by the time one frame takes to decode, so it is the picture that counts.
        Paused (or before any picture has arrived) the screen is settling on the requested frame,
        which is the frame of the paused time."""
        if self.playing and self._shown >= 0:
            return self._shown
        return int(self.index.frame_at_time(self._t))

    def press_time(self) -> float:
        """Video time to stamp a key press with: the timestamp of the frame on screen, from the
        video's own frame times (never frame number divided by frame rate)."""
        return float(self.index.time_s[self.frame_on_screen()])

    # ------------------------------------------------------------------ playback
    def toggle_play(self) -> None:
        if self.playing:
            self.pause()
        else:
            self.play()

    def play(self) -> None:
        if self._closed or self._t >= self.window_s[1]:
            return  # closed, or at the end of the window: nothing more to score
        self.playing = True
        self._play_t0, self._play_wall0 = self._t, time.monotonic()
        self._timer.start()
        self._confirming = False
        self._refresh()

    def pause(self) -> None:
        self.playing = False
        self._timer.stop()
        self._refresh()

    def _tick(self) -> None:
        t = self._play_t0 + (time.monotonic() - self._play_wall0) * self._speed()
        if t >= self.window_s[1]:
            self.pause()
            self.seek_time(self.window_s[1])
            return
        self._t = t
        self._request_frame()
        self._refresh()

    # ------------------------------------------------------------------ scoring
    def press_key(self, key: str) -> None:
        lab = self.scheme.label_for_key(key) if len(key) == 1 else None
        if lab is None or self._closed:
            return
        self.score.press(lab, self.press_time())
        self._confirming = False
        self._refresh()

    def undo(self) -> None:
        self.score.undo()
        self._refresh()

    def back(self, seconds: float = 5.0) -> None:
        self.pause()
        new_t = max(self.window_s[0], self._t - float(seconds))
        self.score.truncate(new_t)
        self._confirming = False
        self.seek_time(new_t)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.isAutoRepeat():
            event.accept()
            return
        key = event.key()
        ctrl = bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier)
        if key == Qt.Key.Key_Space:
            self.toggle_play()
        elif key == Qt.Key.Key_Left:
            self.back()
        elif key == Qt.Key.Key_Z and ctrl:
            self.undo()
        elif not ctrl and event.text():
            self.press_key(event.text())
        else:
            super().keyPressEvent(event)
            return
        event.accept()

    # ------------------------------------------------------------------ finishing
    def _done_clicked(self) -> None:
        if self.reached_end or self._confirming:
            self.finish()
        else:
            self._confirming = True
            self._refresh()

    def finish(self) -> None:
        """Keep what is scored (up to the end of the window if it was reached, else up to now)."""
        self.pause()
        end = self.window_s[1] if self.reached_end else self._t
        self.scored_until = end
        self.layer = self.score.to_layer(end)
        self.accept()

    def done(self, result: int) -> None:
        self._shutdown()
        super().done(result)

    def closeEvent(self, event: QCloseEvent) -> None:
        self._shutdown()
        super().closeEvent(event)

    def _shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.playing = False
        self._timer.stop()
        self.decoder.stop()

    # ------------------------------------------------------------------ drawing
    def _colour(self, lab: str, default: str) -> str:
        return self.colours.get(lab) or theme.label_colour(lab, default)

    def _refresh(self) -> None:
        t0, t1 = self.window_s
        th = theme.current()
        self.play_button.setText("Pause" if self.playing else "Play")
        self.time_label.setText(f"{format_duration(self._t - t0)} of {format_duration(t1 - t0)}")
        span = max(t1 - t0, 1e-9)
        self.progress.setValue(int(round(1000 * (self._t - t0) / span)))
        self.done_button.setText(CONFIRM_TEXT if self._confirming and not self.reached_end else DONE_TEXT)
        cur = self.score.current()
        for b in self.scheme.behaviours:
            colour = self._colour(b.label, th.accent)
            weight = "700" if b.label == cur else "400"
            self.legend_labels[b.label].setText(
                f'<span style="color:{colour}; font-size:16pt;">&#9632;</span> '
                f'<b>{b.key}</b> &nbsp;<span style="font-weight:{weight};">{b.words}</span>')
        if cur is None:
            self.state_label.setText(self.prompt)
            self.state_label.setStyleSheet(f"color: {th.muted}; background: {th.sunken}; border-radius: 8px;"
                                           " padding: 8px; font-size: 11pt;")
        else:
            words = next(b.words for b in self.scheme.behaviours if b.label == cur)
            colour = self._colour(cur, th.accent)
            text = "#1C2026" if colour in theme.DARK_TEXT_ON else "#FFFFFF"
            self.state_label.setText(words)
            self.state_label.setStyleSheet(f"color: {text}; background: {colour}; border-radius: 8px;"
                                           " padding: 8px; font-size: 16pt; font-weight: 700;")
        secs = layer_seconds(self.score.to_layer(self._t), t0, self._t)
        lines = []
        for b in self.scheme.behaviours:
            colour = self._colour(b.label, th.accent)
            name = (b.words.lower() if b.label in (IMMOBILE, MOBILE)
                    else TALLY_NAMES.get(b.label, b.label.replace("_", " ")))
            lines.append(f'<span style="color:{colour};">&#9632;</span> {name}: '
                         f'<b>{secs.get(b.label, 0.0):.1f} s</b>')
        self.tally_label.setText("<br>".join(lines))
