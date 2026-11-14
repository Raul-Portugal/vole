"""Track by hand: click the animal's body centre on every Nth frame of the analysis window.

The frames are shown without the tracker's marks and without zone lines, so that the marks are
the user's own. The result is a ``Tracks`` made by ``vole.corrections.manual_tracks``, which the
Review step compares with the automatic tracking."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QCloseEvent, QImage, QKeyEvent, QPainter
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QHBoxLayout,
    QPushButton,
    QVBoxLayout,
)

from vole.corrections import manual_tracks

from .session import format_duration
from .threads import FrameDecoder
from .widgets import FrameView, card, draw_cross, label

INTERVALS_S = (0.5, 1.0, 2.0, 5.0)
DEFAULT_INTERVAL_S = 1.0
MIN_MARKS = 2
INSTRUCTION = ("Click the middle of the animal's body. The next picture comes up by itself. "
               "If the animal cannot be seen, press N.")


def frames_to_mark(time_s: np.ndarray, frame: np.ndarray, window_s: tuple[float, float],
                   every_s: float) -> list[int]:
    """Video frame numbers to mark: for each moment ``window start + k * every_s`` inside the
    analysis window, the frame whose timestamp is nearest. Times are the frames' own timestamps
    (never frame number divided by frame rate), so dropped frames do not shift anything."""
    time_s = np.asarray(time_s, float)
    frame = np.asarray(frame)
    if len(time_s) == 0 or every_s <= 0:
        return []
    t0, t1 = float(window_s[0]), float(window_s[1])
    n = int(np.floor((t1 - t0) / every_s - 1e-9)) + 1
    targets = t0 + every_s * np.arange(max(n, 0))
    right = np.clip(np.searchsorted(time_s, targets), 1, len(time_s) - 1) if len(time_s) > 1 else None
    if right is None:
        rows = np.zeros(len(targets), int)
    else:
        left = right - 1
        rows = np.where(np.abs(time_s[left] - targets) <= np.abs(time_s[right] - targets), left, right)
    out: list[int] = []
    for row in rows:
        f = int(frame[row])
        if f not in out:
            out.append(f)
    return out


class MarkByHandDialog(QDialog):
    """Marks are kept in ``marks`` (video frame -> (x, y) in picture pixels, or None for "not
    visible"). After the user finishes, ``result`` holds the tracks made from them."""

    def __init__(self, video_path: Path, index, tracks, window_s: tuple[float, float],  # noqa: ANN001
                 scorer: str = "", marks: dict | None = None, every_s: float = DEFAULT_INTERVAL_S,
                 parent=None) -> None:  # noqa: ANN001
        super().__init__(parent)
        self.setWindowTitle("Track by hand")
        self.resize(1000, 720)
        self.index = index
        self.tracks = tracks
        self.window_s = (float(window_s[0]), float(window_s[1]))
        self.scorer = scorer
        self.marks: dict[int, tuple[float, float] | None] = dict(marks or {})
        self.every_s = every_s if every_s in INTERVALS_S else DEFAULT_INTERVAL_S
        self.result = None
        self.pos = 0
        self.frames: list[int] = []
        self.shown_frame: int | None = None  # the frame whose picture is on screen
        self._closed = False

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(10)
        self.instruction = label(INSTRUCTION, "muted")
        root.addWidget(self.instruction)

        body = QHBoxLayout()
        body.setSpacing(14)
        left = QVBoxLayout()
        left.setSpacing(8)
        self.view = FrameView()
        self.view.set_picking(True)
        self.view.picked.connect(self.click)
        self.view.overlays.append(self._draw_mark)
        left.addWidget(self.view, 1)
        controls = QHBoxLayout()
        self.back_button = QPushButton("◀ Back")
        self.back_button.setToolTip("Go back one frame to look at it again (Left arrow)")
        self.back_button.clicked.connect(lambda: self.go(-1))
        self.forward_button = QPushButton("Forward ▶")
        self.forward_button.setToolTip("Go on one frame without marking this one (Right arrow)")
        self.forward_button.clicked.connect(lambda: self.go(1))
        self.hidden_button = QPushButton("Animal not visible (N)")
        self.hidden_button.setToolTip("Say that the animal cannot be seen on this frame (N)")
        self.hidden_button.clicked.connect(self.not_visible)
        self.progress = label("", "muted", wrap=False)
        for w in (self.back_button, self.forward_button, self.hidden_button):
            controls.addWidget(w)
        controls.addStretch(1)
        controls.addWidget(self.progress)
        left.addLayout(controls)
        self.mark_words = label("", "muted")
        left.addWidget(self.mark_words)
        body.addLayout(left, 1)

        side, sl = card(margins=14)
        side.setFixedWidth(250)
        sl.addWidget(label("How often", "sectionTitle"))
        self.interval_combo = QComboBox()
        for s in INTERVALS_S:
            self.interval_combo.addItem(f"Every {s:g} s", s)
        self.interval_combo.setCurrentIndex(INTERVALS_S.index(self.every_s))
        self.interval_combo.currentIndexChanged.connect(self._interval_changed)
        sl.addWidget(self.interval_combo)
        self.interval_words = label("", "muted")
        sl.addWidget(self.interval_words)
        sl.addStretch(1)
        sl.addWidget(label("N: animal not visible. Left and right arrows: back and forward.", "muted"))
        body.addWidget(side)
        root.addLayout(body, 1)

        buttons = QHBoxLayout()
        self.status = label("", "muted")
        buttons.addWidget(self.status, 1)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self.reject)
        self.finish_button = QPushButton("Finish")
        self.finish_button.setObjectName("primary")
        self.finish_button.clicked.connect(self.finish)
        buttons.addWidget(self.cancel_button)
        buttons.addWidget(self.finish_button)
        root.addLayout(buttons)

        for w in (self.back_button, self.forward_button, self.hidden_button, self.interval_combo,
                  self.cancel_button, self.finish_button):
            w.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self.decoder = FrameDecoder(video_path, index, self)
        self.decoder.frame_ready.connect(self._show_frame)
        self.decoder.start()
        self._set_frames()

    # ------------------------------------------------------------------ frames
    def _set_frames(self) -> None:
        self.frames = frames_to_mark(self.tracks.time_s, self.tracks.frame, self.window_s, self.every_s)
        self.pos = min(self.pos, max(len(self.frames) - 1, 0))
        self.interval_combo.setEnabled(not self.marks)
        self._show_pos()

    def _interval_changed(self) -> None:
        if self.marks:
            return  # the choice is fixed once a frame has been marked
        self.every_s = float(self.interval_combo.currentData())
        self.pos = 0
        self._set_frames()

    def current_frame(self) -> int | None:
        return self.frames[self.pos] if self.frames else None

    def _time_of(self, frame: int) -> float:
        return float(self.index.time_s[frame])

    def _show_pos(self) -> None:
        f = self.current_frame()
        if f is not None and not self._closed:
            self.decoder.request(f)
        self._refresh()

    def _show_frame(self, frame: int, image: QImage) -> None:
        if frame != self.current_frame():
            return  # a picture asked for earlier: the user has moved on
        self.shown_frame = frame
        self.view.set_image(image)
        self._refresh()

    def go(self, step: int) -> None:
        if not self.frames:
            return
        new = min(max(self.pos + step, 0), len(self.frames) - 1)
        if new != self.pos:
            self.pos = new
            self._show_pos()

    # ------------------------------------------------------------------ marks
    def _ready(self) -> bool:
        f = self.current_frame()
        return f is not None and self.shown_frame == f and not self._closed

    def click(self, x: float, y: float) -> None:
        """The user clicked the body centre at (x, y) picture pixels on the frame on show."""
        if not self._ready():
            return  # the picture on screen is not this frame's yet
        self.marks[self.current_frame()] = (float(x), float(y))
        self._advance()

    def not_visible(self) -> None:
        if not self._ready():
            return
        self.marks[self.current_frame()] = None
        self._advance()

    def _advance(self) -> None:
        self.interval_combo.setEnabled(False)
        if self.pos < len(self.frames) - 1:
            self.pos += 1
            self._show_pos()
        else:
            self._refresh()
            self.status.setText("That was the last frame. Press Finish when you are ready.")

    def n_positions(self) -> int:
        return sum(1 for v in self.marks.values() if v is not None)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.isAutoRepeat():
            event.accept()
            return
        key = event.key()
        if key == Qt.Key.Key_N:
            self.not_visible()
        elif key == Qt.Key.Key_Left:
            self.go(-1)
        elif key == Qt.Key.Key_Right:
            self.go(1)
        else:
            super().keyPressEvent(event)
            return
        event.accept()

    # ------------------------------------------------------------------ finishing
    def finish(self) -> None:
        """Build the tracks from the marks and close. Needs at least two marked positions."""
        if self.n_positions() < MIN_MARKS:
            self.status.setText("Mark the animal on at least two frames first, then press Finish.")
            return
        self.result = manual_tracks(self.tracks.time_s, dict(self.marks), frame=self.tracks.frame,
                                    scorer=self.scorer)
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
        self.decoder.stop()

    # ------------------------------------------------------------------ drawing
    def _draw_mark(self, p: QPainter, s: float) -> None:
        """Only the user's own earlier mark on this frame: no tracker marks, no zone lines."""
        f = self.current_frame()
        if f is None or self.shown_frame != f:
            return
        xy = self.marks.get(f)
        if xy is not None:
            draw_cross(p, s, xy[0], xy[1], "#FFD400")

    def _refresh(self) -> None:
        n = len(self.frames)
        f = self.current_frame()
        if f is None:
            self.progress.setText("")
            self.mark_words.setText("There are no frames to mark in the analysis window.")
            return
        self.progress.setText(f"Frame {self.pos + 1} of {n} · {format_duration(self._time_of(f))}")
        if f in self.marks:
            self.mark_words.setText("You marked: the animal was not visible here. Click to mark it instead."
                                    if self.marks[f] is None else
                                    "Your earlier mark is the yellow cross. Click again to move it.")
        else:
            self.mark_words.setText("")
        self.back_button.setEnabled(self.pos > 0)
        self.forward_button.setEnabled(self.pos < n - 1)
        done = len(self.marks)
        self.interval_words.setText(f"{n} frames to mark. Marked so far: {done}.")
        self.finish_button.setEnabled(True)
        if self.status.text().startswith("That was the last") and self.pos < n - 1:
            self.status.setText("")
