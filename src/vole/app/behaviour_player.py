"""Watching behaviours: the video of one recording with the animal and the behaviours on show written on the
picture, played by the frames' own timestamps; the strips of named behaviours and discovered patterns on one
time axis beneath it; and, as an optional overview, short looping clips of one pattern side by side."""

from __future__ import annotations

import math
import time
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QImage, QPainter, QPaintEvent, QPen, QPixmap
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from . import theme
from .session import Session, format_duration
from .stretches import LEAD_IN_S, WATCH_SPEEDS, lead_in
from .threads import FrameDecoder, run_in_thread, to_qimage
from .widgets import FrameView, draw_animal, label

WATCH_LEAD_S = 2.0  # a bout chosen from the list is shown from this long before it to this long after it
CLIP_FRAMES = 10  # pictures per overview clip
CLIP_SIZE = 130  # pixels, square
CLIP_STEP_MS = 160
OVERVIEW_CLIPS = 6
PATTERNS_LANE = "Patterns"


def clock(seconds: float) -> str:
    """Video time as minutes and seconds, 1:05."""
    seconds = max(float(seconds), 0.0)
    m, s = divmod(int(round(seconds)), 60)
    return f"{m}:{s:02d}"


def clock_fine(seconds: float) -> str:
    """Video time to a tenth of a second, 1:05.3."""
    seconds = max(float(seconds), 0.0)
    m, s = divmod(seconds, 60.0)
    return f"{int(m)}:{s:04.1f}"


def behaviour_colours(names: list[str]) -> dict[str, str]:
    return {n: theme.CUSTOM_PALETTE[i % len(theme.CUSTOM_PALETTE)] for i, n in enumerate(names)}


def pattern_colour(pattern: int) -> str:
    """A colour per discovered pattern (1-based), hues spread by the golden angle so neighbours differ."""
    c = QColor.fromHsv(int((pattern - 1) * 137.5) % 360, 150, 215)
    return c.name()


def text_colour_on(background: str) -> str:
    """Black or white, whichever reads better on ``background``."""
    c = QColor(background)
    luminance = 0.299 * c.red() + 0.587 * c.green() + 0.114 * c.blue()
    return "#111111" if luminance > 160 else "#FFFFFF"


def bout_at(bouts: list[tuple[float, float]], t: float) -> int | None:
    """The index of the bout holding time ``t`` (None between bouts)."""
    for i, (a, b) in enumerate(bouts):
        if a <= t < b:
            return i
    return None


class PlayerView(FrameView):
    """The video picture with name tags in its top-left corner, drawn in the widget's own pixels so they are
    never cut by the picture's edge or scaled with it."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.tags = lambda: []  # () -> [(text, colour, strong)]

    def paintEvent(self, event: QPaintEvent) -> None:
        super().paintEvent(event)
        if self.image() is None:
            return
        tags = self.tags()
        if not tags:
            return
        p = QPainter(self)
        font = QFont(self.font())
        font.setPointSizeF(10.5)
        font.setBold(True)
        p.setFont(font)
        fm = QFontMetrics(font)
        corner = self.to_widget(0.0, 0.0)
        left = max(corner.x(), 0.0) + 8.0
        x, y = left, max(corner.y(), 0.0) + 8.0
        h = fm.height() + 8
        for text, colour, strong in tags:
            w = fm.horizontalAdvance(text) + 20
            if x + w > self.width() - 8 and x > left:
                x, y = left, y + h + 4
            rect = QRectF(x, y, w, h)
            p.fillRect(rect, QColor(colour))
            if strong:
                p.setPen(QPen(QColor("#FFFFFF"), 2))
                p.drawRect(rect.adjusted(1, 1, -1, -1))
            p.setPen(QColor(text_colour_on(colour)))
            p.drawText(rect, int(Qt.AlignmentFlag.AlignCenter), text)
            x += w + 6
        p.end()


class BehaviourPlayer(QWidget):
    """One recording's video with the animal drawn on it. Plays by the frames' timestamps at 0.5-4 times real
    speed; :meth:`watch` shows one bout from two seconds before it to two seconds after it, then stops (or
    loops), with its name on the picture while it lasts."""

    moved = Signal(float)  # the time on show changed (the strips draw a cursor there)
    stopped = Signal()  # playing a bout reached its end

    def __init__(self, session: Session, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.session = session
        self.key: str | None = None
        self.decoder: FrameDecoder | None = None
        self.index = None
        self.current = 0
        self.shown = -1  # the frame of the picture on show (the decoder may not have caught up with current)
        self.playing = False
        self.speed = 1.0
        self.loop = False
        self.mark: tuple[float, float, str, str] | None = None  # the bout chosen: start, stop, name, colour
        self.span: tuple[float, float] | None = None  # what is played of it: lead-in to two seconds after
        self.clock = time.monotonic  # replaced in tests
        self._play_until: float | None = None
        self._play_t0 = 0.0
        self._play_wall0 = 0.0
        self._play_speed = 1.0
        self._timer = QTimer(self)
        self._timer.setInterval(15)
        self._timer.timeout.connect(self._tick)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        self.view = PlayerView()
        self.view.setMinimumHeight(340)
        self.view.overlays.append(self._overlay)
        self.view.tags = self._tags
        lay.addWidget(self.view, 1)
        controls = QHBoxLayout()
        self.play_button = QPushButton("Play")
        self.play_button.setFixedWidth(70)
        self.play_button.setToolTip("Play or pause (Space)")
        self.play_button.clicked.connect(self.toggle_play)
        controls.addWidget(self.play_button)
        for text, step in (("◀", -1), ("▶", 1)):
            b = QPushButton(text)
            b.setFixedWidth(36)
            b.setToolTip("Previous frame" if step < 0 else "Next frame")
            b.clicked.connect(lambda _=False, s=step: self.step(s))
            controls.addWidget(b)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.valueChanged.connect(lambda v: self.seek_frame(v, from_slider=True))
        controls.addWidget(self.slider, 1)
        self.time_label = label("", "muted", wrap=False)
        controls.addWidget(self.time_label)
        self.speed_button = QPushButton("1×")
        self.speed_button.setFixedWidth(48)
        self.speed_button.setToolTip("Playing speed: 0.5, 1, 2 or 4 times real time")
        self.speed_button.clicked.connect(self.next_speed)
        controls.addWidget(self.speed_button)
        self.loop_button = QPushButton("Loop this bout")
        self.loop_button.setCheckable(True)
        self.loop_button.setToolTip("Play the chosen bout again and again, from 2 s before it to 2 s after it")
        self.loop_button.toggled.connect(self._set_loop)
        controls.addWidget(self.loop_button)
        lay.addLayout(controls)

    # ------------------------------------------------------------------ opening
    def open(self, key: str | None) -> None:
        self.pause()
        if self.decoder is not None:
            self.decoder.stop()
            self.decoder = None
        self.key = key
        self.mark = self.span = None
        self.shown = -1  # the picture on show is the last video's until this one's first frame arrives
        entry = self.session.behaviour_video(key) if key else None
        if entry is None or entry.index is None:
            self.index = None
            self.view.set_image(None)
            self.time_label.setText("")
            return
        self.index = entry.index
        self.decoder = FrameDecoder(entry.path, entry.index, self)
        self.decoder.frame_ready.connect(self._show_frame)
        self.decoder.start()
        self.slider.blockSignals(True)
        self.slider.setRange(0, entry.index.n_frames - 1)
        self.slider.blockSignals(False)
        window = self.session.behaviour_window(key)
        self.seek_time(window[0] if window else 0.0)

    def shutdown(self) -> None:
        self.pause()
        if self.decoder is not None:
            self.decoder.stop()
            self.decoder = None

    # ------------------------------------------------------------------ time
    def _time(self, frame: int) -> float:
        return float(self.index.time_s[min(max(frame, 0), self.index.n_frames - 1)]) if self.index is not None else 0.0

    def now(self) -> float:
        return self._time(self.current)

    def frame_at(self, t: float) -> int:
        """The frame on show at time ``t`` (the last one starting at or before it)."""
        return self.index.frame_at_time(float(t)) if self.index is not None else 0

    def seek_time(self, t: float) -> None:
        if self.index is None:
            return
        self.seek_frame(self.frame_at(t))

    def seek_frame(self, frame: int, from_slider: bool = False) -> None:
        if self.index is None:
            return
        if not from_slider or self.playing:
            self.pause()
        self._go(frame)

    def _go(self, frame: int) -> None:
        """Show ``frame`` without changing whether the video plays."""
        frame = int(min(max(frame, 0), self.index.n_frames - 1))
        self.current = frame
        if self.decoder is not None:
            self.decoder.request(frame)
        t = self.now()
        self.slider.blockSignals(True)
        self.slider.setValue(frame)
        self.slider.blockSignals(False)
        self.time_label.setText(f"{format_duration(t)} / {format_duration(self.index.timing().duration_s)}")
        self.moved.emit(t)
        self.view.update()

    def step(self, n: int) -> None:
        self.seek_frame(self.current + n)

    def _show_frame(self, frame: int, image: QImage) -> None:
        if frame == self.current or self.playing:
            self.shown = int(frame)
            self.view.set_image(image)

    def shown_time(self) -> float:
        """The time of the picture on show: marks and name tags are drawn for it, so they never sit on a
        picture of another moment while the decoder catches up after a jump."""
        return self._time(self.shown if self.shown >= 0 else self.current)

    # ------------------------------------------------------------------ playing
    def toggle_play(self) -> None:
        if self.playing:
            self.pause()
        else:
            self.play()

    def play(self, from_s: float | None = None, until_s: float | None = None) -> None:
        """Play from where the video is (or from ``from_s``), up to ``until_s`` if given, at the chosen speed;
        the frame on show is the one whose timestamp the clock has reached."""
        if self.index is None:
            return
        if from_s is not None:
            self._go(self.frame_at(from_s))
        elif self.current >= self.index.n_frames - 1:
            return
        self.playing = True
        self._play_until = until_s
        self._play_t0 = self.now() if from_s is None else float(from_s)
        self._play_speed = self.speed
        self._play_wall0 = self.clock()
        self.play_button.setText("Pause")
        self._timer.start()

    def pause(self) -> None:
        self.playing = False
        self._play_until = None
        self._timer.stop()
        self.play_button.setText("Play")

    def next_speed(self) -> None:
        i = WATCH_SPEEDS.index(self.speed) if self.speed in WATCH_SPEEDS else 1
        self.speed = WATCH_SPEEDS[(i + 1) % len(WATCH_SPEEDS)]
        self.speed_button.setText(f"{self.speed:g}×")
        if self.playing:
            until = self._play_until
            self.pause()
            self.play(until_s=until)  # the clock starts again at the new speed from the frame on show

    def _set_loop(self, on: bool) -> None:
        self.loop = bool(on)

    def _tick(self) -> None:
        if self.index is None:
            self.pause()
            return
        t = self._play_t0 + (self.clock() - self._play_wall0) * self._play_speed
        until = self._play_until
        if until is not None and t >= until:
            self._go(self.frame_at(until))
            if self.loop and self.span is not None:
                self.play(from_s=self.span[0], until_s=self.span[1])
                return
            self.pause()
            self.stopped.emit()
            return
        if t >= float(self.index.time_s[-1]):
            self._go(self.index.n_frames - 1)
            self.pause()
            return
        frame = self.frame_at(t)
        if frame != self.current:
            self._go(frame)

    def watch(self, start_s: float, stop_s: float, name: str, colour: str) -> None:
        """Show one bout: from two seconds before it to two seconds after it, then stop (or loop); its name is
        on the picture while it lasts."""
        if self.index is None:
            return
        first, last = float(self.index.time_s[0]), float(self.index.time_s[-1])
        self.mark = (float(start_s), float(stop_s), name, colour)
        self.span = (lead_in(start_s, first, WATCH_LEAD_S), min(float(stop_s) + WATCH_LEAD_S, last))
        self.pause()
        self.play(from_s=self.span[0], until_s=self.span[1])

    def clear_mark(self) -> None:
        self.mark = self.span = None
        self.view.update()

    def keyPressEvent(self, event) -> None:  # noqa: ANN001
        k = event.key()
        if k == Qt.Key.Key_Space:
            self.toggle_play()
        elif k == Qt.Key.Key_Right:
            self.step(1)
        elif k == Qt.Key.Key_Left:
            self.step(-1)
        else:
            super().keyPressEvent(event)

    # ------------------------------------------------------------------ drawing
    def _overlay(self, p: QPainter, s: float) -> None:
        if not self.key:
            return
        path, i = self.session._split_subject(self.key)
        r = self.session.results.get(path)
        tracks = r.shown_tracks if r is not None else None
        if tracks is not None and self.index is not None:
            frame = self.shown  # nothing is drawn before a picture of this video is on show
            row = int(np.searchsorted(tracks.frame, frame))
            if row < tracks.n_frames and tracks.frame[row] == frame and tracks.found(i)[row]:
                draw_animal(p, s, tracks.outlines.get(row, i), tracks.point("body_centre", i)[row],
                            tracks.point("nose", i)[row])

    def _tags(self) -> list[tuple[str, str, bool]]:
        """The name tags on the picture: the chosen bout's while it lasts (outlined), and every named behaviour
        found at this moment."""
        if not self.key:
            return []
        t = self.shown_time()
        out = []
        chosen = None
        if self.mark is not None and self.mark[0] <= t < self.mark[1]:
            chosen = self.mark[2]
            out.append((chosen, self.mark[3], True))
        colours = behaviour_colours(self.session.behaviours.behaviours())
        for name, strip in self.session.behaviour_strips(self.key).items():
            if name.capitalize() == chosen:
                continue
            if bout_at([(float(a), float(b)) for a, b in (strip.get("software") or [])], t) is not None:
                out.append((name.capitalize(), colours.get(name, "#555555"), False))
        return out


# ---------------------------------------------------------------------- strips on one time axis
class BehaviourStrips(QWidget):
    """Lanes on the analysis window's time axis: each named behaviour (the software's bouts and, beneath, the
    person's, with the stretch the person scored shaded) and one lane of the patterns found without labels,
    each pattern in its own colour. A click on a coloured block goes to a second before it begins; a click
    elsewhere goes to that moment. The bout chosen in the list is marked across the lanes."""

    TITLE_W = 150
    LANE_H = 16
    GAP = 4
    BLOCK_GAP = 8
    AXIS_H = 18

    seek = Signal(float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.window: tuple[float, float] | None = None
        self.rows: list[tuple[str, str, dict]] = []  # name, colour, strip
        self.patterns: list[dict] = []  # session.pattern_lanes(key)
        self.hidden: set[str] = set()  # lanes ticked off (behaviour names, PATTERNS_LANE)
        self.position: float | None = None
        self.mark: tuple[float, float] | None = None
        self._blocks: list[tuple[QRectF, float, float]] = []  # where the coloured blocks were drawn
        self.setMouseTracking(True)
        self.setToolTip("Click a coloured block to watch it from a second before; click elsewhere to go there")
        self._resize()

    def set_position(self, t: float | None) -> None:
        self.position = t
        self.update()

    def set_mark(self, span: tuple[float, float] | None) -> None:
        self.mark = span
        self.update()

    def set_data(self, window: tuple[float, float] | None, rows: list[tuple[str, str, dict]],
                 patterns: list[dict] | None = None, patterns_title: str = "Patterns") -> None:
        self.window, self.rows, self.patterns = window, rows, list(patterns or [])
        self.patterns_title = patterns_title
        self._resize()
        self.update()

    def set_hidden(self, hidden: set[str]) -> None:
        self.hidden = set(hidden)
        self._resize()
        self.update()

    def _lanes(self) -> list[tuple[str, str, str, object]]:
        """(group, lane title, kind, data) per lane shown; kind "software", "person", "error" or "patterns"."""
        out: list[tuple[str, str, str, object]] = []
        for name, _, strip in self.rows:
            if name in self.hidden:
                continue
            out.append((name, name.capitalize(), "error" if strip.get("error") else "software", strip))
            if strip.get("person") is not None:
                out.append((name, "your scoring", "person", strip))
        if self.patterns and PATTERNS_LANE not in self.hidden:
            out.append((PATTERNS_LANE, getattr(self, "patterns_title", "Patterns"), "patterns", self.patterns))
        return out

    def _resize(self) -> None:
        lanes = self._lanes()
        groups = len({g for g, *_ in lanes})
        h = len(lanes) * (self.LANE_H + self.GAP) + max(groups - 1, 0) * self.BLOCK_GAP + self.AXIS_H + 8
        self.setFixedHeight(max(h, 44))

    def _x(self, t: float) -> float:
        a, b = self.window or (0.0, 1.0)
        w = max(self.width() - self.TITLE_W - 8, 1)
        return self.TITLE_W + (min(max(t, a), b) - a) / max(b - a, 1e-9) * w

    def _t(self, x: float) -> float:
        a, b = self.window or (0.0, 1.0)
        w = max(self.width() - self.TITLE_W - 8, 1)
        return a + min(max((x - self.TITLE_W) / w, 0.0), 1.0) * (b - a)

    def block_at(self, pos: QPointF) -> tuple[float, float] | None:
        """The coloured block under ``pos`` (start, stop), a few pixels' slack for narrow ones."""
        best = None
        for rect, a, b in self._blocks:
            if rect.adjusted(-3, 0, 3, 0).contains(pos):
                d = abs(rect.center().x() - pos.x())
                if best is None or d < best[0]:
                    best = (d, a, b)
        return (best[1], best[2]) if best else None

    def mouseMoveEvent(self, event) -> None:  # noqa: ANN001
        over = self.block_at(event.position())
        self.setCursor(Qt.CursorShape.PointingHandCursor if over else Qt.CursorShape.ArrowCursor)
        super().mouseMoveEvent(event)

    def mousePressEvent(self, event) -> None:  # noqa: ANN001
        if self.window is None:
            return
        block = self.block_at(event.position())
        if block is not None:
            self.seek.emit(lead_in(block[0], self.window[0], LEAD_IN_S))
        else:
            self.seek.emit(self._t(event.position().x()))

    def paintEvent(self, event: QPaintEvent) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        th = theme.current()
        colours = {n: c for n, c, _ in self.rows}
        right = self.width() - 8
        y = 2.0
        previous = None
        self._blocks = []
        lanes = self._lanes()
        if not lanes or self.window is None:
            p.setPen(QColor(th.muted))
            p.drawText(QRectF(0, 0, self.width(), self.height()), int(Qt.AlignmentFlag.AlignCenter),
                       "Nothing found on this video yet." if self.window is None else "Every lane is ticked off.")
            p.end()
            return
        top = y
        for group, title, kind, data in lanes:
            if previous is not None and previous != group:
                y += self.BLOCK_GAP
            previous = group
            rect = QRectF(self.TITLE_W, y, right - self.TITLE_W, self.LANE_H)
            p.setPen(QColor(th.text if kind != "person" else th.muted))
            p.drawText(QRectF(0, y - 3, self.TITLE_W - 8, self.LANE_H + 6),
                       int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter),
                       p.fontMetrics().elidedText(title, Qt.TextElideMode.ElideRight, self.TITLE_W - 10))
            bg = QColor(th.text)
            bg.setAlpha(22)
            if kind == "error":
                waiting = data["error"] == "not trained yet"
                p.setPen(QColor(th.muted if waiting else th.error_text))
                p.drawText(rect.adjusted(6, 0, 0, 0), int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
                           "Not trained yet" if waiting else f"Could not be found: {data['error']}")
                y += self.LANE_H + self.GAP
                continue
            if kind == "patterns":
                p.fillRect(rect, bg)
                for lane in data:
                    colour = QColor(pattern_colour(lane["pattern"]))
                    if not lane["stable"]:
                        colour.setAlpha(110)
                    for a, b in lane["bouts"]:
                        x0, x1 = self._x(a), self._x(b)
                        block = QRectF(x0, y, max(x1 - x0, 1.5), self.LANE_H)
                        p.fillRect(block, colour)
                        self._blocks.append((block, float(a), float(b)))
                y += self.LANE_H + self.GAP
                continue
            colour = QColor(colours[group])
            if kind == "person":
                stretch = data.get("stretch")
                if stretch:  # the scored stretch: a light band; outside it nothing was scored
                    band = QColor(th.text)
                    band.setAlpha(45)
                    p.fillRect(QRectF(self._x(stretch[0]), y, self._x(stretch[1]) - self._x(stretch[0]), self.LANE_H),
                               band)
                p.setPen(QPen(QColor(th.border)))
                p.drawRect(rect)
                bouts = data.get("person") or []
                colour.setAlpha(200)
            else:
                p.fillRect(rect, bg)
                bouts = data.get("software") or []
            for a, b in bouts:
                x0, x1 = self._x(a), self._x(b)
                block = QRectF(x0, y + (3 if kind == "person" else 0), max(x1 - x0, 1.5),
                               self.LANE_H - (6 if kind == "person" else 0))
                p.fillRect(block, colour)
                self._blocks.append((block, float(a), float(b)))
            y += self.LANE_H + self.GAP
        bottom = y
        a, b = self.window
        if self.mark is not None and self.mark[1] >= a and self.mark[0] <= b:  # the bout chosen, across the lanes
            x0, x1 = self._x(self.mark[0]), self._x(self.mark[1])
            p.setPen(QPen(QColor(th.text), 1.5))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(QRectF(x0 - 2, top - 1, max(x1 - x0, 1.5) + 4, bottom - top - self.GAP + 2))
        # time axis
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


# ---------------------------------------------------------------------- an overview of one pattern
def clip_pictures(session: Session, subject: str, start_s: float, stop_s: float, n: int = CLIP_FRAMES,
                  size: int = CLIP_SIZE) -> list[np.ndarray]:
    """``n`` pictures (RGB, ``size`` square) spread over a bout, each centred on the animal and three of
    its lengths wide. Runs off the window's thread."""
    from vole.video import VideoReader

    path, i = session._split_subject(subject)
    entry = session.video(path)
    r = session.results.get(path)
    tracks = r.shown_tracks if r is not None else None
    if entry is None or entry.index is None or tracks is None:
        return []
    length = float(np.nanmedian(tracks.length[:, i])) if np.isfinite(tracks.length[:, i]).any() else 60.0
    half = max(1.5 * length, 30.0)
    centre = tracks.point("body_centre", i)
    out = []
    with VideoReader(entry.path, index=entry.index) as reader:
        for t in np.linspace(start_s, max(stop_s - 1e-3, start_s), n):
            frame = entry.index.frame_at_time(float(t))
            row = int(min(max(np.searchsorted(tracks.time_s, t, side="right") - 1, 0), tracks.n_frames - 1))
            c = centre[row]
            img = reader.read(frame, "bgr")
            h, w = img.shape[:2]
            cx, cy = (c if np.all(np.isfinite(c)) else (w / 2, h / 2))
            x0, y0 = int(round(cx - half)), int(round(cy - half))
            side = int(round(2 * half))
            canvas = np.zeros((side, side, 3), np.uint8)
            sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x0 + side, w), min(y0 + side, h)
            if sx1 > sx0 and sy1 > sy0:
                canvas[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
            out.append(cv2.cvtColor(cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
    return out


class Clip(QLabel):
    """A short loop of pictures of one bout; click to watch the bout in the player."""

    clicked = Signal(str, float, float)

    def __init__(self, pictures: list[np.ndarray], subject: str, start_s: float, stop_s: float, words: str) -> None:
        super().__init__()
        self.frames = [QPixmap.fromImage(to_qimage(p)) for p in pictures]
        self.subject, self.start_s, self.stop_s = subject, start_s, stop_s
        self.at = 0
        self.setFixedSize(CLIP_SIZE, CLIP_SIZE)
        self.setToolTip(words + ". Click to watch it in the player, with two seconds before and after.")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._timer = QTimer(self)
        self._timer.setInterval(CLIP_STEP_MS)
        self._timer.timeout.connect(self._next)
        if self.frames:
            self.setPixmap(self.frames[0])
            self._timer.start()

    def _next(self) -> None:
        self.at = (self.at + 1) % len(self.frames)
        self.setPixmap(self.frames[self.at])

    def stop(self) -> None:
        self._timer.stop()

    def mousePressEvent(self, event) -> None:  # noqa: ANN001
        self.clicked.emit(self.subject, self.start_s, self.stop_s)


class OverviewClips(QWidget):
    """A compact row of small looping clips of one pattern's most typical bouts, from different recordings:
    seeing several side by side is the quickest way to judge whether a pattern is one thing. Optional; a click
    opens the bout in the player."""

    watch = Signal(str, float, float)  # subject, start, stop

    def __init__(self, session: Session) -> None:
        super().__init__()
        self.session = session
        self.clips: list[Clip] = []
        self._generation = 0
        self.pattern: int | None = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        self.words = label("", "muted")
        lay.addWidget(self.words)
        self.row = QHBoxLayout()
        self.row.setSpacing(8)
        lay.addLayout(self.row)

    def stop(self) -> None:
        for c in self.clips:
            c.stop()

    def _clear(self) -> None:
        for c in self.clips:
            c.stop()
        self.clips = []
        while self.row.count():
            item = self.row.takeAt(0)
            w = item.widget()
            if w is not None:
                w.hide()  # at once, not when deleted
                w.deleteLater()

    def show_pattern(self, pattern: int | None) -> None:
        """Clips of the pattern's most typical bouts, made off the window's thread."""
        self.pattern = pattern
        self._clear()
        self._generation += 1
        if pattern is None or getattr(self.session, "discovery", None) is None:
            self.words.setText("Choose a pattern to see its typical bouts side by side.")
            return
        examples = self.session.pattern_bouts(pattern, k=OVERVIEW_CLIPS)
        names = dict(self.session.behaviour_subjects())
        self.words.setText(f"The {len(examples)} most typical bouts of {self.session.pattern_label(pattern)}, "
                           "one per recording where possible; click one to watch it." if examples else
                           "No bout of this one.")
        run = self._generation

        def work() -> list[tuple[str, float, float, list[np.ndarray]]]:
            return [(subj, a, b, clip_pictures(self.session, subj, a, b)) for subj, a, b in examples]

        def done(made: list) -> None:
            if run != self._generation:
                return
            for subj, a, b, pictures in made:
                if not pictures:
                    continue
                name = names.get(subj, Path(subj).name)
                clip = Clip(pictures, subj, a, b, f"{name}, {clock_fine(a)} to {clock_fine(b)}")
                clip.clicked.connect(self.watch)
                box = QWidget()
                bl = QVBoxLayout(box)
                bl.setContentsMargins(0, 0, 0, 0)
                bl.setSpacing(2)
                bl.addWidget(clip)
                bl.addWidget(label(f"{name[:18]}\n{clock_fine(a)}", "muted", wrap=False))
                self.clips.append(clip)
                self.row.addWidget(box, 0, Qt.AlignmentFlag.AlignTop)
            self.row.addStretch(1)

        run_in_thread(work, done, lambda exc, _tb: self.words.setText(f"The clips could not be made: {exc}"))


def number(value: float | None, digits: int = 1) -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "–"
    return f"{value:.{digits}f}"


__all__ = ["BehaviourPlayer", "BehaviourStrips", "OverviewClips", "PlayerView", "behaviour_colours", "bout_at",
           "clip_pictures", "clock", "pattern_colour"]
