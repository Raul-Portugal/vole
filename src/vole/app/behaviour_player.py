"""Watching behaviours: the video of one recording with the bouts found, stepped through bout by bout
and judged by eye, and short looping clips of the patterns found without labels."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from .session import Session, format_duration
from .threads import FrameDecoder, run_in_thread, to_qimage
from .widgets import FrameView, draw_animal, label

CLIP_FRAMES = 10  # pictures per example clip
CLIP_SIZE = 150  # pixels, square
CLIP_STEP_MS = 160  # the clips loop at about real speed for a 1.5 s bout


def bout_at(bouts: list[tuple[float, float]], t: float) -> int | None:
    """The index of the bout holding time ``t`` (None between bouts)."""
    for i, (a, b) in enumerate(bouts):
        if a <= t < b:
            return i
    return None


class BehaviourPlayer(QWidget):
    """One recording's video, the animal drawn on it, the behaviours on at each moment written on the
    picture; ``Next bout`` / ``Previous bout`` of a chosen behaviour, and the person's verdict on each."""

    moved = Signal(float)  # the time on show changed (the strips draw a cursor there)

    def __init__(self, session: Session, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.session = session
        self.key: str | None = None
        self.decoder: FrameDecoder | None = None
        self.index = None
        self.current = 0
        self.playing = False
        self._timer = QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self._tick)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        self.view = FrameView()
        self.view.setMinimumHeight(260)
        self.view.overlays.append(self._overlay)
        lay.addWidget(self.view, 1)
        controls = QHBoxLayout()
        self.play_button = QPushButton("Play")
        self.play_button.setFixedWidth(70)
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
        lay.addLayout(controls)
        bouts = QHBoxLayout()
        bouts.addWidget(label("Bouts of", "", wrap=False))
        self.behaviour = QComboBox()
        self.behaviour.currentIndexChanged.connect(lambda _: self._show_check())
        bouts.addWidget(self.behaviour)
        self.prev_bout = QPushButton("‹ Previous")
        self.next_bout = QPushButton("Next ›")
        self.prev_bout.clicked.connect(lambda: self.jump(-1))
        self.next_bout.clicked.connect(lambda: self.jump(1))
        bouts.addWidget(self.prev_bout)
        bouts.addWidget(self.next_bout)
        self.counter = label("", "muted", wrap=False)
        bouts.addWidget(self.counter)
        bouts.addStretch(1)
        self.agree_button = QPushButton("Yes, it is")
        self.agree_button.setToolTip("The bout on show is this behaviour (Y)")
        self.agree_button.clicked.connect(lambda: self.judge(True))
        self.disagree_button = QPushButton("No, it is not")
        self.disagree_button.setToolTip("The bout on show is not this behaviour (N)")
        self.disagree_button.clicked.connect(lambda: self.judge(False))
        bouts.addWidget(self.agree_button)
        bouts.addWidget(self.disagree_button)
        lay.addLayout(bouts)
        self.check_words = label("", "muted")
        lay.addWidget(self.check_words)

    # ------------------------------------------------------------------ opening
    def open(self, key: str | None) -> None:
        self.pause()
        if self.decoder is not None:
            self.decoder.stop()
            self.decoder = None
        self.key = key
        self.set_behaviours()
        entry = self.session.behaviour_video(key) if key else None
        if entry is None or entry.index is None:
            self.index = None
            self.view.set_image(None)
            self._show_check()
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
        self._show_check()

    def set_behaviours(self) -> None:
        """The behaviours to step through: the study's, the one chosen kept."""
        names = self.session.behaviours.behaviours()
        if [self.behaviour.itemText(i) for i in range(self.behaviour.count())] == names:
            return
        self.behaviour.blockSignals(True)
        chosen = self.behaviour.currentText()
        self.behaviour.clear()
        self.behaviour.addItems(names)
        if chosen in names:
            self.behaviour.setCurrentText(chosen)
        self.behaviour.blockSignals(False)
        self._show_check()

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

    def seek_time(self, t: float) -> None:
        if self.index is None:
            return
        self.seek_frame(int(min(np.searchsorted(self.index.time_s, t), self.index.n_frames - 1)))

    def seek_frame(self, frame: int, from_slider: bool = False) -> None:
        if self.index is None:
            return
        frame = int(min(max(frame, 0), self.index.n_frames - 1))
        if not from_slider:
            self.pause()
        self.current = frame
        if self.decoder is not None:
            self.decoder.request(frame)
        self._after_move()

    def step(self, n: int) -> None:
        self.seek_frame(self.current + n)

    def _after_move(self) -> None:
        t = self.now()
        self.slider.blockSignals(True)
        self.slider.setValue(self.current)
        self.slider.blockSignals(False)
        if self.index is not None:
            self.time_label.setText(f"{format_duration(t)} / {format_duration(self.index.timing().duration_s)}")
        self.moved.emit(t)
        self._show_check()
        self.view.update()

    def _show_frame(self, frame: int, image: QImage) -> None:
        if frame == self.current or self.playing:
            self.view.set_image(image)

    def toggle_play(self) -> None:
        if self.playing:
            self.pause()
        else:
            self.playing = True
            self.play_button.setText("Pause")
            self._timer.start()

    def pause(self) -> None:
        self.playing = False
        self._timer.stop()
        self.play_button.setText("Play")

    def _tick(self) -> None:
        if self.index is None or self.current >= self.index.n_frames - 1:
            self.pause()
            return
        self.current += 1
        if self.decoder is not None:
            self.decoder.request(self.current)
        self._after_move()

    # ------------------------------------------------------------------ bouts
    def bouts(self) -> list[tuple[float, float]]:
        name = self.behaviour.currentText()
        if not self.key or not name:
            return []
        strip = self.session.behaviour_strips(self.key).get(name) or {}
        return [(float(a), float(b)) for a, b in (strip.get("software") or [])]

    def jump(self, direction: int) -> None:
        """Go to the start of the next (or previous) bout of the chosen behaviour."""
        bouts, t = self.bouts(), self.now()
        starts = [a for a, _ in bouts]
        if direction > 0:
            later = [a for a in starts if a > t + 1e-6]
            target = later[0] if later else None
        else:
            here = bout_at(bouts, t)
            earlier = [a for a in starts if a < (bouts[here][0] if here is not None else t) - 1e-6]
            target = earlier[-1] if earlier else None
        if target is not None:
            self.seek_time(target)

    def judge(self, agree: bool) -> None:
        """The person's verdict on the bout on show, then on to the next bout."""
        bouts = self.bouts()
        i = bout_at(bouts, self.now())
        if i is None or not self.key:
            return
        self.session.set_bout_check(self.key, self.behaviour.currentText(), bouts[i][0], agree)
        self.jump(1)
        self._show_check()

    def _show_check(self) -> None:
        bouts = self.bouts()
        name = self.behaviour.currentText()
        i = bout_at(bouts, self.now())
        self.counter.setText(f"bout {i + 1} of {len(bouts)}" if i is not None else
                             f"{len(bouts)} bout{'s' if len(bouts) != 1 else ''}")
        for b in (self.agree_button, self.disagree_button):
            b.setEnabled(i is not None)
        self.prev_bout.setEnabled(bool(bouts))
        self.next_bout.setEnabled(bool(bouts))
        self.check_words.setText(self.session.bout_check_words(self.key, name) if self.key and name else "")
        if i is not None and self.key:
            verdict = self.session.bout_checks(self.key, name).get(f"{bouts[i][0]:.3f}")
            self.agree_button.setText("Yes, it is ✓" if verdict is True else "Yes, it is")
            self.disagree_button.setText("No, it is not ✓" if verdict is False else "No, it is not")

    def keyPressEvent(self, event) -> None:  # noqa: ANN001
        k = event.key()
        if k == Qt.Key.Key_Y:
            self.judge(True)
        elif k == Qt.Key.Key_N:
            self.judge(False)
        elif k == Qt.Key.Key_Space:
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
            frame = self.current
            row = int(np.searchsorted(tracks.frame, frame))
            if row < tracks.n_frames and tracks.frame[row] == frame and tracks.found(i)[row]:
                draw_animal(p, s, tracks.outlines.get(row, i), tracks.point("body_centre", i)[row],
                            tracks.point("nose", i)[row])
        # the behaviours on now, written in the corner of the picture
        t = self.now()
        on = []
        for name, strip in self.session.behaviour_strips(self.key).items():
            if bout_at([(float(a), float(b)) for a, b in (strip.get("software") or [])], t) is not None:
                on.append(name)
        if on:
            from .behaviours_window import behaviour_colours

            colours = behaviour_colours(self.session.behaviours.behaviours())
            corner = self.view.to_widget(0.0, 0.0)  # the picture's top left, in the widget
            p.save()
            p.resetTransform()
            p.setClipping(False)
            x, y = max(corner.x(), 0.0) + 8.0, max(corner.y(), 0.0) + 8.0
            for name in on:
                text = name.capitalize()
                w = p.fontMetrics().horizontalAdvance(text) + 16
                p.fillRect(QRectF(x, y, w, 22), QColor(colours.get(name, "#333333")))
                p.setPen(QColor("#FFFFFF"))
                p.drawText(QRectF(x, y, w, 22), int(Qt.AlignmentFlag.AlignCenter), text)
                x += w + 6
            p.restore()


# ---------------------------------------------------------------------- patterns found without labels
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
            frame = int(min(np.searchsorted(entry.index.time_s, t), entry.index.n_frames - 1))
            row = int(min(np.searchsorted(tracks.time_s, t), tracks.n_frames - 1))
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
    """A short loop of pictures; click to go to that moment in the player."""

    clicked = Signal(str, float)

    def __init__(self, pictures: list[np.ndarray], subject: str, start_s: float, words: str) -> None:
        super().__init__()
        self.frames = [QPixmap.fromImage(to_qimage(p)) for p in pictures]
        self.subject, self.start_s = subject, start_s
        self.at = 0
        self.setFixedSize(CLIP_SIZE, CLIP_SIZE)
        self.setToolTip(words + ". Click to watch it in the player above.")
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
        self.clicked.emit(self.subject, self.start_s)


class GroupBars(QWidget):
    """A pattern's share of time per group: a bar per group (mean), its spread and n."""

    def __init__(self) -> None:
        super().__init__()
        self.rows: list[tuple[str, float, float, int]] = []
        self.setFixedHeight(10)

    def set_rows(self, rows: list[tuple[str, float, float, int]]) -> None:
        self.rows = rows
        self.setFixedHeight(max(len(rows) * 22 + 4, 10))
        self.update()

    def paintEvent(self, event) -> None:  # noqa: ANN001
        from . import theme

        if not self.rows:
            return
        p = QPainter(self)
        t = theme.current()
        top = max(m + sd for _, m, sd, _ in self.rows) or 1.0
        name_w, right = 120, self.width() - 130
        for k, (g, m, sd, n) in enumerate(self.rows):
            y = 2 + 22 * k
            p.setPen(QColor(t.text))
            p.drawText(QRectF(0, y, name_w - 8, 18), int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter),
                       p.fontMetrics().elidedText(g, Qt.TextElideMode.ElideRight, name_w - 10))
            w = (right - name_w) * m / top
            p.fillRect(QRectF(name_w, y + 3, max(w, 1), 12), QColor(t.accent))
            if sd > 0:
                x0, x1 = name_w + (right - name_w) * max(m - sd, 0) / top, name_w + (right - name_w) * (m + sd) / top
                p.setPen(QColor(t.text))
                p.drawLine(int(x0), int(y + 9), int(x1), int(y + 9))
            p.setPen(QColor(t.muted))
            p.drawText(QRectF(right + 6, y, 124, 18), int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
                       f"{100 * m:.1f}% (n = {n})")
        p.end()


class PatternExamples(QWidget):
    """For the pattern chosen: example clips from different recordings, a name for it, and how much
    of their time each group spends in it."""

    watch = Signal(str, float)  # subject, time: show it in the player

    def __init__(self, session: Session) -> None:
        super().__init__()
        self.session = session
        self.clips: list[Clip] = []
        self._generation = 0
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        top = QHBoxLayout()
        top.addWidget(label("Watch pattern", "", wrap=False))
        self.chooser = QComboBox()
        self.chooser.currentIndexChanged.connect(lambda _: self.load())
        top.addWidget(self.chooser, 1)
        lay.addLayout(top)
        self.words = label("", "muted")
        lay.addWidget(self.words)
        self.grid = QGridLayout()
        self.grid.setSpacing(8)
        lay.addLayout(self.grid)
        name_row = QHBoxLayout()
        name_row.addWidget(label("Your name for it", "", wrap=False))
        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("for example: rearing, grooming, turning (from the clips)")
        self.name_edit.editingFinished.connect(self._named)
        name_row.addWidget(self.name_edit, 1)
        lay.addLayout(name_row)
        self.groups_title = label("Share of time in this pattern, per group (mean and spread across animals)",
                                  "muted")
        lay.addWidget(self.groups_title)
        self.bars = GroupBars()
        lay.addWidget(self.bars)

    def refresh(self) -> None:
        rows = self.session.discovery_table()
        self.setVisible(bool(rows))
        given = self.session.pattern_names()
        current = self.chooser.currentData()
        self.chooser.blockSignals(True)
        self.chooser.clear()
        for row in sorted(rows, key=lambda r: (not r["stable"], -r["share"])):  # stable and common first
            j = row["pattern"]
            name = f" ({given[j]})" if j in given else ""
            self.chooser.addItem(f"Pattern {j}{name}: {100 * row['share']:.1f}% of time"
                                 + ("" if row["stable"] else ", did not come back in most fits"), j)
        if current is not None and self.chooser.findData(current) >= 0:
            self.chooser.setCurrentIndex(self.chooser.findData(current))
        self.chooser.blockSignals(False)
        if rows:
            self.load()

    def _clear(self) -> None:
        for c in self.clips:
            c.stop()
            c.deleteLater()
        self.clips = []
        while self.grid.count():
            w = self.grid.takeAt(0).widget()
            if w is not None:
                w.hide()  # at once, not when deleted
                w.deleteLater()

    def load(self) -> None:
        """Pictures of the chosen pattern's examples, made off the window's thread."""
        from vole.behaviour.discover import pattern_examples, pattern_use_by_group

        res = getattr(self.session, "discovery", None)
        j = self.chooser.currentData()
        self._clear()
        if res is None or j is None:
            return
        self.name_edit.setText(self.session.pattern_names().get(int(j), ""))
        examples = pattern_examples(res, int(j) - 1)
        names = dict(self.session.behaviour_subjects())
        self.words.setText(f"{len(examples)} example{'s' if len(examples) != 1 else ''} from "
                           f"{len({e[0] for e in examples})} recording(s), close to this pattern's typical length; "
                           "click one to watch it in the player." if examples else "No example of this pattern.")
        use = pattern_use_by_group(res, self.session.discovery_groups(), int(j) - 1)
        self.bars.set_rows(use)
        self.groups_title.setVisible(bool(use))
        self._generation += 1
        run = self._generation

        def work() -> list[tuple[str, float, float, list[np.ndarray]]]:
            return [(subj, a, b, clip_pictures(self.session, subj, a, b)) for subj, a, b in examples]

        def done(made: list) -> None:
            if run != self._generation:
                return
            for k, (subj, a, b, pictures) in enumerate(made):
                if not pictures:
                    continue
                clip = Clip(pictures, subj, a, f"{names.get(subj, Path(subj).name)}, {format_duration(a)} to "
                                              f"{format_duration(b)}")
                clip.clicked.connect(self.watch)
                box = QWidget()
                bl = QVBoxLayout(box)
                bl.setContentsMargins(0, 0, 0, 0)
                bl.setSpacing(2)
                bl.addWidget(clip)
                bl.addWidget(label(f"{names.get(subj, Path(subj).name)[:22]}\n{format_duration(a)}", "muted"))
                self.clips.append(clip)
                self.grid.addWidget(box, k // 3, k % 3, Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)

        run_in_thread(work, done, lambda exc, _tb: self.words.setText(f"The examples could not be shown: {exc}"))

    def _named(self) -> None:
        j = self.chooser.currentData()
        if j is not None and self.name_edit.text().strip() != self.session.pattern_names().get(int(j), ""):
            self.session.set_pattern_name(int(j), self.name_edit.text())
            self.refresh()


__all__ = ["BehaviourPlayer", "PatternExamples", "bout_at", "clip_pictures"]

