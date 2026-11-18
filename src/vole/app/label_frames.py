"""Label frames and train a pose model.

One proposed frame at a time (frames that look different from each other, or, once a model is in
use, the frames it is least sure of with its guesses). A click places the current point and moves
to the next; right-click or N says the point cannot be seen; a placed point can be dragged. Every
change is stored at once through the session (``Session.set_frame_label``), which saves the label set
in the results folder. Training runs in its own process (``vole.pose.train.train_job``)."""

from __future__ import annotations

import multiprocessing as mp
import queue as queue_module
import time
from typing import Any

import numpy as np
from PySide6.QtCore import QObject, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QImage, QKeyEvent, QMouseEvent, QPainter, QPen
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from .pose_dialogs import model_words
from .session import Session
from .threads import FrameDecoder, run_in_thread
from .widgets import FrameView, card, label

PRESET_WORDS = {
    "mouse_5": "5 points: nose, ears, body centre, tail base",
    "mouse_4": "4 points: nose, ears, tail base",
    "mouse_topview_8": "8 points: nose, ears, neck, body centre, hips, tail base",
}
STEPS = (500, 1000, 2000, 4000)
DEFAULT_STEPS = 2000
MIN_FRAMES = 20
PROPOSE_N = 20
POINT_COLOURS = ("#FF5A5F", "#FFB400", "#3DDC97", "#3FA7FF", "#C77DFF", "#FF7AC6", "#9BE564", "#FFFFFF")
INSTRUCTION = ("Click where the highlighted point is; the next point is highlighted after each click. "
               "If a point cannot be seen, right-click or press N. Drag a placed point to move it.")
TIME_WORDS = ("About 20 minutes for 2000 steps on a laptop without a graphics card (measured); fewer "
              "steps are quicker, the model less exact. You can close this window meanwhile: training "
              "goes on.")


def point_words(name: str) -> str:
    return name.replace("_", " ")


def count_words(n: int) -> str:
    return f"{n} frame{'s' if n != 1 else ''} labelled (label at least {MIN_FRAMES}; 100 or more is better)"


# ---------------------------------------------------------------------------- training process
class TrainRunner(QObject):
    """Runs ``target(request, queue, cancel)`` (``vole.pose.train.train_job``) in a separate process
    and relays its messages."""

    progress = Signal(int, int, float)
    done = Signal(str, dict)
    failed = Signal(str)

    def __init__(self, parent: QObject | None = None, target: Any = None) -> None:
        super().__init__(parent)
        if target is None:
            from vole.pose.train import train_job

            target = train_job
        self._target = target
        self._ctx = mp.get_context("spawn")
        self._proc: Any = None
        self._queue: Any = None
        self._cancel: Any = None
        self._finished = True
        self._timer = QTimer(self)
        self._timer.setInterval(200)
        self._timer.timeout.connect(self.poll)

    @property
    def busy(self) -> bool:
        return not self._finished

    def start(self, request: dict) -> None:
        if self.busy:
            raise RuntimeError("a training is already running")
        self._queue = self._ctx.Queue()
        self._cancel = self._ctx.Event()
        self._proc = self._ctx.Process(target=self._target, args=(request, self._queue, self._cancel),
                                       daemon=True)
        self._finished = False
        self._proc.start()
        self._timer.start()

    def cancel(self) -> None:
        """Ask the training to stop; it still writes the model trained so far."""
        if self._cancel is not None:
            self._cancel.set()

    def poll(self) -> None:
        if self._finished:
            return
        dead = self._proc is not None and not self._proc.is_alive()
        while True:
            try:  # once the process has ended, wait a little for messages still in the pipe
                msg = self._queue.get(timeout=0.5) if dead else self._queue.get_nowait()
            except (queue_module.Empty, EOFError, OSError):
                break
            if msg[0] == "progress":
                self.progress.emit(int(msg[1]), int(msg[2]), float(msg[3]))
            elif msg[0] in ("done", "failed"):
                self._finish()
                if msg[0] == "done":
                    self.done.emit(str(msg[1]), dict(msg[2]))
                else:
                    self.failed.emit(str(msg[1]))
                return
        if dead:
            self._finish()
            self.failed.emit("Training stopped unexpectedly: the training process ended without a model.")

    def _finish(self) -> None:
        self._finished = True
        self._timer.stop()
        if self._proc is not None:
            self._proc.join(5)
            self._proc = None

    def shutdown(self) -> None:
        """Stop a running training at once (the window is closing for good)."""
        if self._proc is not None and self._proc.is_alive():
            self.cancel()
            self._proc.join(10)
            if self._proc.is_alive():
                self._proc.terminate()
        self._finish()


# ---------------------------------------------------------------------------- the picture
class LabelView(FrameView):
    """A frame on which points are placed: a left click (released where pressed) emits ``picked``;
    pressing on a placed point and dragging emits ``dragged`` and, on release, ``dropped``; a right
    click emits ``skipped``."""

    dragged = Signal(int, float, float)
    dropped = Signal(int)
    skipped = Signal()
    HIT_PX = 10.0

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.handles: np.ndarray = np.zeros((0, 2))  # placed points in picture pixels (NaN: none)
        self._drag: int | None = None
        self.set_picking(True)

    def handle_at(self, pos: QPointF) -> int | None:
        best, best_d = None, self.HIT_PX
        for k, (x, y) in enumerate(self.handles):
            if not np.isfinite(x):
                continue
            w = self.to_widget(float(x), float(y))
            d = float(np.hypot(w.x() - pos.x(), w.y() - pos.y()))
            if d <= best_d:
                best, best_d = k, d
        return best

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.RightButton:
            self.skipped.emit()
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and self.image() is not None:
            k = self.handle_at(event.position())
            if k is not None:
                self._drag = k
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drag is not None:
            x, y = self.to_picture(event.position())
            self.dragged.emit(self._drag, float(x), float(y))
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._drag is not None and event.button() == Qt.MouseButton.LeftButton:
            k, self._drag = self._drag, None
            x, y = self.to_picture(event.position())
            self.dragged.emit(k, float(x), float(y))
            self.dropped.emit(k)
            event.accept()
            return
        super().mouseReleaseEvent(event)


# ---------------------------------------------------------------------------- the window
class LabelFramesDialog(QDialog):
    """Labelling and training. ``proposals``: frames to start with (else they are proposed when the
    window opens). ``train_target``: the training function (tests)."""

    def __init__(self, session: Session, parent=None, proposals: list | None = None,  # noqa: ANN001
                 train_target: Any = None) -> None:
        super().__init__(parent)
        self.session = session
        self.setWindowTitle("Label frames and train a pose model")
        self.resize(1180, 780)
        if session.labels is None:
            session.start_labels("mouse_5")
        self.frames: list = list(proposals or [])
        self.pos = 0
        self.shown: tuple[str, int] | None = None  # the frame whose picture is on screen
        self.xy = np.zeros((0, 2))
        self.state: list[str] = []  # per point: "" not done, "placed", "hidden", "guess"
        self.current: int | None = 0
        self.trained: tuple[str, dict] | None = None
        self._proposing = False
        self._started_at = 0.0
        self._decoders: dict[str, FrameDecoder] = {}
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
        self.view = LabelView()
        self.view.picked.connect(self.click)
        self.view.dragged.connect(self.drag)
        self.view.dropped.connect(lambda _k: self._store())
        self.view.skipped.connect(self.not_visible)
        self.view.overlays.append(self._draw_points)
        left.addWidget(self.view, 1)
        controls = QHBoxLayout()
        self.back_button = QPushButton("◀ Previous frame")
        self.back_button.clicked.connect(lambda: self.go(-1))
        self.forward_button = QPushButton("Next frame ▶")
        self.forward_button.clicked.connect(lambda: self.go(1))
        self.hidden_button = QPushButton("Point not visible (N)")
        self.hidden_button.clicked.connect(self.not_visible)
        self.guess_button = QPushButton("The guesses are right")
        self.guess_button.setToolTip("Keep the model's guesses on this frame as they are")
        self.guess_button.clicked.connect(self.accept_guesses)
        self.clear_button = QPushButton("Clear this frame")
        self.clear_button.clicked.connect(self.clear_frame)
        for w in (self.back_button, self.forward_button, self.hidden_button, self.guess_button, self.clear_button):
            controls.addWidget(w)
        controls.addStretch(1)
        self.zoom_box = QCheckBox("Zoom on the animal")
        self.zoom_box.setChecked(True)
        self.zoom_box.setToolTip("Show the part of the picture around the animal: where it was tracked, or, "
                                 "on a frame without tracking, around the first point you place")
        self.zoom_box.toggled.connect(lambda _on: self._set_zoom())
        controls.addWidget(self.zoom_box)
        left.addLayout(controls)
        self.frame_words = label("", "muted")
        left.addWidget(self.frame_words)
        body.addLayout(left, 1)

        side = QVBoxLayout()
        side.setSpacing(10)
        pts, pl = card(margins=14)
        pl.addWidget(label("Points", "sectionTitle"))
        self.preset_combo = QComboBox()
        self.preset_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.preset_combo.setMinimumContentsLength(12)
        for name, words in PRESET_WORDS.items():
            self.preset_combo.addItem(words, name)
        self.preset_combo.currentIndexChanged.connect(self._preset_changed)
        pl.addWidget(self.preset_combo)
        self.open_button = QPushButton("Open labels…")
        self.open_button.setToolTip("A label set saved by Vole, or a DeepLabCut project's CollectedData .csv")
        self.open_button.clicked.connect(self.open_labels_file)
        pl.addWidget(self.open_button)
        self.point_list = QListWidget()
        self.point_list.itemClicked.connect(self._point_chosen)
        pl.addWidget(self.point_list)
        self.count = label("", "")
        pl.addWidget(self.count)
        self.propose_button = QPushButton("Propose more frames")
        self.propose_button.clicked.connect(self.propose_more)
        pl.addWidget(self.propose_button)
        side.addWidget(pts)

        tr, tl = card(margins=14)
        tl.addWidget(label("Train a model", "sectionTitle"))
        row = QHBoxLayout()
        self.steps_combo = QComboBox()
        for s in STEPS:
            self.steps_combo.addItem(f"{s} steps", s)
        self.steps_combo.setCurrentIndex(STEPS.index(DEFAULT_STEPS))
        row.addWidget(self.steps_combo, 1)
        self.train_button = QPushButton("Train")
        self.train_button.setObjectName("primary")
        self.train_button.clicked.connect(self.train)
        row.addWidget(self.train_button)
        tl.addLayout(row)
        tl.addWidget(label(TIME_WORDS, "muted"))
        self.train_bar = QProgressBar()
        self.train_bar.setRange(0, 1000)
        self.train_bar.setVisible(False)
        tl.addWidget(self.train_bar)
        self.train_words = label("", "muted")
        tl.addWidget(self.train_words)
        row2 = QHBoxLayout()
        self.cancel_train_button = QPushButton("Stop training")
        self.cancel_train_button.setToolTip("Stop now; the model trained so far is kept")
        self.cancel_train_button.clicked.connect(self.cancel_training)
        self.cancel_train_button.setVisible(False)
        self.use_button = QPushButton("Use this model")
        self.use_button.setObjectName("primary")
        self.use_button.clicked.connect(self.use_model)
        self.use_button.setVisible(False)
        row2.addWidget(self.cancel_train_button)
        row2.addStretch(1)
        row2.addWidget(self.use_button)
        tl.addLayout(row2)
        side.addWidget(tr)
        side.addStretch(1)
        holder = QWidget()
        holder.setLayout(side)
        holder.setMaximumWidth(332)
        scroll = QScrollArea()  # the side panel grows while training: it scrolls rather than squeezes
        self.side_scroll = scroll
        scroll.setWidget(holder)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFixedWidth(348)
        body.addWidget(scroll)
        root.addLayout(body, 1)

        bottom = QHBoxLayout()
        self.status = label("", "muted")
        bottom.addWidget(self.status, 1)
        self.close_button = QPushButton("Close")
        self.close_button.clicked.connect(self.close)
        bottom.addWidget(self.close_button)
        root.addLayout(bottom)

        for w in (self.back_button, self.forward_button, self.hidden_button, self.guess_button, self.clear_button,
                  self.zoom_box, self.preset_combo, self.open_button, self.point_list, self.propose_button,
                  self.steps_combo, self.train_button, self.cancel_train_button, self.use_button,
                  self.close_button):
            w.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self.trainer = TrainRunner(self, target=train_target)
        self.trainer.progress.connect(self._train_progress)
        self.trainer.done.connect(self._train_done)
        self.trainer.failed.connect(self._train_failed)
        session.changed.connect(self._session_changed)

        self._show_skeleton()
        if self.frames:
            self._show_pos()
        else:
            self._refresh()
            self.propose_more()

    # ------------------------------------------------------------------ skeleton
    @property
    def points(self) -> list[str]:
        return list(self.session.labels.skeleton.points) if self.session.labels is not None else []

    def _show_skeleton(self) -> None:
        sk = self.session.labels.skeleton
        self.preset_combo.blockSignals(True)
        i = self.preset_combo.findData(sk.name)
        if i < 0:
            self.preset_combo.addItem(f"{len(sk.points)} points: " + ", ".join(point_words(p) for p in sk.points),
                                      sk.name)
            i = self.preset_combo.count() - 1
        self.preset_combo.setCurrentIndex(i)
        self.preset_combo.blockSignals(False)
        has = bool(self.session.labels.frames)
        self.preset_combo.setEnabled(not has)
        self.preset_combo.setToolTip("The points cannot be changed once frames are labelled with them" if has else "")
        if self.frames:
            self._load_frame_state()

    def _preset_changed(self) -> None:
        name = self.preset_combo.currentData()
        if name not in PRESET_WORDS:
            return
        try:
            self.session.start_labels(name)
        except ValueError as exc:
            self.status.setText(str(exc).capitalize() + ".")
            self._show_skeleton()
            return
        self._show_skeleton()
        self._refresh()

    def open_labels_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open labels", "", "Vole labels (*.json);;DeepLabCut labels (CollectedData_*.csv);;All files (*)")
        if path:
            self.open_labels(path)

    def open_labels(self, path: str) -> bool:
        try:
            self.session.open_labels(path)
        except (OSError, ValueError, KeyError) as exc:
            self.status.setText(f"These labels could not be opened: {exc}")
            return False
        self.status.setText(f"Opened {self.session.labels.n_labelled()} labelled frames.")
        self._show_skeleton()
        self._refresh()
        return True

    # ------------------------------------------------------------------ frames
    def current_proposal(self):  # noqa: ANN201 - Proposal | None
        return self.frames[self.pos] if self.frames and 0 <= self.pos < len(self.frames) else None

    def _decoder(self, video: str) -> FrameDecoder:
        dec = self._decoders.get(video)
        if dec is None:
            entry = self.session.video(video)
            dec = FrameDecoder(entry.path if entry else video, entry.index if entry else None, self)
            dec.frame_ready.connect(lambda f, img, v=video: self._show_frame(v, f, img))
            dec.start()
            self._decoders[video] = dec
        return dec

    def _show_pos(self) -> None:
        p = self.current_proposal()
        if p is None:
            self._refresh()
            return
        self._load_frame_state()
        if not self._closed:
            self._decoder(p.video).request(p.frame)
        self._refresh()

    def _show_frame(self, video: str, frame: int, image: QImage) -> None:
        p = self.current_proposal()
        if p is None or (p.video, p.frame) != (video, frame):
            return  # asked for earlier: the user has moved on
        self.shown = (video, frame)
        self.view.set_image(image)
        self._set_zoom()
        self._refresh()

    def ready(self) -> bool:
        p = self.current_proposal()
        return p is not None and self.shown == (p.video, p.frame) and not self._closed

    def go(self, step: int) -> None:
        new = min(max(self.pos + step, 0), len(self.frames) - 1)
        if self.frames and new != self.pos:
            self.pos = new
            self._show_pos()

    def propose_more(self) -> None:
        if self._proposing:
            return
        self._proposing = True
        self.status.setText("Choosing frames to label…")
        self._refresh()
        known = {(p.video, p.frame) for p in self.frames}

        def work() -> list:
            return self.session.propose_frames(PROPOSE_N)

        def got(new: list) -> None:
            self._proposing = False
            fresh = [p for p in new if (p.video, p.frame) not in known]
            first = len(self.frames)
            self.frames.extend(fresh)
            guessed = any(p.guess is not None for p in fresh)
            self.status.setText(
                f"{len(fresh)} more frames to label" + (", the ones the model is least sure of, with its guesses."
                                                       if guessed else ", chosen to look different from each other.")
                if fresh else "No more frames to propose.")
            if fresh:
                self.pos = first
                self._show_pos()
            else:
                self._refresh()

        def failed(exc: BaseException, _tb: str) -> None:
            self._proposing = False
            self.status.setText(f"Frames could not be proposed: {exc}")
            self._refresh()

        run_in_thread(work, got, failed)

    # ------------------------------------------------------------------ points on this frame
    def _load_frame_state(self) -> None:
        n = len(self.points)
        self.xy = np.full((n, 2), np.nan)
        self.state = [""] * n
        p = self.current_proposal()
        if p is None:
            self.current = None
            return
        done = self.session.labelled_frame(p.video, p.frame)
        if done is not None:
            self.xy = np.array(done.xy, float).reshape(n, 2)
            self.state = ["placed" if np.isfinite(self.xy[k]).all() else "hidden" for k in range(n)]
            self.current = None
        else:
            guess = None if p.guess is None else np.asarray(p.guess, float)
            if guess is not None and guess.shape == (n, 2):
                for k in range(n):
                    if np.isfinite(guess[k]).all():
                        self.xy[k], self.state[k] = guess[k], "guess"
            self.current = 0
        self.view.handles = self.xy

    def _next_point(self, after: int) -> int | None:
        n = len(self.state)
        for k in list(range(after + 1, n)) + list(range(0, after + 1)):
            if self.state[k] in ("", "guess"):
                return k
        return None

    def click(self, x: float, y: float) -> None:
        """The user clicked (x, y) picture pixels: the current point goes there."""
        if not self.ready() or self.current is None:
            return
        k = self.current
        self.xy[k] = (x, y)
        self.state[k] = "placed"
        self.current = self._next_point(k)
        self._store()
        if self.view._view is None:  # not zoomed yet: now it is known where the animal is
            self._set_zoom()

    def not_visible(self) -> None:
        if not self.ready() or self.current is None:
            return
        k = self.current
        self.xy[k] = (np.nan, np.nan)
        self.state[k] = "hidden"
        self.current = self._next_point(k)
        self._store()

    def drag(self, k: int, x: float, y: float) -> None:
        if not self.ready() or not (0 <= k < len(self.state)):
            return
        self.xy[k] = (x, y)
        self.state[k] = "placed"
        if self.current == k:
            self.current = self._next_point(k)
        self.view.update()

    def accept_guesses(self) -> None:
        if not self.ready():
            return
        self.state = ["placed" if s == "guess" else s for s in self.state]
        self._store()
        if self.pos < len(self.frames) - 1:
            self.go(1)

    def clear_frame(self) -> None:
        p = self.current_proposal()
        if p is None:
            return
        self.session.remove_frame_label(p.video, p.frame)
        n = len(self.points)
        self.xy, self.state, self.current = np.full((n, 2), np.nan), [""] * n, 0
        self.view.handles = self.xy
        self._refresh()

    def _store(self) -> None:
        """Hand this frame's points to the session (saved at once). Guesses not yet accepted are not stored."""
        p = self.current_proposal()
        if p is None or not any(s in ("placed", "hidden") for s in self.state):
            self._refresh()
            return
        out = np.where(np.array([s == "placed" for s in self.state])[:, None], self.xy, np.nan)
        self.session.set_frame_label(p.video, p.frame, out)
        self._refresh()

    def _point_chosen(self, item: QListWidgetItem) -> None:
        self.current = self.point_list.row(item)
        self._refresh()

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

    # ------------------------------------------------------------------ zoom
    def _animal_centre(self) -> tuple[float, float] | None:
        p = self.current_proposal()
        if p is None:
            return None
        ok = np.isfinite(self.xy).all(axis=1)
        if ok.any():
            c = self.xy[ok].mean(axis=0)
            return float(c[0]), float(c[1])
        r = self.session.results.get(p.video)
        if r is not None and r.tracks is not None:
            row = int(np.searchsorted(r.tracks.frame, p.frame))
            if row < len(r.tracks.frame) and int(r.tracks.frame[row]) == p.frame:
                c = r.tracks.point("body_centre")[row]
                if np.isfinite(c).all():
                    return float(c[0]), float(c[1])
        return None

    def _set_zoom(self) -> None:
        img = self.view.image()
        if img is None:
            return
        centre = self._animal_centre() if self.zoom_box.isChecked() else None
        if centre is None:
            self.view.set_view(None)
            return
        w, h = img.width(), img.height()
        side = max(160.0, 0.45 * min(w, h))
        sw, sh = min(side * 1.4, w), min(side, h)
        x0 = min(max(centre[0] - sw / 2, 0.0), w - sw)
        y0 = min(max(centre[1] - sh / 2, 0.0), h - sh)
        self.view.set_view(QRectF(x0, y0, sw, sh))

    # ------------------------------------------------------------------ drawing and words
    def _draw_points(self, p: QPainter, s: float) -> None:
        if not self.ready():
            return
        f = QFont(self.font())
        f.setPointSizeF(9.0 / s)
        p.setFont(f)
        for k, name in enumerate(self.points):
            if k >= len(self.state) or self.state[k] not in ("placed", "guess"):
                continue
            x, y = self.xy[k]
            colour = QColor(POINT_COLOURS[k % len(POINT_COLOURS)])
            r = (6.0 if k == self.current else 4.5) / s
            p.setPen(QPen(QColor(0, 0, 0, 220), 2.0 / s))
            if self.state[k] == "guess":
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawEllipse(QPointF(x, y), r + 1.0 / s, r + 1.0 / s)
                pen = QPen(colour, 2.0 / s, Qt.PenStyle.DashLine)
                p.setPen(pen)
                p.drawEllipse(QPointF(x, y), r, r)
            else:
                p.setBrush(colour)
                p.drawEllipse(QPointF(x, y), r, r)
            p.setPen(QColor(0, 0, 0, 220))
            p.drawText(QPointF(x + r + 3.0 / s, y + 1.0 / s), point_words(name))
            p.setPen(colour)
            p.drawText(QPointF(x + r + 2.0 / s, y), point_words(name))
        p.setBrush(Qt.BrushStyle.NoBrush)

    def _refresh(self) -> None:
        if self._closed:
            return
        self.view.handles = self.xy
        self.point_list.blockSignals(True)
        self.point_list.clear()
        for k, name in enumerate(self.points):
            st = self.state[k] if k < len(self.state) else ""
            words = {"placed": "placed", "hidden": "not visible", "guess": "model's guess", "": ""}[st]
            item = QListWidgetItem(f"{point_words(name)}" + (f"  —  {words}" if words else ""))
            sw = QColor(POINT_COLOURS[k % len(POINT_COLOURS)])
            item.setData(Qt.ItemDataRole.DecorationRole, sw)
            self.point_list.addItem(item)
        rows = max(self.point_list.count(), 1)
        self.point_list.setFixedHeight(rows * max(self.point_list.sizeHintForRow(0), 20) + 8)
        if self.current is not None and self.current < self.point_list.count():
            self.point_list.setCurrentRow(self.current)
        else:
            self.point_list.clearSelection()
            self.point_list.setCurrentRow(-1)
        self.point_list.blockSignals(False)
        n = self.session.labels.n_labelled() if self.session.labels is not None else 0
        self.count.setText(count_words(n))
        p = self.current_proposal()
        if p is None:
            self.frame_words.setText("Choosing frames to label…" if self._proposing else
                                     "No frames to label. Press Propose more frames.")
        else:
            entry = self.session.video(p.video)
            name = entry.name if entry else p.video
            t = ""
            if entry is not None and entry.index is not None and p.frame < len(entry.index.time_s):
                from .session import format_duration

                t = f" at {format_duration(float(entry.index.time_s[p.frame]))}"
            if self.current is not None and self.current < len(self.points):
                doing = f"Now: {point_words(self.points[self.current])}."
            elif any(s == "placed" for s in self.state):
                doing = "All points done. Drag a point to move it, or go to the next frame (Right arrow)."
            else:
                doing = ""
            self.frame_words.setText(f"Frame {self.pos + 1} of {len(self.frames)} · {name}, frame {p.frame}{t}. "
                                     + doing)
        ready = self.ready()
        self.back_button.setEnabled(self.pos > 0)
        self.forward_button.setEnabled(self.pos < len(self.frames) - 1)
        self.hidden_button.setEnabled(ready and self.current is not None)
        self.guess_button.setVisible(any(s == "guess" for s in self.state))
        self.clear_button.setEnabled(p is not None and self.session.labelled_frame(p.video, p.frame) is not None)
        self.propose_button.setEnabled(not self._proposing)
        busy = self.trainer.busy
        self.train_button.setEnabled(not busy and n >= MIN_FRAMES)
        self.train_button.setToolTip("" if n >= MIN_FRAMES else f"Label at least {MIN_FRAMES} frames first")
        self.steps_combo.setEnabled(not busy)
        self.view.update()

    def _session_changed(self, what: str) -> None:
        if what == "labels" and not self._closed:
            n = self.session.labels.n_labelled() if self.session.labels is not None else 0
            self.count.setText(count_words(n))

    # ------------------------------------------------------------------ training
    def train(self) -> bool:
        steps = int(self.steps_combo.currentData())
        try:
            request = self.session.training_request(steps, name=time.strftime("model_%Y%m%d_%H%M%S"))
        except ValueError as exc:
            self.train_words.setText(str(exc)[0].upper() + str(exc)[1:] + ".")
            return False
        self.trained = None
        self._started_at = time.monotonic()
        self.trainer.start(request)
        self.train_bar.setValue(0)
        self.train_bar.setVisible(True)
        self.cancel_train_button.setVisible(True)
        self.cancel_train_button.setEnabled(True)
        self.use_button.setVisible(False)
        self.train_words.setText("Starting the training…")
        self._refresh()
        self._show_in_side(self.cancel_train_button)
        return True

    def cancel_training(self) -> None:
        self.trainer.cancel()
        self.cancel_train_button.setEnabled(False)
        self.train_words.setText("Stopping… the model trained so far is kept.")

    def _train_progress(self, step: int, total: int, loss: float) -> None:
        self.train_bar.setValue(int(1000 * step / max(total, 1)))
        words = f"Training: step {step} of {total}."
        elapsed = time.monotonic() - self._started_at
        if step >= 5 and elapsed > 5:
            left = elapsed / step * (total - step)
            words += (f" About {left / 60:.0f} minutes left." if left >= 90 else f" About {left:.0f} seconds left.")
        if self.cancel_train_button.isEnabled():
            self.train_words.setText(words)

    def _train_done(self, onnx_path: str, card_: dict) -> None:
        self.trained = (onnx_path, card_)
        self.train_bar.setValue(1000)
        self.cancel_train_button.setVisible(False)
        self.use_button.setVisible(True)
        self.use_button.setEnabled(True)
        self.train_words.setText(f"The model is trained and saved in the results folder: {model_words(card_)} "
                                 "Use it on every video with Use this model.")
        self._refresh()
        self._show_in_side(self.use_button)

    def _show_in_side(self, widget: QWidget) -> None:
        """Scroll the side panel to a button once the panel has been laid out again."""
        QTimer.singleShot(0, lambda: None if self._closed else self.side_scroll.ensureWidgetVisible(widget))

    def _train_failed(self, message: str) -> None:
        self.cancel_train_button.setVisible(False)
        self.train_bar.setVisible(False)
        self.train_words.setText(message)
        self._refresh()

    def use_model(self) -> bool:
        if self.trained is None:
            return False
        try:
            self.session.set_pose_model(self.trained[0])
        except ValueError as exc:
            self.train_words.setText(str(exc))
            return False
        self.use_button.setEnabled(False)
        self.train_words.setText("This model will be used on every video the next time they are analysed "
                                 f"(Run step): {model_words(self.trained[1])}")
        return True

    # ------------------------------------------------------------------ closing
    def shutdown(self) -> None:
        """Stop the picture readers and any training (the application is closing)."""
        if self._closed:
            return
        self._closed = True
        for dec in self._decoders.values():
            dec.stop()
        self.trainer.shutdown()
