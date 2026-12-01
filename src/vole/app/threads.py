"""Work off the window's thread: one-off tasks, and a frame decoder for viewing video."""

from __future__ import annotations

import threading
import traceback
import weakref
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import QObject, QRunnable, QThread, QThreadPool, Signal, Slot
from PySide6.QtGui import QImage

_alive: set[QObject] = set()  # keeps task signal objects alive until they report
_decoders: weakref.WeakSet = weakref.WeakSet()  # every frame decoder made, to stop them all on quitting


class _TaskSignals(QObject):
    done = Signal(object)
    failed = Signal(object, str)


class _Task(QRunnable):
    def __init__(self, fn: Callable[[], Any], signals: _TaskSignals) -> None:
        super().__init__()
        self.fn, self.signals = fn, signals

    def run(self) -> None:
        try:
            value = self.fn()
        except Exception as exc:  # reported to the window, never lost
            self.signals.failed.emit(exc, traceback.format_exc())
        else:
            self.signals.done.emit(value)


def run_in_thread(
    fn: Callable[[], Any],
    on_done: Callable[[Any], None],
    on_error: Callable[[BaseException, str], None] | None = None,
) -> None:
    """Run ``fn`` on a pool thread and call ``on_done(value)`` or ``on_error(exc, tb)`` on the
    window's thread when it finishes."""
    signals = _TaskSignals()
    _alive.add(signals)

    def finish(value: Any) -> None:
        _alive.discard(signals)
        on_done(value)

    def fail(exc: BaseException, tb: str) -> None:
        _alive.discard(signals)
        if on_error is not None:
            on_error(exc, tb)

    signals.done.connect(finish)
    signals.failed.connect(fail)
    QThreadPool.globalInstance().start(_Task(fn, signals))


def busy_tasks() -> int:
    """How many tasks started with :func:`run_in_thread` have not reported yet."""
    return len(_alive)


def to_qimage(rgb: np.ndarray) -> QImage:
    """A QImage that owns a copy of an RGB (or grey) ``uint8`` array."""
    rgb = np.ascontiguousarray(rgb)
    if rgb.ndim == 2:
        h, w = rgb.shape
        return QImage(rgb.data, w, h, w, QImage.Format.Format_Grayscale8).copy()
    h, w, _ = rgb.shape
    return QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()


def stop_background_threads() -> None:
    """Stop every frame decoder still running and let the pool's threads finish.

    A Qt thread still running when the process exits crashes it (seen at the end of the tests).
    """
    for decoder in list(_decoders):
        try:
            if decoder.isRunning():
                decoder.stop()
        except RuntimeError:  # its Qt side is already deleted
            pass
    QThreadPool.globalInstance().waitForDone(10_000)


class FrameDecoder(QThread):
    """Decodes requested frames of one video on its own thread.

    Requests are coalesced: if several arrive while a frame is being decoded, only the newest
    is decoded next, so scrubbing and playback never fall behind.
    """

    frame_ready = Signal(int, QImage)
    failed = Signal(str)

    def __init__(self, path: Path, index: Any = None, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.path, self.index = Path(path), index
        self._wanted: int | None = None
        self._cond = threading.Condition()
        self._stop = False
        _decoders.add(self)

    def request(self, frame: int) -> None:
        with self._cond:
            self._wanted = int(frame)
            self._cond.notify()

    def stop(self) -> None:
        with self._cond:
            self._stop = True
            self._cond.notify()
        self.wait(3000)

    @Slot()
    def run(self) -> None:
        from vole.video import VideoReader

        try:
            reader = VideoReader(self.path, index=self.index)
        except Exception as exc:
            self.failed.emit(f"The video could not be opened for viewing: {exc}")
            return
        with reader:
            while True:
                with self._cond:
                    while self._wanted is None and not self._stop:
                        self._cond.wait()
                    if self._stop:
                        return
                    i, self._wanted = self._wanted, None
                try:
                    img = reader.read(min(max(i, 0), reader.n_frames - 1), "rgb")
                except Exception as exc:
                    self.failed.emit(str(exc))
                    continue
                self.frame_ready.emit(i, to_qimage(img))
