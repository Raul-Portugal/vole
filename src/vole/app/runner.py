"""Runs analysis jobs in worker processes and reports back to the window through a timer."""

from __future__ import annotations

import multiprocessing as mp
import os
import queue as queue_module
from typing import Any

from PySide6.QtCore import QObject, QTimer, Signal

from .jobs import Job, run_job


def default_workers() -> int:
    """How many videos to analyse at once: half the processor cores, at most four."""
    return max(1, min(4, (os.cpu_count() or 2) // 2))


class JobRunner(QObject):
    """Starts one worker process per video (a few at a time) and relays their messages.

    Signals carry the job key. A worker that dies without saying why (a crash) is reported as
    an error for its video; the other videos carry on.
    """

    progress = Signal(str, float)
    done = Signal(str, dict)
    failed = Signal(str, str)
    cancelled = Signal(str)
    all_finished = Signal()

    def __init__(self, max_workers: int | None = None, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.max_workers = max_workers or default_workers()
        self._ctx = mp.get_context("spawn")
        self._queue: Any = None
        self._cancel: Any = None
        self._waiting: list[Job] = []
        self._running: dict[str, Any] = {}  # key -> Process
        self._reported: set[str] = set()
        self._grace: dict[str, int] = {}
        self._timer = QTimer(self)
        self._timer.setInterval(100)
        self._timer.timeout.connect(self.poll)

    @property
    def busy(self) -> bool:
        return bool(self._waiting or self._running)

    def start(self, jobs: list[Job]) -> None:
        if self.busy:
            raise RuntimeError("an analysis is already running")
        self._queue = self._ctx.Queue()
        self._cancel = self._ctx.Event()
        self._waiting = list(jobs)
        self._reported = set()
        self._launch()
        self._timer.start()

    def cancel(self) -> None:
        """Stop everything: running videos stop at their next frame, waiting ones never start."""
        if self._cancel is not None:
            self._cancel.set()
        for job in self._waiting:
            self._reported.add(job.key)
            self.cancelled.emit(job.key)
        self._waiting = []

    def _launch(self) -> None:
        while self._waiting and len(self._running) < self.max_workers:
            job = self._waiting.pop(0)
            proc = self._ctx.Process(target=run_job, args=(job, self._queue, self._cancel), daemon=True)
            proc.start()
            self._running[job.key] = proc

    def poll(self) -> None:
        """Read every waiting message, notice crashed workers, start the next videos."""
        while True:
            try:
                kind, key, payload = self._queue.get_nowait()
            except (queue_module.Empty, OSError, EOFError, ValueError):
                break
            if kind == "progress":
                self.progress.emit(key, float(payload))
            elif key not in self._reported:
                self._reported.add(key)
                if kind == "done":
                    self.done.emit(key, dict(payload))
                elif kind == "error":
                    self.failed.emit(key, str(payload))
                else:
                    self.cancelled.emit(key)
        for key, proc in list(self._running.items()):
            if proc.is_alive():
                continue
            proc.join(0.1)
            if key not in self._reported:
                # messages can trail the exit by a moment: look once more before calling it a crash
                grace = self._grace.get(key, 0)
                if proc.exitcode == 0 and grace < 20:
                    self._grace[key] = grace + 1
                    continue
                self._reported.add(key)
                self.failed.emit(key, (
                    f"The analysis of this video stopped unexpectedly (the worker ended with code "
                    f"{proc.exitcode}). The other videos are not affected. Try this video again; if "
                    "it stops again, the file may be damaged."))
            del self._running[key]
        self._launch()
        if not self.busy:
            self._timer.stop()
            self.all_finished.emit()

    def shutdown(self) -> None:
        """Stop all workers at once (the window is closing)."""
        self.cancel()
        for proc in self._running.values():
            proc.join(2.0)
            if proc.is_alive():
                proc.terminate()
        self._running = {}
        self._timer.stop()
