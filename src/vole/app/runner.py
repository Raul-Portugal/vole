"""Runs analysis jobs in worker processes and reports back to the window through a timer."""

from __future__ import annotations

import multiprocessing as mp
import queue as queue_module
import time
from typing import Any

from PySide6.QtCore import QObject, QTimer, Signal

from .jobs import Job, run_job

STALL_S = 600.0  # a worker that reports nothing for this long is taken to hang and is stopped (learning
# the empty arena, measuring and saving send nothing; not yet timed on a one-hour video)


def default_workers(n_videos: int | None = None, pose: bool = False) -> int:
    """How many videos to analyse at once, from the processor threads and free memory
    (``vole.machine.videos_at_once``)."""
    from vole.machine import videos_at_once

    return videos_at_once(n_videos, pose)


class JobRunner(QObject):
    """Starts one worker process per video (a few at a time) and relays their messages.

    Signals carry the job key. A worker that dies without saying why (a crash) is reported as
    an error for its video; the other videos carry on. So is a worker that sends nothing for
    ``stall_s`` seconds (it hangs, for example on a damaged file): it is stopped. A working
    worker reports progress every 200 frames, a few seconds at most.
    """

    progress = Signal(str, float)
    done = Signal(str, dict)
    failed = Signal(str, str)
    cancelled = Signal(str)
    all_finished = Signal()

    def __init__(self, max_workers: int | None = None, parent: QObject | None = None,
                 stall_s: float = STALL_S, target: Any = run_job) -> None:
        super().__init__(parent)
        self.stall_s = stall_s
        self._target = target  # the worker function; replaceable for tests
        self._heard: dict[str, float] = {}  # key -> when the worker last sent anything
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
            proc = self._ctx.Process(target=self._target, args=(job, self._queue, self._cancel), daemon=True)
            proc.start()
            self._heard[job.key] = time.monotonic()
            self._running[job.key] = proc

    def poll(self) -> None:
        """Read every waiting message, notice crashed workers, start the next videos."""
        while True:
            try:
                kind, key, payload = self._queue.get_nowait()
            except (queue_module.Empty, OSError, EOFError, ValueError):
                break
            self._heard[key] = time.monotonic()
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
        now = time.monotonic()
        for key, proc in list(self._running.items()):
            if proc.is_alive() and key not in self._reported and now - self._heard.get(key, now) > self.stall_s:
                proc.terminate()
                proc.join(2.0)
                self._reported.add(key)
                self.failed.emit(key, (
                    f"The analysis of this video made no progress for {self.stall_s / 60:.0f} minutes "
                    "and was stopped. The other videos are not affected. The file may be damaged; "
                    "try converting it or analysing it again."))
                del self._running[key]
                continue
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
