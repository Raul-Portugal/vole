"""Analysing the session's videos as a batch in the results folder, so the queue survives pausing,
closing the window and a crash (``vole.batch`` on the project database)."""

from __future__ import annotations

import multiprocessing as mp
import time
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, QTimer, Signal

from .jobs import Job
from .runner import STALL_S, default_workers

CRASHED = ("The analysis of this video stopped unexpectedly (the worker ended with code {code}). The "
           "other videos are not affected. Try this video again; if it stops again, the file may be "
           "damaged.")
STALLED = ("The analysis of this video made no progress for {minutes:.0f} minutes and was stopped. The "
           "other videos are not affected. The file may be damaged; try converting it or analysing it "
           "again.")
REQUEUE_S = 60.0  # after a crash of the whole program, a run silent this long is queued again (a live
# worker says it is alive every 20 s)
PROJECT_NAME = "Vole study"


class BatchRunner(QObject):
    """Same signals as :class:`vole.app.runner.JobRunner`: ``progress``, ``done`` (with the files
    written), ``failed``, ``cancelled`` (paused before it finished: it stays in the queue, and
    :meth:`start` with the same jobs carries on with it) and ``all_finished``.

    A video already analysed with exactly the same settings by this version is not analysed
    again: its ``done`` comes at once with the earlier files (:attr:`reused` counts them).
    Waiting analyses in the folder that these jobs do not ask for (older settings) are
    cancelled. A worker that crashes, or makes no progress for ``stall_s`` seconds, fails the
    video it was on; the other videos continue with a new worker.
    """

    progress = Signal(str, float)
    done = Signal(str, dict)
    failed = Signal(str, str)
    cancelled = Signal(str)
    all_finished = Signal()

    def __init__(self, max_workers: int | None = None, parent: QObject | None = None,
                 stall_s: float = STALL_S, poll_ms: int = 300, target: Any = None) -> None:
        super().__init__(parent)
        self.stall_s = stall_s
        self._fixed_workers = max_workers  # None: decided at each start from the machine and the videos
        self.max_workers = max_workers or default_workers()
        self._target = target  # the worker function (vole.batch.worker_process); replaceable for tests
        self._ctx = mp.get_context("spawn")
        self._project: Any = None
        self._stop: Any = None
        self._runs: dict[str, int] = {}  # job key -> run id
        self._refused: dict[str, str] = {}  # job key -> why it could not be queued
        self._workers: dict[str, Any] = {}  # worker id -> Process
        self._reported: set[str] = set()
        self._last: dict[str, tuple[float, float]] = {}  # key -> (progress, when it last changed)
        self.reused = 0
        self._recovered = time.monotonic()
        self._timer = QTimer(self)
        self._timer.setInterval(poll_ms)
        self._timer.timeout.connect(self.poll)

    @property
    def busy(self) -> bool:
        return self._timer.isActive()

    @property
    def paused(self) -> bool:
        return self._stop is not None and self._stop.is_set()

    def start(self, jobs: list[Job], indexes: dict[str, Any] | None = None) -> None:
        """Queue the jobs (all with the same ``out_dir``: the project folder) and start workers.
        ``indexes`` maps a job key to its video's ``VideoIndex`` if already built (saves reading
        every video again)."""
        from vole.arena import Arena
        from vole.batch import open_project, recover, request
        from vole.measures import AssayDefinition

        if self.busy:
            raise RuntimeError("an analysis is already running")
        folders = {str(j.out_dir) for j in jobs}
        if len(folders) > 1:
            raise ValueError("all videos of a batch are saved in one results folder")
        if not jobs:
            self.all_finished.emit()
            return
        self._close_project()
        if not self._fixed_workers:  # free memory now, and no more workers than videos
            self.max_workers = default_workers(len(jobs), pose=any((j.points or {}).get("pose_model") for j in jobs))
        self._project = open_project(working_folder(folders.pop()), PROJECT_NAME)
        recover(self._project, REQUEUE_S)
        indexes = indexes or {}
        self._runs, self._refused = {}, {}
        for j in jobs:
            try:
                self._runs[j.key] = request(self._project, j.video, Arena.from_dict(j.arena),
                                            AssayDefinition.from_dict(j.definition), j.polarity,
                                            j.animal_length_cm, index=indexes.get(j.key),
                                            same_tracking=True, points=j.points,
                                            n_animals=j.n_animals)  # the session measures again
            except Exception as exc:  # noqa: BLE001 - the video (moved, unreadable) fails, the rest run
                from .jobs import plain_error

                self._refused[j.key] = plain_error(exc, Path(j.video).name)
        wanted = set(self._runs.values())
        for run in self._project.list_runs(status="queued"):
            if run.id not in wanted:
                self._project.cancel_run(run.id)  # asked for with settings no longer in use
        self.reused = sum(self._project.get_run(r).status == "done" for r in wanted)
        self._reported, self._last = set(), {}
        self._stop = self._ctx.Event()
        self._workers = {}
        self._timer.start()
        for key, message in self._refused.items():
            self.failed.emit(key, message)
        self.poll()

    def cancel(self) -> None:
        """Pause: videos being analysed stop at their next frame and go back to the queue with
        the waiting ones."""
        if self._stop is not None:
            self._stop.set()

    def _launch(self) -> None:
        from vole.batch import worker_process
        from vole.project.store import new_worker_id

        waiting = sum(self._project.get_run(r).status == "queued" for r in self._runs.values())
        while waiting > 0 and len(self._workers) < self.max_workers:
            wid = new_worker_id()
            proc = self._ctx.Process(target=self._target or worker_process,
                                     args=(str(self._project.path), wid, self._stop), daemon=True)
            proc.start()
            self._workers[wid] = proc
            waiting -= 1

    def _fail_runs_of(self, wid: str, message: str) -> None:
        for run_id in self._runs.values():
            run = self._project.get_run(run_id)
            if run.status == "running" and run.worker_id == wid:
                self._project.fail_run(run_id, message, wid)

    def poll(self) -> None:
        """Report what changed in the queue, notice crashed or stuck workers, start new ones."""
        if self._project is None or self._stop is None:
            return
        from vole.batch import run_files

        now = time.monotonic()
        for wid, proc in list(self._workers.items()):
            if not proc.is_alive():
                proc.join(0.1)
                if proc.exitcode not in (0, None):
                    self._fail_runs_of(wid, CRASHED.format(code=proc.exitcode))
                del self._workers[wid]
        for key, run_id in self._runs.items():
            if key in self._reported:
                continue
            run = self._project.get_run(run_id)
            if run.status == "running":
                p, since = self._last.get(key, (-1.0, now))
                if run.progress != p:
                    self._last[key] = (run.progress, now)
                    self.progress.emit(key, float(run.progress))
                elif now - since > self.stall_s and run.worker_id in self._workers:
                    proc = self._workers.pop(run.worker_id)
                    proc.terminate()
                    proc.join(2.0)
                    self._project.fail_run(run_id, STALLED.format(minutes=self.stall_s / 60), run.worker_id)
                    run = self._project.get_run(run_id)
            if run.status == "done":
                self._reported.add(key)
                self.done.emit(key, {k: str(v) for k, v in run_files(self._project, run).items()})
            elif run.status == "failed":
                self._reported.add(key)
                self.failed.emit(key, run.error or "The analysis failed; no reason was recorded.")
            elif run.status == "cancelled":
                self._reported.add(key)
                self.cancelled.emit(key)
        stopping = self._stop.is_set()
        if not stopping:
            if now - self._recovered > 10.0:  # a worker of an earlier, crashed window fell silent
                from vole.batch import recover

                recover(self._project, REQUEUE_S)
                self._recovered = now
            self._launch()
        if not self._workers:
            left = [k for k in self._runs if k not in self._reported]
            if stopping or not left:
                for k in left:  # paused: still in the queue for next time
                    self._reported.add(k)
                    self.cancelled.emit(k)
                self._timer.stop()
                self.all_finished.emit()

    def _close_project(self) -> None:
        if self._project is not None:
            self._project.close()
            self._project = None

    def shutdown(self) -> None:
        """Stop all workers (the window is closing); their videos go back to the queue."""
        self.cancel()
        for proc in self._workers.values():
            proc.join(5.0)
            if proc.is_alive():
                proc.terminate()
        self._workers = {}
        self._timer.stop()
        self._close_project()


WORKING_DIR = "vole_files"


def working_folder(results: str | Path) -> Path:
    """Where Vole keeps its own files for a results folder: ``vole_files`` inside it, or the results
    folder itself when it already holds them (made before this layout)."""
    from pathlib import Path as _P

    results = _P(results)
    if (results / "project.sqlite").exists():
        return results
    return results / WORKING_DIR
