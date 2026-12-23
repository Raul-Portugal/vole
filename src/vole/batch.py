"""Batch runs: many videos, one arena and one assay, kept in a project folder.

Everything about a batch lives in the project database (``vole.project``), so a batch can be
paused, the computer restarted, and the batch resumed where it stopped; only the video being
analysed at that moment is analysed again. The application drives this module; it can also be
run from the command line::

    uv run python -m vole.batch status PROJECT_FOLDER
    uv run python -m vole.batch run PROJECT_FOLDER [--workers 2]

What a batch does:

* :func:`create_batch` registers the videos, saves the arena and queues one analysis per video
  with one complete set of settings (the run record of each says exactly what was asked for).
* :func:`camera_check` compares each video's picture of the empty set-up with the video the
  arena was drawn on, and says by how many pixels the camera or the maze moved. The arena is
  used as drawn on every video, so a shift of a few pixels matters (on the owner's plus-maze
  videos, 3 pixels moved open-arm entries by one of four).
* :func:`run_worker` takes queued analyses one at a time until none is left or it is asked to
  stop; a stopped analysis goes back into the queue.
* :func:`gallery` lists the videos worst first (failed, then least of the test with a position,
  then most marked doubtful), and :func:`write_group_summary` writes one table for the study.
"""

from __future__ import annotations

import math
import os
import shutil
import sqlite3
import threading
import time
import traceback
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .arena import Arena
from .measures import AssayDefinition
from .project import Project
from .project.errors import RunStateError, VideoNotFound
from .project.store import new_worker_id

KIND = "classical"
STALE_S = 300.0  # a running analysis silent this long (its worker died, the computer restarted) is queued again
ALIVE_S = 20.0  # a worker says it is alive this often, whatever the analysis is doing
HEARTBEAT_S = 2.0  # how often a worker reports progress
QUALITY_ASSAY = "quality"  # results rows with the share of the test with a position and marked doubtful
MOVED_PX = 3.0  # a camera or maze shifted by more than this many pixels is reported as moved
CHECK_FRAMES = 15
CHECK_WIDTH = 640
SEARCH_PX = 32  # in the shrunk picture: about 64 pixels of a 1280-wide video
MIN_MATCH = 0.5  # below this the two pictures are not the same set-up


# ----------------------------------------------------------------------------- creating a batch

def _record(arena: Arena, definition: AssayDefinition, polarity: str, animal_length_cm: float,
            arena_id: int, points: dict[str, Any] | None = None, n_animals: int = 1) -> dict[str, Any]:
    from . import __version__

    # the version is part of the request: a newer program analyses the video again rather than
    # reusing what an older one found
    return {"format": "vole-batch-request", "format_version": 1, "arena_id": arena_id,
            "arena": arena.to_dict(), "definition": definition.to_dict(), "polarity": polarity,
            "animal_length_cm": float(animal_length_cm), "version": __version__,
            **({"points": points} if points else {}),
            **({"n_animals": int(n_animals)} if n_animals > 1 else {})}


def open_project(project_dir: str | Path, name: str = "Study") -> Project:
    """The project in ``project_dir``, created if there is none."""
    folder = Path(project_dir)
    return Project.open(folder) if (folder / "project.sqlite").exists() else Project.create(folder, name)


def tracking_key(record: dict[str, Any]) -> dict[str, Any]:
    """The parts of a request that decide what the tracker finds: where it looks (the zones'
    shapes and the scale), which tracker (compartments or not), the animal's look and size, and the
    program's version. Not the measures: the entry rule, the length of the window, the trial start,
    a place-preference box's drug-paired side or a test's formulas change only the arithmetic on the
    same tracks."""
    arena = record.get("arena") or {}
    definition = record.get("definition") or {}
    return {"zones": arena.get("zones"), "layers": arena.get("layers", {}), "px_per_cm": arena.get("px_per_cm"),
            "compartments": definition.get("arena_kind") == "compartments",
            "polarity": record.get("polarity"), "animal_length_cm": record.get("animal_length_cm"),
            "version": record.get("version"), "points": record.get("points"),
            "n_animals": record.get("n_animals", 1),
            # the compartment tracker computes the flow signal only for a test that uses it
            "flow": ((definition.get("immobility_rule") or {}).get("signal") == "flow_residual"),
            # ... and moves the starts to the release only for tail suspension
            "release": definition.get("id") == "tail_suspension"}


def request(project: Project, video: str | Path, arena: Arena, definition: AssayDefinition,
            polarity: str = "dark", animal_length_cm: float = 9.0, index: Any = None,
            same_tracking: bool = False, points: dict[str, Any] | None = None, n_animals: int = 1) -> int:
    """Ask for one analysis of one video and return its run id. If an analysis with exactly these
    settings is already waiting, running or done, that one is returned instead (the newest) and
    nothing is queued. ``index`` is the video's ``VideoIndex`` if it was already built.

    With ``same_tracking`` a finished analysis is reused when only the measures' settings differ
    (:func:`tracking_key`): for a caller that computes the measures again from the tracks, as the
    application does. Its stored measures are then those of the earlier settings."""
    from .video import build_index

    path = Path(video)
    index = index if index is not None else build_index(path)
    video_id = project.add_video(
        path, index.fingerprint, n_frames=index.n_frames, duration_s=float(index.time_s[-1]),
        width=index.width, height=index.height, nominal_fps=index.nominal_fps,
        size_bytes=path.stat().st_size)
    try:
        project.resolve_video(video_id)
    except VideoNotFound:  # the same recording, moved since it was added: follow it
        project.relink_video(video_id, path, index.fingerprint)
    record = _record(arena, definition, polarity, animal_length_cm, _arena_id(project, arena), points, n_animals)
    asked = _already_asked(project, video_id, record)
    if asked is None and same_tracking:
        asked = _already_tracked(project, video_id, record)
    if asked is not None and asked.status == "done" and not run_files(project, asked)["tracks"].is_file():
        asked = None  # its files were deleted or moved: analyse it again
    return asked.id if asked is not None else project.enqueue_run(video_id, KIND, record)


def create_batch(project_dir: str | Path, videos: Iterable[str | Path], arena: Arena,
                 definition: AssayDefinition, polarity: str = "dark", animal_length_cm: float = 9.0,
                 name: str = "Study") -> Project:
    """Open (or create) the project in ``project_dir``, add the videos, save the arena and queue
    one analysis per video. A video that already has an analysis waiting, running or done with
    exactly these settings is not queued again. Returns the open project."""
    project = open_project(project_dir, name)
    for video in videos:
        request(project, video, arena, definition, polarity, animal_length_cm)
    return project


def _arena_id(project: Project, arena: Arena) -> int:
    """The saved arena with this exact definition, saved now if there is none."""
    definition = arena.to_dict()
    for saved in reversed(project.list_arenas()):
        if saved.definition == definition:
            return saved.id
    return project.save_arena(arena.name or "arena", definition)


def _already_asked(project: Project, video_id: int, record: dict[str, Any]) -> Any:
    """The newest run of this video with exactly this request that is waiting, running or done."""
    same = [r for r in project.list_runs(video_id)
            if r.record == record and r.status in ("queued", "running", "done")]
    return same[-1] if same else None


def _already_tracked(project: Project, video_id: int, record: dict[str, Any]) -> Any:
    """The newest finished run of this video whose tracking was done with the same settings."""
    key = tracking_key(record)
    same = [r for r in project.list_runs(video_id) if r.status == "done" and tracking_key(r.record) == key]
    return same[-1] if same else None


# ----------------------------------------------------------------------------- camera check

@dataclass(frozen=True)
class CameraCheck:
    """How far a video's picture is shifted from the reference video's."""

    video: str
    shift_px: tuple[float, float]  # (x, y) in full-size pixels; positive = this video's picture moved right / down
    distance_px: float
    similarity: float  # 0-1: how well the two pictures match at that shift (low: lighting or set-up changed)
    moved: bool
    words: str


def empty_picture(video: str | Path, n_frames: int = CHECK_FRAMES) -> tuple[np.ndarray, float]:
    """The median of ``n_frames`` frames spread over the video (the animal moves, the set-up does
    not), grey, shrunk to about ``CHECK_WIDTH`` pixels wide. Returns it and the shrink factor."""
    from .video import VideoReader

    with VideoReader(video) as reader:
        n = reader.n_frames
        picks = np.linspace(0, n - 1, n_frames + 2)[1:-1].round().astype(int)
        frames = [reader.read(int(i)) for i in picks]
    scale = min(1.0, CHECK_WIDTH / frames[0].shape[1])
    small = [cv2.resize(f, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) for f in frames]
    return np.median(np.stack(small), axis=0).astype(np.float32), scale


def picture_shift(reference: np.ndarray, picture: np.ndarray, search_px: int = SEARCH_PX
                  ) -> tuple[tuple[float, float], float]:
    """Shift of ``picture`` relative to ``reference`` (pixels, sub-pixel) and how well the two
    match at that shift (normalised correlation of their edges, 0-1).

    Only shifts up to ``search_px`` are looked for: a camera knocked or a maze nudged moves the
    picture a little, and a set-up with repeated parts (four identical compartments) would
    otherwise match one compartment over. Anything further off shows as a poor match."""
    def edges(img: np.ndarray) -> np.ndarray:
        g = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 1.5)
        return cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    m = int(search_px)
    ref, pic = edges(reference), edges(picture)
    score = cv2.matchTemplate(pic, ref[m:-m, m:-m], cv2.TM_CCOEFF_NORMED)
    _, best, _, (x, y) = cv2.minMaxLoc(score)

    def refine(lo: float, mid: float, hi: float) -> float:
        d = lo - 2 * mid + hi
        return 0.0 if d >= 0 else 0.5 * (lo - hi) / d
    fx = refine(score[y, x - 1], score[y, x], score[y, x + 1]) if 0 < x < score.shape[1] - 1 else 0.0
    fy = refine(score[y - 1, x], score[y, x], score[y + 1, x]) if 0 < y < score.shape[0] - 1 else 0.0
    return (float(x + fx - m), float(y + fy - m)), float(max(best, 0.0))


def camera_check(reference: str | Path | tuple[np.ndarray, float], video: str | Path,
                 px_per_cm: float | None = None) -> CameraCheck:
    """Compare ``video`` with the reference video (the one the arena was drawn on); pass the
    reference as ``empty_picture(path)`` to compare many videos with it without reading it again.

    This relies on the animal moving about, so that the median picture shows the empty set-up.
    Measured on the owner's videos: the three plus-maze and the three Y-maze videos each agree
    within 0.3 pixels (match 0.97-0.98), a plus-maze video against a Y-maze one is rejected
    (match 0.19). On tail-suspension videos, where the mice hang in place throughout and the
    name cards differ, the answer is not reliable (different parts of the picture gave shifts
    from -8 to +7 pixels)."""
    ref, ref_scale = empty_picture(reference) if not isinstance(reference, tuple) else reference
    pic, scale = empty_picture(video)
    if pic.shape != ref.shape:
        return CameraCheck(Path(video).name, (math.nan, math.nan), math.nan, 0.0, True,
                           "This video's picture has a different size from the video the arena was drawn "
                           "on, so the arena cannot simply be reused: draw it again on this video.")
    (dx, dy), response = picture_shift(ref, pic)
    dx, dy = dx / scale, dy / scale
    dist = float(math.hypot(dx, dy))
    unit = f" ({dist / px_per_cm:.1f} cm)" if px_per_cm else ""
    if response < MIN_MATCH:
        words = ("This video's picture does not match the video the arena was drawn on (different "
                 "lighting, camera or set-up?). Check the arena on this video before trusting its results.")
        moved = True
    elif dist > MOVED_PX:
        words = (f"The camera or the maze has moved by about {dist:.0f} pixels{unit} compared with the "
                 "video the arena was drawn on. Move the arena on this video, or its zone times and "
                 "entries may be off.")
        moved = True
    else:
        words = f"Same position as the video the arena was drawn on (within {max(dist, 0.1):.1f} pixels)."
        moved = False
    return CameraCheck(Path(video).name, (dx, dy), dist, response, moved, words)


# ----------------------------------------------------------------------------- the worker

def _rows(analysis: Any) -> list[dict[str, Any]]:
    """The numeric measures and the quality of one analysis, as project results rows: one set per
    animal. A video with one animal keeps the individual ``"1"``; with one animal per compartment
    each set carries that animal's name, and the quality of the whole video (its worst animal) is
    stored under ``"all"`` beside each animal's own."""
    pairs = analysis.results_by_animal
    several = len(pairs) > 1
    animals = analysis.record.get("animals") or []
    rows = []

    def quality(q: dict, who: str) -> None:
        for k in ("found_share", "doubtful_share"):
            if q.get(k) is not None:
                rows.append({"assay": QUALITY_ASSAY, "measure": k, "individual": who, "value": float(q[k]),
                             "unit": "share", "definition": ""})

    for i, (name, result) in enumerate(pairs):
        who = str(name) if several else "1"
        for m in result.definition.measures:
            if m.id in result.texts:
                continue  # text measures (an order of arm entries) are in the files beside the tracks
            v = result.values.get(m.id)
            rows.append({"assay": result.definition.id, "measure": m.id, "individual": who,
                         "value": None if v is None or not math.isfinite(v) else float(v),
                         "unit": m.unit, "definition": m.definition})
        if several and i < len(animals):
            quality(animals[i].get("quality") or {}, who)
    quality(analysis.record.get("quality", {}), "all" if several else "1")
    return rows


def output_folder(project: Project, video_id: int, run_id: int) -> Path:
    """Each analysis writes into its own folder, so a later analysis of the same video with other
    settings never overwrites the files an earlier one's record points to."""
    video = project.get_video(video_id)
    return project.path / "tracks" / f"{video_id:04d}_{Path(video.abs_path).stem.rstrip(' .')}" / f"run_{run_id:04d}"


def parent_alive() -> bool:
    """False once the program that started this worker has gone (crashed, or killed by the user). A
    worker left behind then puts its video back in the queue and ends, instead of holding it."""
    import multiprocessing as mp

    parent = mp.parent_process()
    return parent is None or parent.is_alive()


class _KeepAlive:
    """Tells the project every ``ALIVE_S`` seconds that a run is still being worked on, from a
    thread with its own database connection, so that slow phases with no progress to report
    (learning the empty arena, measuring, saving a long video) do not look like a dead worker.

    A passing database error (locked by another worker for longer than the wait, a moment of disk or
    network trouble) is tried again at the next beat; only "this run is no longer yours" ends it. It also
    stops beating once the program that started the worker is gone, so the run can be taken back."""

    def __init__(self, project_dir: Path, run_id: int, worker_id: str,
                 alive: Callable[[], bool] = parent_alive) -> None:
        self._stop = threading.Event()
        self.lost = False
        self.orphaned = False
        self._alive = alive
        self._thread = threading.Thread(target=self._beat, args=(project_dir, run_id, worker_id), daemon=True)
        self._thread.start()

    def _beat(self, project_dir: Path, run_id: int, worker_id: str) -> None:
        project: Project | None = None
        try:
            while not self._stop.wait(ALIVE_S):
                if not self._alive():
                    self.orphaned = True
                    return
                try:
                    if project is None:
                        project = Project.open(project_dir)
                    project.heartbeat(run_id, worker_id)
                except RunStateError:
                    self.lost = True
                    return
                except (sqlite3.Error, OSError):
                    if project is not None:  # open again at the next beat
                        try:
                            project.close()
                        except (sqlite3.Error, OSError):
                            pass
                        project = None
        finally:
            if project is not None:
                try:
                    project.close()
                except (sqlite3.Error, OSError):
                    pass

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(5.0)


def run_one(project: Project, run: Any, worker_id: str, stop: Callable[[], bool],
            alive_check: Callable[[], bool] = parent_alive) -> str:
    """Analyse one claimed run. Returns "done", "failed", "stopped" (back in the queue) or
    "lost" (the run was taken back from this worker)."""
    from . import stage as stage_words

    video = project.get_video(run.video_id)
    name = Path(video.abs_path).name
    last = [0.0]
    fraction_now = [0.0]
    lost = [False]

    def store(fraction: float, words: str | None) -> None:
        try:
            project.set_progress(run.id, min(max(fraction, 0.0), 1.0), worker_id, stage=words)
        except RunStateError:
            lost[0] = True
        except (sqlite3.Error, OSError):
            pass  # a passing database problem: the next report tries again; the keep-alive says we live

    def progress(fraction: float) -> bool:
        fraction_now[0] = fraction
        now = time.monotonic()
        if now - last[0] >= HEARTBEAT_S:
            last[0] = now
            store(fraction, stage_words.current())
        return not (stop() or lost[0] or alive.lost or alive.orphaned)

    def new_stage(words: str) -> None:  # stored at once: a change of stage is progress too
        last[0] = time.monotonic()
        store(fraction_now[0], words)

    alive = _KeepAlive(project.path, run.id, worker_id, alive_check)
    stage_words.listen(new_stage)
    try:
        return _run_one(project, run, worker_id, progress, lost, alive, name)
    finally:
        stage_words.listen(None)
        alive.stop()


def run_files(project: Project, run: Any) -> dict[str, Path]:
    """The files a finished analysis wrote (the names ``vole.pipeline.save_analysis`` uses)."""
    folder = output_folder(project, run.video_id, run.id)
    stem = Path(project.get_video(run.video_id).abs_path).stem
    return {"tracks": folder / f"{stem}_tracks.h5", "frames": folder / f"{stem}_frames.csv",
            "measures_long": folder / f"{stem}_measures_long.csv",
            "measures_wide": folder / f"{stem}_measures_wide.csv", "run_record": folder / f"{stem}_run.json"}


def _run_one(project: Project, run: Any, worker_id: str, progress: Callable[[float], bool],
             lost: list[bool], alive: _KeepAlive, name: str) -> str:
    from .pipeline import analyse_video, plain_error, points_kwargs

    rec = run.record
    try:
        path = project.resolve_video(run.video_id)
        arena = Arena.from_dict(rec["arena"])
        analysis = analyse_video(path, arena, AssayDefinition.from_dict(rec["definition"]),
                                 polarity=rec["polarity"], animal_length_cm=rec["animal_length_cm"],
                                 progress=progress, n_animals=int(rec.get("n_animals", 1)),
                                 **points_kwargs(rec.get("points")))
        if lost[0] or alive.lost:
            return "lost"
        if analysis.tracks.attrs.get("cancelled") or alive.orphaned:
            project.release_run(run.id, worker_id)
            return "stopped"
        project.heartbeat(run.id, worker_id)  # still ours? (raises if it was taken back) before writing files
        from .stage import SAVING, set_stage

        set_stage(SAVING)
        out = output_folder(project, run.video_id, run.id)
        paths = _save_whole(analysis, arena, out)
        project.finish_run(run.id, Path(paths["tracks"]).relative_to(project.path).as_posix(),
                           worker_id, results=_rows(analysis))
        return "done"
    except RunStateError:
        return "lost"
    except Exception as exc:  # every failure is recorded against its video, never raised
        try:
            out = output_folder(project, run.video_id, run.id)
            out.mkdir(parents=True, exist_ok=True)
            (out / "analysis_error.txt").write_text(f"{name}\n\n{traceback.format_exc()}", encoding="utf-8")
        except OSError:
            pass
        try:
            project.fail_run(run.id, plain_error(exc, name), worker_id)
        except RunStateError:
            return "lost"
        return "failed"


def _save_whole(analysis: Any, arena: Arena, out: Path) -> dict[str, Path]:
    """Write the analysis into a folder beside ``out`` and give it its name only when every file is
    written, so a crash or a full disk while saving never leaves a finished-looking folder with half its
    files (a later run would have reused it)."""
    from .pipeline import save_analysis

    partial = out.with_name(out.name + ".partial")
    if partial.exists():
        _patiently(shutil.rmtree, partial)
    paths = save_analysis(analysis, arena, partial)
    if out.exists():  # left by an attempt that was taken back (or by an older version): replace it
        _patiently(shutil.rmtree, out)
    _patiently(os.replace, partial, out)
    return {k: out / Path(v).name for k, v in paths.items()}


def _patiently(fn: Callable, *args: Any, tries: int = 10, wait_s: float = 0.5) -> Any:
    """Windows refuses to rename or delete a folder while another program has a file in it open for a moment (the
    virus scanner looking at a new file, the search indexer, OneDrive or Dropbox): try again a few times."""
    for k in range(tries):
        try:
            return fn(*args)
        except PermissionError:
            if k == tries - 1:
                raise
            time.sleep(wait_s)


def run_worker(project_dir: str | Path, stop: Callable[[], bool] | None = None,
               worker_id: str | None = None, max_runs: int | None = None) -> dict[str, int]:
    """Take queued analyses from the project one at a time until none is left, ``stop()`` is
    true, or ``max_runs`` were taken. Safe to run in several processes at once. Returns how
    many analyses ended each way."""
    stop = stop or (lambda: False)
    worker_id = worker_id or new_worker_id()
    counts = {"done": 0, "failed": 0, "stopped": 0, "lost": 0}
    project = Project.open(project_dir)
    try:
        taken = 0
        while not stop() and (max_runs is None or taken < max_runs):
            run = project.claim_next_run(worker_id)
            if run is None:
                break
            taken += 1
            counts[run_one(project, run, worker_id, stop)] += 1
    finally:
        project.close()
    return counts


LOGS_DIR = "logs"


def worker_log(project_dir: str | Path, worker_id: str) -> Path:
    """Where a worker writes what went wrong if it crashes (Python's last words, or the native crash
    report): ``logs/worker_<id>.log`` in the project folder. Removed when the worker ends cleanly with
    nothing in it."""
    return Path(project_dir) / LOGS_DIR / f"worker_{worker_id}.log"


def worker_process(project_dir: str, worker_id: str, stop_event: Any, gpu_lock: Any = None) -> None:
    """Entry point of a worker process started by the application: :func:`run_worker` until the
    queue is empty or ``stop_event`` is set (the analysis in progress then goes back to the queue), or
    the application has gone (then too). ``gpu_lock`` is shared by the batch's workers so that one at a
    time uses the graphics card for learning identity."""
    import faulthandler
    import sys

    from .machine import limit_worker_threads, share_gpu
    from .tracking import OPENCV_THREADS_MAX

    log_path = worker_log(project_dir, worker_id)
    log = None
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log = open(log_path, "w", encoding="utf-8", buffering=1)  # noqa: SIM115
    except OSError:
        pass
    if log is not None:  # started from a windowed program there is no console: keep a crash's words
        sys.stdout = sys.stderr = log
        faulthandler.enable(log)
    else:
        if sys.stdout is None:
            sys.stdout = open(os.devnull, "w")  # noqa: SIM115
        if sys.stderr is None:
            sys.stderr = open(os.devnull, "w")  # noqa: SIM115
    limit_worker_threads(OPENCV_THREADS_MAX)
    share_gpu(gpu_lock)
    checked = [0.0, True]

    def stop() -> bool:
        if stop_event.is_set():
            return True
        now = time.monotonic()
        if now - checked[0] > 2.0:
            checked[0], checked[1] = now, parent_alive()
        return not checked[1]

    run_worker(project_dir, stop=stop, worker_id=worker_id)
    if log is not None:
        faulthandler.disable()
        log.close()
        try:
            if log_path.stat().st_size == 0:
                log_path.unlink()
        except OSError:
            pass


def recover(project: Project, stale_s: float = STALE_S) -> int:
    """Put analyses whose worker died (or whose computer restarted) back in the queue. Call it
    before starting workers on a project. Returns how many were put back."""
    return project.requeue_stale(stale_s)


# ----------------------------------------------------------------------------- what the batch shows

@dataclass(frozen=True)
class Card:
    """One video in the results gallery."""

    video_id: int
    name: str
    status: str  # queued, running, done, failed, cancelled, or "not queued"
    progress: float
    found_share: float | None
    doubtful_share: float | None
    error: str | None
    folder: Path | None  # where its files are (tracks, frames, measures, run record)

    @property
    def summary(self) -> str:
        if self.status == "failed":
            return f"Failed: {self.error or 'no reason recorded'}"
        if self.status != "done":
            return {"queued": "Waiting", "running": f"Analysing ({100 * self.progress:.0f}%)",
                    "cancelled": "Cancelled"}.get(self.status, self.status)
        parts = []
        if self.found_share is not None:
            parts.append(f"position in {100 * self.found_share:.1f}% of the test")
        if self.doubtful_share is not None:
            parts.append(f"{100 * self.doubtful_share:.1f}% marked for a look")
        return "Done: " + ", ".join(parts)


def _latest_run(project: Project, video_id: int) -> Any:
    runs = project.list_runs(video_id)
    return runs[-1] if runs else None


def gallery(project: Project) -> list[Card]:
    """One card per video, worst first: failed, then still to do, then by the share of the test
    without a position, then by the share marked doubtful."""
    cards = []
    for v in project.list_videos():
        run = _latest_run(project, v.id)
        found = doubt = None
        folder = None
        if run is not None and run.status == "done":
            q = {r.measure: r.value for r in project.get_results(run_id=run.id)
                 if r.assay == QUALITY_ASSAY and r.individual in ("1", "all")}
            found, doubt = q.get("found_share"), q.get("doubtful_share")
            folder = output_folder(project, v.id, run.id)
        cards.append(Card(v.id, Path(v.abs_path).name, run.status if run else "not queued",
                          run.progress if run else 0.0, found, doubt, run.error if run else None, folder))
    order = {"failed": 0, "cancelled": 1, "not queued": 1, "queued": 2, "running": 2, "done": 3}
    return sorted(cards, key=lambda c: (order.get(c.status, 1),
                                        c.found_share if c.found_share is not None else 2.0,
                                        -(c.doubtful_share or 0.0), c.name))


def progress_summary(project: Project) -> dict[str, int]:
    """How many videos are in each state (by their latest analysis)."""
    out: dict[str, int] = {}
    for c in gallery(project):
        out[c.status] = out.get(c.status, 0) + 1
    return out


def write_group_summary(project: Project, path: str | Path) -> Path:
    """One table for the study: a row per video with its animal, group and treatment and every
    measure of its latest finished analysis, then one row per group with the mean, standard
    deviation and number of videos of each measure (``vole.export.write_group_table``). Missing
    values are empty cells."""
    from .export import write_group_table

    rows, measures, titles = [], [], {}
    for v in project.list_videos():
        latest = _latest_run(project, v.id)
        run = latest if latest is not None and latest.status == "done" else None  # the newest analysis only
        slots = dict(project.subjects_in_video(v.id))
        by_animal: dict[str, dict[str, Any]] = {}
        if run is not None:
            for r in project.get_results(run_id=run.id):
                if r.individual == "all":
                    continue  # the whole video's quality; each animal has its own row
                if r.measure not in titles:
                    measures.append(r.measure)
                    titles[r.measure] = f"{r.measure} ({r.unit})" if r.unit else r.measure
                by_animal.setdefault(r.individual, {})[r.measure] = r.value
        for who in by_animal or {"1": {}}:
            subject = slots.get(who) or (next(iter(slots.values())) if len(slots) == 1 and len(by_animal) <= 1
                                         else None)
            name = subject.name if subject else ("" if who == "1" else who)
            row: dict[str, Any] = {"video": Path(v.abs_path).name, "animal": name,
                                   "group": (subject.group or "") if subject else "",
                                   "treatment": (subject.treatment or "") if subject else "",
                                   "status": latest.status if latest else "not queued"}
            row.update(by_animal.get(who, {}))
            rows.append(row)
    return write_group_table(path, rows, measures, titles)


# ----------------------------------------------------------------------------- command line

def main(argv: list[str] | None = None) -> None:
    import argparse
    import multiprocessing as mp

    ap = argparse.ArgumentParser(prog="python -m vole.batch")
    ap.add_argument("step", choices=["status", "run", "summary"])
    ap.add_argument("project")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default=None, help="summary: where to write the table")
    a = ap.parse_args(argv)
    project = Project.open(a.project)
    if a.step == "status":
        for c in gallery(project):
            print(f"{c.name}: {c.summary}")
    elif a.step == "summary":
        print(write_group_summary(project, a.out or Path(a.project) / "group_summary.csv"))
    else:
        print(f"{recover(project)} analyses put back in the queue")
        project.close()
        ctx = mp.get_context("spawn")
        procs = [ctx.Process(target=run_worker, args=(a.project,)) for _ in range(max(1, a.workers))]
        for p in procs:
            p.start()
        for p in procs:
            p.join()
        project = Project.open(a.project)
        print(progress_summary(project))
    project.close()


if __name__ == "__main__":
    main()
