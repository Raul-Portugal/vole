"""Analysing one video in a separate process. No Qt here: this module is imported by the worker.

The worker sends plain tuples back through a queue:

* ``("progress", key, fraction)``
* ``("done", key, {name: path})`` - the files written by ``vole.pipeline.save_analysis``
* ``("cancelled", key, None)``
* ``("error", key, message)`` - written for the user
"""

from __future__ import annotations

import os
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class Job:
    """Everything a worker needs to analyse one video. Only plain, picklable data."""

    key: str  # identifies the video in messages
    video: str
    arena: dict[str, Any]  # Arena.to_dict()
    definition: dict[str, Any]  # AssayDefinition.to_dict()
    polarity: str
    animal_length_cm: float
    out_dir: str
    # where the points come from besides the fast tracker (vole.pipeline.points_kwargs): None, or
    # {"pose_model": {"path", "sha256"}} or {"import": {"path", "sha256", "options"}}
    points: dict[str, Any] | None = None
    n_animals: int = 1  # animals sharing the arena (social tests): 2 to 4



def plain_error(exc: BaseException, video_name: str) -> str:
    """A message for the user about why a video could not be analysed (see
    ``vole.pipeline.plain_error``; imported only when needed, so the window starts fast)."""
    from vole.pipeline import plain_error as words

    return words(exc, video_name)


def run_job(job: Job, queue: Any, cancel: Any) -> None:
    """Worker process entry point: track, measure and save one video."""
    if sys.stdout is None:  # started from a windowed program: give prints somewhere to go
        sys.stdout = open(os.devnull, "w")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w")
    name = Path(job.video).name
    try:
        from vole.arena import Arena
        from vole.measures import AssayDefinition
        from vole.pipeline import analyse_video, points_kwargs, save_analysis

        arena = Arena.from_dict(job.arena)
        definition = AssayDefinition.from_dict(job.definition)
        last = [-1.0, 0.0]

        def progress(fraction: float) -> bool:
            now = time.monotonic()
            if fraction - last[0] >= 0.005 or now - last[1] > 1.0:
                queue.put(("progress", job.key, float(fraction)))
                last[0], last[1] = fraction, now
            return not cancel.is_set()

        analysis = analyse_video(job.video, arena, definition, polarity=job.polarity,
                                 animal_length_cm=job.animal_length_cm, progress=progress,
                                 n_animals=job.n_animals, **points_kwargs(job.points))
        if cancel.is_set() or analysis.tracks.attrs.get("cancelled"):
            queue.put(("cancelled", job.key, None))
            return
        queue.put(("progress", job.key, 1.0))
        paths = save_analysis(analysis, arena, job.out_dir)
        queue.put(("done", job.key, {k: str(v) for k, v in paths.items()}))
    except BaseException as exc:  # every failure is reported, never raised
        try:
            out = Path(job.out_dir)
            out.mkdir(parents=True, exist_ok=True)
            (out / "analysis_error.txt").write_text(
                f"{name}\n\n{traceback.format_exc()}", encoding="utf-8")
        except OSError:
            pass
        queue.put(("error", job.key, plain_error(exc, name)))
