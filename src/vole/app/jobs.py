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


def plain_error(exc: BaseException, video_name: str) -> str:
    """A message for the user about why a video could not be analysed."""
    from vole.video import VideoError

    if isinstance(exc, VideoError):
        return f"{exc} Check that the file plays in a video player, then try again."
    if isinstance(exc, MemoryError):
        return (f"The computer ran out of memory while analysing {video_name}. Close other programs "
                "and try this video again.")
    if isinstance(exc, PermissionError):
        return (f"The results for {video_name} could not be written: the output folder is not "
                f"writable ({exc}). Choose another output folder and try again.")
    if isinstance(exc, OSError):
        return (f"A file problem stopped the analysis of {video_name}: {exc}. Check that the video "
                "and the output folder are still available, then try again.")
    return (f"Something went wrong while analysing {video_name} ({type(exc).__name__}: {exc}). "
            "The other videos are not affected. Try this video again; if it fails again, please "
            "report it with the file 'analysis_error.txt' from the output folder.")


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
        from vole.pipeline import analyse_video, save_analysis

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
                                 animal_length_cm=job.animal_length_cm, progress=progress)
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
