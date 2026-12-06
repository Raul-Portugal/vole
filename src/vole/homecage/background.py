"""Frames from a cage's other hours, so that mice asleep in one heap for a whole file are still seen
(docs/HOMECAGE.md, step H2).

The tracker learns the empty cage from frames of the file it tracks. Four mice asleep in one heap for the whole
hour are then part of the "empty" cage and are never found. The same spot in the hours before and after (the night,
when the heap breaks up) shows the cage without them. ``other_samples`` gathers a few frames from each file within
``hours`` of the one being tracked, at the size the tracker works at; the tracker uses them only where its own
picture of the empty cage is as dark as a mouse and darker than the other hours' picture
(``vole.tracking.classical.absorbed``), so bedding and a nest the mice moved in between do not count.

Each file's frames are read once and kept in ``cache_dir`` (a few hundred kB per file).
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import cv2
import numpy as np

from vole.tracking.classical.tracker import ClassicalParams, working_size
from vole.tracking.context import TrackerContext

from .series import CageTimeline, RecordingFile

PER_FILE = 30
HOURS = 12.0


def file_samples(path: str | Path, size: tuple[int, int], n: int = PER_FILE,
                 cache_dir: str | Path | None = None) -> np.ndarray:
    """``n`` grey frames spread over a file, shrunk to ``size`` (width, height): (n, height, width) uint8."""
    from vole.video import VideoReader

    path = Path(path)
    cache = None
    if cache_dir is not None:
        st = path.stat()
        key = hashlib.sha1(f"{path.name}|{st.st_size}|{st.st_mtime_ns}|{size}|{n}".encode()).hexdigest()[:16]
        cache = Path(cache_dir) / f"{path.stem}_{key}.npz"
        if cache.exists():
            return np.load(cache)["frames"]
    with VideoReader(path) as reader:
        picks = np.unique(np.linspace(0, reader.n_frames - 1, n).astype(int))
        frames = np.stack([cv2.resize(reader.read(int(i)), size, interpolation=cv2.INTER_AREA) for i in picks])
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_name(f"{cache.stem}.{os.getpid()}.partial.npz")  # files tracked at once
        np.savez_compressed(tmp, frames=frames)
        tmp.replace(cache)
    return frames


def neighbours(timeline: CageTimeline, target: RecordingFile | str | Path, hours: float = HOURS
               ) -> list[RecordingFile]:
    """The cage's complete files that start within ``hours`` of the target file's start, the target left out."""
    path = Path(target.path if isinstance(target, RecordingFile) else target)
    me = next((f for f in timeline.files if f.path == path), None)
    if me is None or me.start is None:
        return []
    return [f for f in timeline.complete_files()
            if f.path != path and abs((f.start - me.start).total_seconds()) <= hours * 3600.0]


def other_samples(timeline: CageTimeline, target: RecordingFile | str | Path, context: TrackerContext,
                  params: ClassicalParams | None = None, hours: float = HOURS, per_file: int = PER_FILE,
                  cache_dir: str | Path | None = None, extra: list[str | Path] | None = None) -> np.ndarray | None:
    """Frames from the cage's other files within ``hours`` (and from ``extra`` files or pictures, such as a
    recording of the empty cage), at the tracker's working size; None when there are none."""
    from vole.video import VideoReader

    path = Path(target.path if isinstance(target, RecordingFile) else target)
    with VideoReader(path) as reader:
        size = working_size(reader.index.width, reader.index.height, context, params)
    stacks = [file_samples(f.path, size, per_file, cache_dir) for f in neighbours(timeline, path, hours)]
    for e in extra or []:
        e = Path(e)
        if e.suffix.lower() in (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"):
            img = cv2.imread(str(e), cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise ValueError(f"could not read the picture {e.name}")
            stacks.append(np.repeat(cv2.resize(img, size, interpolation=cv2.INTER_AREA)[None], 5, axis=0))
        else:
            stacks.append(file_samples(e, size, per_file, cache_dir))
    return np.concatenate(stacks) if stacks else None
