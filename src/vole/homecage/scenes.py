"""Where a home-cage file changes scene: the cage changed, moved or replaced in the middle of a file
(docs/HOMECAGE.md, step H2).

Within one file the tracker learns one empty cage. A cage change in the middle of the hour (fresh bedding, a new
nestlet, the cage set down a little elsewhere) leaves two empty cages, and one learned picture of both finds mice
where there are none. ``scene_changes`` looks at frames spread over the file (one every ``every_s`` seconds). The
typical picture of a few frames before and of a few after is compared on the floor, leaving out pixels where a
mouse was (pixels much darker than the floor), so mice moving about change little. A scene change is where at least
``share`` of the remaining floor changed; it is then located to the frame (the first frame that looks more like the
scene after than the scene before). On drawn cage changes about 30% of the floor changed there, under 3% anywhere
else in a busy hour (2026-12-05).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from vole.tracking.classical.tracker import ClassicalParams, working_size
from vole.tracking.context import TrackerContext

EVERY_S = 20.0
WINDOW = 3  # samples on each side
SHARE = 0.15
CHANGE = 6.0  # grey levels: a pixel changed
MOUSE_DARKER = 35.0  # grey levels below the floor: a mouse (left out)


def _floor_mask(context: TrackerContext, size: tuple[int, int]) -> np.ndarray:
    if context.arena_mask is None:
        return np.ones((size[1], size[0]), bool)
    return cv2.resize(context.arena_mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0


def _compare(before: np.ndarray, after: np.ndarray, floor: np.ndarray) -> float:
    a, b = np.median(before, 0), np.median(after, 0)
    typical = float(np.median(np.concatenate([before[:, floor], after[:, floor]])))
    dark = np.minimum(before.min(0), after.min(0)) < typical - MOUSE_DARKER
    m = floor & ~dark
    return float((np.abs(a - b)[m] > CHANGE).mean()) if m.any() else 0.0


def scene_changes(path: str | Path, context: TrackerContext, params: ClassicalParams | None = None,
                  every_s: float = EVERY_S, share: float = SHARE) -> list[dict]:
    """The frames where the scene changes: ``[{"frame", "time_s", "share"}]`` in order (often empty)."""
    from vole.video import VideoReader

    with VideoReader(path) as reader:
        index = reader.index
        size = working_size(index.width, index.height, context, params)
        floor = _floor_mask(context, size)
        times = index.time_s
        if len(times) < 2:
            return []
        picks = np.unique(np.searchsorted(times, np.arange(times[0], times[-1], every_s)))
        if len(picks) < 2 * WINDOW + 1:
            return []

        def read(i: int) -> np.ndarray:
            return cv2.resize(reader.read(int(i)), size, interpolation=cv2.INTER_AREA).astype(np.float32)

        S = np.stack([read(i) for i in picks])
        scores = np.zeros(len(picks))
        for k in range(WINDOW, len(picks) - WINDOW + 1):
            scores[k] = _compare(S[k - WINDOW:k], S[k:k + WINDOW], floor)
        out = []
        k = WINDOW
        while k < len(picks) - WINDOW + 1:
            if scores[k] < share:
                k += 1
                continue
            # the run of windows above the bar belongs to one change: take its strongest
            run = k
            while run + 1 < len(picks) - WINDOW + 1 and scores[run + 1] >= share:
                run += 1
            best = k + int(np.argmax(scores[k:run + 1]))
            before = np.median(S[max(0, best - WINDOW):best], 0)
            after = np.median(S[best:best + WINDOW], 0)
            typical = float(np.median(before[floor]))
            m = floor & (np.minimum(before, after) >= typical - MOUSE_DARKER) & (np.abs(after - before) > CHANGE)
            # the first frame between the two samples that looks more like the scene after
            lo, hi = int(picks[best - 1]), int(picks[best])
            if m.any():
                while hi - lo > 1:
                    mid = (lo + hi) // 2
                    f = read(mid)
                    if np.median(np.abs(f - after)[m]) < np.median(np.abs(f - before)[m]):
                        hi = mid
                    else:
                        lo = mid
            out.append({"frame": hi, "time_s": float(times[hi] - times[0]), "share": round(float(scores[best]), 3)})
            k = run + WINDOW + 1
    return out
