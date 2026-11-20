"""How much the animal moves *within* its own body: the track signal ``body_motion``.

Between the current frame and the one ``LAG_S`` (0.2 s) earlier, the earlier picture is moved by
whole pixels so that the body centres coincide (the animal's travel is removed). Then, over the
pixels that are body in either frame, it counts those whose grey level changed by more than the
pixel's normal noise, divides by the larger of the two body areas and by the time between the
frames. So it is a share of the body per second.

Why the picture and not only the outline: a grooming mouse seen from above keeps nearly the same
outline while its forepaws and head move over its body; the outline's change (the compartment
tracker's ``changed_share``) misses that. A walking mouse scores mainly from the turning and the
legs, a still one scores near zero. Frames a fixed time apart, not consecutive frames, keep the
number independent of the frame rate (`docs/notes/freezing-needs-frames-a-fixed-time-apart.md`).

The picture is the tracker's working-scale grey image, so the measure does not depend on the
video's resolution. It is a signal for behaviour features (`vole.behaviour`); no position uses it.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

SIGNAL = "body_motion"
LAG_S = 0.2
NOISE_UNITS = 3.0  # a pixel changed when it moved more than this many noise units (of the difference)


@dataclass
class _Seen:
    t: float
    picture: np.ndarray  # working-scale grey frame (uint8)
    core: np.ndarray  # (h, w) bool crop
    x0: int
    y0: int
    centre: tuple[float, float]  # x, y of the core, working-scale picture coordinates


def _paste(dst: np.ndarray, mask: np.ndarray, oy: int, ox: int) -> None:
    """OR ``mask`` into ``dst`` with its top-left corner at (oy, ox) of ``dst``, clipped."""
    h, w = mask.shape
    y0, x0 = max(oy, 0), max(ox, 0)
    y1, x1 = min(oy + h, dst.shape[0]), min(ox + w, dst.shape[1])
    if y1 > y0 and x1 > x0:
        dst[y0:y1, x0:x1] |= mask[y0 - oy:y1 - oy, x0 - ox:x1 - ox]


def motion_between(now: _Seen, then: _Seen, noise: np.ndarray, min_difference: float) -> float:
    """Share of the body that changed between ``then`` and ``now`` (after aligning the body centres),
    per second; NaN if nothing can be compared."""
    dt = now.t - then.t
    if dt <= 0:
        return float("nan")
    dx = int(round(now.centre[0] - then.centre[0]))
    dy = int(round(now.centre[1] - then.centre[1]))
    big_h, big_w = now.picture.shape
    h, w = now.core.shape
    th, tw = then.core.shape
    ty0, tx0 = then.y0 + dy, then.x0 + dx  # the earlier body, moved onto the current one
    y0, x0 = min(now.y0, ty0), min(now.x0, tx0)
    y1, x1 = max(now.y0 + h, ty0 + th), max(now.x0 + w, tx0 + tw)
    # stay inside the picture, both where we read now and where we read the moved earlier picture
    y0, x0 = max(y0, 0, dy), max(x0, 0, dx)
    y1, x1 = min(y1, big_h, big_h + dy), min(x1, big_w, big_w + dx)
    if y1 <= y0 or x1 <= x0:
        return float("nan")
    region = np.zeros((y1 - y0, x1 - x0), bool)
    _paste(region, now.core, now.y0 - y0, now.x0 - x0)
    _paste(region, then.core, ty0 - y0, tx0 - x0)
    a = now.picture[y0:y1, x0:x1].astype(np.float32)
    b = then.picture[y0 - dy:y1 - dy, x0 - dx:x1 - dx].astype(np.float32)
    limit = np.maximum(NOISE_UNITS * np.sqrt(2.0) * noise[y0:y1, x0:x1], min_difference)
    changed = np.count_nonzero((np.abs(a - b) > limit) & region)
    larger = max(int(now.core.sum()), int(then.core.sum()), 1)
    return changed / larger / dt


class BodyMotion:
    """Feeds frames in order and returns ``body_motion`` for each frame with the animal found."""

    def __init__(self, noise: np.ndarray, min_difference: float, typical_step_s: float) -> None:
        self.noise = noise
        self.min_difference = min_difference
        self.tolerance = 0.25 * typical_step_s
        keep = max(2, int(np.ceil(LAG_S / max(typical_step_s, 1e-6))) + 2)
        self.recent: deque[_Seen] = deque(maxlen=keep)

    def lost(self) -> None:
        """The animal was not found: nothing before the gap is compared with what follows."""
        self.recent.clear()

    def add(self, t: float, picture: np.ndarray, core: np.ndarray, x0: int, y0: int,
            centre: tuple[float, float]) -> float:
        seen = _Seen(t, picture, core, x0, y0, centre)
        earlier = [s for s in self.recent if t - s.t >= LAG_S - self.tolerance]
        value = motion_between(seen, earlier[-1], self.noise, self.min_difference) if earlier else float("nan")
        self.recent.append(seen)
        return value
