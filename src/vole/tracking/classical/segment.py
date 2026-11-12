"""Finding animal-like shapes in one frame.

Each pixel is scored by how far it departs from the empty arena *in units of that pixel's own
normal variation*. Connected regions of unusual pixels become candidates. Each candidate has
two masks:

* ``loose``: everything unusual. Includes the tail, and may include a soft shadow.
* ``core``: only the strongly different part, relative to this region's own strongest
  difference. Shadows are weaker than the animal, so they fall away; so does much of the tail.

Deciding which candidate is the animal is the tracker's job, not this module's.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .background import BackgroundModel


@dataclass(frozen=True)
class SegmentParams:
    z_threshold: float = 4.0  # how many noise units a pixel must depart to count as unusual
    min_difference: float = 6.0  # ...and at least this many grey levels
    core_fraction: float = 0.5  # core = at least this share of the region's strong difference
    min_area: float = 20.0  # pixels; smaller regions are ignored
    max_area: float = float("inf")
    correct_brightness: bool = True


@dataclass
class Candidate:
    """One unusual region. Masks are crops; ``x0, y0`` is the crop's top-left corner."""

    x0: int
    y0: int
    loose: np.ndarray  # (h, w) bool
    core: np.ndarray  # (h, w) bool
    difference: np.ndarray  # (h, w) float32, grey levels, positive where animal-like
    area: int  # pixels in loose
    core_area: int
    strength: float  # typical grey-level difference of the core
    centroid: tuple[float, float]  # of the core, full-frame coordinates


def brightness_gain(frame: np.ndarray, background: BackgroundModel, roi: np.ndarray | None = None) -> float:
    """Factor that brings this frame's overall brightness back to the background's.

    Uses medians over a thinned grid of pixels, so the animal (a small share of the picture)
    does not affect it.
    """
    f = frame[::4, ::4]
    b = background.level[::4, ::4]
    if roi is not None:
        m = roi[::4, ::4]
        f, b = f[m], b[m]
    mf = float(np.median(f))
    return float(np.median(b)) / mf if mf > 0 else 1.0


def difference(
    frame: np.ndarray, background: BackgroundModel, params: SegmentParams | None = None,
    roi: np.ndarray | None = None,
) -> np.ndarray:
    """Signed difference in grey levels, positive where the pixel looks like the animal."""
    params = params or SegmentParams()
    f = frame.astype(np.float32)
    if params.correct_brightness:
        gain = brightness_gain(frame, background, roi)
        if abs(gain - 1.0) > 0.002:
            f *= gain
    d = background.level - f if background.polarity == "dark" else f - background.level
    return d


def find_candidates(
    frame: np.ndarray,
    background: BackgroundModel,
    params: SegmentParams | None = None,
    roi: np.ndarray | None = None,
) -> list[Candidate]:
    """All unusual regions of plausible size in ``frame``, largest first."""
    params = params or SegmentParams()
    d = difference(frame, background, params, roi)
    unusual = (d > params.z_threshold * background.noise) & (d > params.min_difference)
    if roi is not None:
        unusual &= roi
    n, labels, stats, _ = cv2.connectedComponentsWithStats(unusual.astype(np.uint8), connectivity=8)
    out: list[Candidate] = []
    for j in range(1, n):
        area = int(stats[j, cv2.CC_STAT_AREA])
        if area < params.min_area or area > params.max_area:
            continue
        x0, y0 = int(stats[j, cv2.CC_STAT_LEFT]), int(stats[j, cv2.CC_STAT_TOP])
        w, h = int(stats[j, cv2.CC_STAT_WIDTH]), int(stats[j, cv2.CC_STAT_HEIGHT])
        loose = labels[y0 : y0 + h, x0 : x0 + w] == j
        dd = d[y0 : y0 + h, x0 : x0 + w]
        strong = float(np.percentile(dd[loose], 90))
        core = loose & (dd >= params.core_fraction * strong)
        # keep only the largest piece of the core
        nc, cl, cs, cc = cv2.connectedComponentsWithStats(core.astype(np.uint8), connectivity=8)
        if nc <= 1:
            continue
        k = 1 + int(np.argmax(cs[1:, cv2.CC_STAT_AREA]))
        core = cl == k
        out.append(
            Candidate(
                x0=x0, y0=y0, loose=loose, core=core, difference=dd.copy(), area=area,
                core_area=int(cs[k, cv2.CC_STAT_AREA]),
                strength=float(np.median(dd[core])),
                centroid=(float(cc[k, 0]) + x0, float(cc[k, 1]) + y0),
            )
        )
    out.sort(key=lambda c: c.area, reverse=True)
    return out
