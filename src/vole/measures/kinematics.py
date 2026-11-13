"""Distance travelled and speed, without counting tracking jitter as walking.

Summing raw frame-to-frame steps credits a motionless animal with a steady walk, because every
tracked position trembles by a fraction of a pixel. Two stated steps prevent this:

1. **Smoothing.** Each position is replaced by the average of the positions within a short time
   window around it (default 0.2 s in total). The window is in seconds, not frames, so dropped
   frames do not change its meaning.
2. **Minimum distance moved.** Distance is only credited once the animal has moved at least a
   set distance (default 0.5 cm) from where distance was last credited. Smaller movements are
   treated as staying put.

Both settings are recorded with the result, and the raw sum is reported beside the filtered one.
Gaps where the animal was not found are bridged in a straight line only if they are short
(default up to 0.5 s); across a longer gap no distance is credited.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from vole.tracks import Tracks


@dataclass(frozen=True)
class MotionRule:
    point: str = "body_centre"
    smoothing_window_s: float = 0.2
    min_step_cm: float = 0.5
    max_gap_s: float = 0.5

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Motion:
    time_s: np.ndarray  # (T,)
    xy: np.ndarray  # (T, 2) smoothed positions in pixels, NaN where unknown
    step_px: np.ndarray  # (T,) distance credited on arriving at each frame (filtered)
    raw_step_px: np.ndarray  # (T,) plain frame-to-frame distance of the unsmoothed track
    rule: MotionRule

    def distance_px(self, mask: np.ndarray | None = None) -> float:
        s = self.step_px if mask is None else self.step_px[mask]
        return float(np.nansum(s))

    def raw_distance_px(self, mask: np.ndarray | None = None) -> float:
        s = self.raw_step_px if mask is None else self.raw_step_px[mask]
        return float(np.nansum(s))


def bridge_short_gaps(xy: np.ndarray, time_s: np.ndarray, max_gap_s: float) -> np.ndarray:
    """Fill gaps of up to ``max_gap_s`` by a straight line in time; leave longer gaps empty."""
    out = xy.astype(float).copy()
    have = np.isfinite(out).all(axis=1)
    idx = np.flatnonzero(have)
    for a, b in zip(idx[:-1], idx[1:], strict=True):
        if b - a > 1 and (time_s[b] - time_s[a]) <= max_gap_s:
            w = (time_s[a + 1 : b] - time_s[a]) / (time_s[b] - time_s[a])
            out[a + 1 : b] = out[a] + w[:, None] * (out[b] - out[a])
    return out


def smooth_in_time(xy: np.ndarray, time_s: np.ndarray, window_s: float) -> np.ndarray:
    """Average of the positions within ``window_s / 2`` either side of each frame.

    A window never reaches across missing positions: averaging stops at a gap.
    """
    if window_s <= 0:
        return xy.copy()
    half = window_s / 2.0
    n = len(xy)
    out = np.full_like(xy, np.nan, dtype=float)
    have = np.isfinite(xy).all(axis=1)
    lo = np.searchsorted(time_s, time_s - half, side="left")
    hi = np.searchsorted(time_s, time_s + half, side="right")
    for i in range(n):
        if not have[i]:
            continue
        a, b = lo[i], hi[i]
        # shrink the window to the stretch of found frames that contains frame i
        missing_before = np.flatnonzero(~have[a:i])
        if len(missing_before):
            a = a + missing_before[-1] + 1
        missing_after = np.flatnonzero(~have[i + 1 : b])
        if len(missing_after):
            b = i + 1 + missing_after[0]
        out[i] = xy[a:b].mean(axis=0)
    return out


def credited_steps(xy: np.ndarray, min_step_px: float) -> np.ndarray:
    """Distance credited at each frame under the minimum-distance-moved rule.

    A reference point starts at the first position. When the animal is at least
    ``min_step_px`` from it, that distance is credited and the reference moves to the animal.
    A missing position clears the reference, so nothing is credited across a gap.
    """
    out = np.zeros(len(xy))
    ref = None
    for i, p in enumerate(xy):
        if not np.isfinite(p).all():
            ref = None
            continue
        if ref is None:
            ref = p
            continue
        d = float(np.hypot(*(p - ref)))
        if d >= min_step_px:
            out[i] = d
            ref = p
    return out


def motion(tracks: Tracks, px_per_cm: float | None, rule: MotionRule | None = None, individual: int = 0) -> Motion:
    """Smoothed path and per-frame credited distance for one animal."""
    rule = rule or MotionRule()
    raw = tracks.point(rule.point, individual).astype(float)
    time_s = tracks.time_s
    raw_step = np.zeros(len(raw))
    if len(raw) > 1:
        raw_step[1:] = np.hypot(*np.diff(raw, axis=0).T)  # NaN where either end is missing
    bridged = bridge_short_gaps(raw, time_s, rule.max_gap_s)
    smoothed = smooth_in_time(bridged, time_s, rule.smoothing_window_s)
    min_step_px = rule.min_step_cm * px_per_cm if px_per_cm else 0.0
    return Motion(time_s=time_s, xy=smoothed, step_px=credited_steps(smoothed, min_step_px),
                  raw_step_px=raw_step, rule=rule)
