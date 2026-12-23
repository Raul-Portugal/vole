"""Exploring an object with the nose: novel object, object location, three-chamber sniffing,
hole-board head dips, Barnes maze hole visits.

A frame counts as exploring an object when (Lueptow 2017; the per-frame rule of BehaviorDEPOT,
Gabriel et al. 2022, eLife 11:e74314, reimplemented from the paper):

* the nose is within ``distance_cm`` of the object's outline (outside it, or no more than
  ``max_inside_cm`` inside it, so a nose buried in the object's middle is a tracking error, not
  sniffing);
* the head points at the object: the line from the head (between the ears, else the neck, else the
  body centre) through the nose, carried on past the nose, crosses the object within ``distance_cm``
  plus the object's size (``heading``);
* the animal is not on the object: neither the body centre nor the tail base is inside it
  (``not_on_top``; sitting on an object is not exploring it, Lueptow 2017).

``nose_only`` measures (a hole-board's holes, a three-chamber's contact zone) drop the heading and
on-top tests: the nose being within ``distance_cm`` of the zone counts.

Every frame where the nose is missing counts as not exploring; the seconds without a nose are a measure of
their own (``nose_unknown``), and :func:`nose_lost_beside` finds the ones that can hide exploration.

Time comes from the timestamps: each frame stands for the interval until the next one, so a change of frame
rate or dropped frames change neither the seconds nor the number of bouts.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import cv2
import numpy as np

from vole.tracks import Tracks

from .zones import frame_durations

HEAD_POINTS = ("head_centre", "headcentre", "neck")  # used when the ears are not tracked
EAR_PAIRS = (("left_ear", "right_ear"), ("leftear", "rightear"), ("earl", "earr"), ("ear_left", "ear_right"))


@dataclass
class ExplorationRule:
    distance_cm: float = 2.0  # Lueptow 2017 and BehaviorDEPOT; 3 cm is also used
    max_inside_cm: float = 2.0
    heading: bool = True
    not_on_top: bool = True
    min_bout_s: float = 0.0  # BehaviorDEPOT uses 0.25 s; 0 counts every frame
    max_gap_s: float = 0.0  # gaps up to this between two bouts join them

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Exploring:
    frames: np.ndarray  # (T,) bool, exploring this object
    known: np.ndarray  # (T,) bool, nose position known
    bouts: list[tuple[float, float]]  # (start, stop) video time


def head_base(tracks: Tracks, individual: int = 0) -> tuple[np.ndarray, str]:
    """The point the head direction starts from, ``(T, 2)``, and what it is."""
    for a, b in EAR_PAIRS:
        if tracks.has_keypoint(a) and tracks.has_keypoint(b):
            pa, pb = tracks.point(a, individual), tracks.point(b, individual)
            mid = (pa + pb) / 2
            if np.isfinite(mid).any():
                return mid, "between the ears"
    for h in HEAD_POINTS:
        if tracks.has_keypoint(h):
            p = tracks.point(h, individual)
            if np.isfinite(p).any():
                return p, h.replace("_", " ")
    return tracks.point("body_centre", individual), "body centre"


def _signed_distance(poly: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Distance of each point from the outline, positive inside; NaN for missing points."""
    c = np.asarray(poly, np.float32).reshape(-1, 1, 2)
    out = np.full(len(pts), np.nan)
    for i, p in enumerate(pts):
        if np.isfinite(p).all():
            out[i] = cv2.pointPolygonTest(c, (float(p[0]), float(p[1])), True)
    return out


def _ray_hits(poly: np.ndarray, start: np.ndarray, direction: np.ndarray, reach: float) -> np.ndarray:
    """Whether the ray ``start + s * direction`` (``0 <= s <= reach``, unit direction) crosses
    the polygon's outline or starts inside it. Vectorised over frames."""
    p = np.asarray(poly, float)
    a, b = p, np.roll(p, -1, axis=0)  # edges a -> b
    e = b - a  # (E, 2)
    d = direction[:, None, :]  # (T, 1, 2)
    w = a[None] - start[:, None, :]  # (T, E, 2)
    den = d[..., 0] * e[None, :, 1] - d[..., 1] * e[None, :, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (w[..., 0] * e[None, :, 1] - w[..., 1] * e[None, :, 0]) / den
        u = (w[..., 0] * d[..., 1] - w[..., 1] * d[..., 0]) / den
    hit = (np.abs(den) > 1e-12) & (s >= 0) & (s <= reach) & (u >= 0) & (u <= 1)
    return hit.any(axis=1)


def _bouts(flag: np.ndarray, time_s: np.ndarray, dt: np.ndarray, min_bout_s: float, max_gap_s: float
           ) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Runs of ``flag`` as (start, stop) times (``dt``: the seconds each frame stands for), gaps up to ``max_gap_s`` joined, runs shorter than
    ``min_bout_s`` dropped; returns the cleaned per-frame flag too."""
    runs: list[list[int]] = []
    i, n = 0, len(flag)
    while i < n:
        if flag[i]:
            j = i
            while j + 1 < n and flag[j + 1]:
                j += 1
            runs.append([i, j])
            i = j + 1
        else:
            i += 1
    merged: list[list[int]] = []
    for r in runs:
        if merged and time_s[r[0]] - (time_s[merged[-1][1]] + dt[merged[-1][1]]) <= max_gap_s + 1e-9:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    out = np.zeros(n, bool)
    bouts = []
    for a, b in merged:
        t0, t1 = float(time_s[a]), float(time_s[b] + dt[b])
        if t1 - t0 + 1e-9 >= min_bout_s:
            out[a: b + 1] = True
            bouts.append((t0, t1))
    return out, bouts


def exploring(
    tracks: Tracks,
    polygon: np.ndarray,
    px_per_cm: float | None,
    rule: ExplorationRule,
    individual: int = 0,
    nose_only: bool = False,
) -> Exploring:
    """Frames where the animal explores the object outlined by ``polygon``."""
    if not tracks.has_keypoint("nose"):
        raise ValueError("these measures need the nose; this track has none")
    if not px_per_cm:
        raise ValueError("exploration distances are in cm: set the arena's scale first")
    nose = tracks.point("nose", individual).astype(float)
    known = np.isfinite(nose).all(1)
    sd = _signed_distance(polygon, nose) / px_per_cm  # cm, positive inside
    near = known & (sd >= -rule.distance_cm) & (sd <= rule.max_inside_cm)
    if not nose_only and rule.heading:
        base, _ = head_base(tracks, individual)
        v = nose - base
        ln = np.hypot(v[:, 0], v[:, 1])
        ok = np.isfinite(ln) & (ln > 0)
        u = np.where(ok[:, None], v / np.where(ok, ln, 1)[:, None], 0)
        size = float(np.ptp(np.asarray(polygon, float), axis=0).max())
        reach = rule.distance_cm * px_per_cm + size
        pointed = ok & (_ray_hits(polygon, np.where(ok[:, None], nose, 0), u, reach) | (sd > 0))
        near &= pointed
    if not nose_only and rule.not_on_top:
        for name in ("body_centre", "tail_base"):
            if tracks.has_keypoint(name):
                d = _signed_distance(polygon, tracks.point(name, individual).astype(float))
                near &= ~(np.isfinite(d) & (d > 0))
    flag, bouts = _bouts(near, tracks.time_s, frame_durations(tracks.time_s), rule.min_bout_s, rule.max_gap_s)
    return Exploring(flag, known, bouts)


def exploration_measures(ex: Exploring, time_s: np.ndarray, start_s: float, end_s: float
                         ) -> dict[str, float]:
    """Seconds exploring, number of bouts begun and latency to the first, within the window."""
    inside = np.clip(np.minimum(time_s + frame_durations(time_s), end_s) - np.maximum(time_s, start_s), 0.0, None)
    starts = [a for a, _ in ex.bouts if start_s <= a < end_s]
    # a bout running when the window opens counts from the window's start, as one bout
    running = any(a < start_s < b for a, b in ex.bouts)
    first = start_s if running else (min(starts) if starts else None)
    return {
        "explore_time": float(inside[ex.frames].sum()),
        "explore_bouts": float(len(starts) + (1 if running else 0)),
        "explore_latency": (first - start_s) if first is not None else math.nan,
        "nose_unknown": float(inside[~ex.known].sum()),
    }


def nose_lost_beside(tracks: Tracks, polygon: np.ndarray, px_per_cm: float, rule: ExplorationRule,
                     inside: np.ndarray, individual: int = 0) -> float:
    """Seconds (of ``inside``, each frame's seconds in the window) without a nose while the body centre was
    within the rule's distance and one body length of the object: time that may have been exploring."""
    centre = np.asarray(tracks.point("body_centre", individual), float)
    gone = ~np.isfinite(tracks.point("nose", individual)).all(1) & np.isfinite(centre).all(1) & (inside > 0)
    if not gone.any():
        return 0.0
    length = np.asarray(tracks.length[:, individual], float)
    body = float(np.nanmedian(length)) if np.isfinite(length).any() else 8.0 * px_per_cm
    rows = np.flatnonzero(gone)
    near = _signed_distance(polygon, centre[rows]) >= -(rule.distance_cm * px_per_cm + body)
    return float(inside[rows[near]].sum())


def hole_visits(tracks: Tracks, holes: dict[str, np.ndarray], px_per_cm: float | None, rule: ExplorationRule,
                individual: int = 0) -> list[tuple[float, str]]:
    """Every nose visit to a hole: (start time, hole name), in time order. A visit is a stretch with the
    nose within ``rule.distance_cm`` of the hole (``nose_only``: heading not tested)."""
    out: list[tuple[float, str]] = []
    for name, poly in holes.items():
        ex = exploring(tracks, poly, px_per_cm, rule, individual, nose_only=True)
        out += [(a, name) for a, _ in ex.bouts]
    return sorted(out)


def hole_measures(visits: list[tuple[float, str]], target: str, order: list[str], start_s: float, end_s: float
                  ) -> dict[str, float]:
    """Barnes maze errors from the nose visits within the window (Pitts 2018): visits to other holes
    before the first visit to ``target`` (primary errors; all of the window's if it was never visited),
    all visits to other holes, and how many holes from the target the first hole checked was
    (primary hole distance, 0 for the target itself, at most half the number of holes)."""
    inside = [(t, h) for t, h in visits if start_s <= t < end_s]
    first_target = next((t for t, h in inside if h == target), None)
    wrong = [(t, h) for t, h in inside if h != target]
    primary = [v for v in wrong if first_target is None or v[0] < first_target]
    if inside:
        n = len(order)
        k = abs(order.index(inside[0][1]) - order.index(target))
        dist = float(min(k, n - k))
    else:
        dist = math.nan
    return {"primary_errors": float(len(primary)), "wrong_hole_visits": float(len(wrong)),
            "primary_hole_distance": dist,
            "first_target_visit_s": (first_target - start_s) if first_target is not None else math.nan}

