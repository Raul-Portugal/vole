"""Measures of animals together in one arena (milestone 6).

Two families, kept apart because they need different things from the tracking
(docs/DESIGN.md section 6.2):

* **Not needing names** (the same whichever animal is called what): how far apart the animals are, and
  how long and how often bodies are in contact. With two animals they describe the pair; with three or
  four, any two of them.
* **Needing names**: what one animal does to another, such as sniffing the other's face or tail base,
  or approaching it. They are only as right as the names: after a contact listed for review the
  names may have been exchanged, so these are reported with the number of contacts still listed.

Rules follow the proximity-based definitions of automated social scoring (the rule-based annotations of
DeepOF, Miranda et al. 2023, Nat Commun 14:5084, and the investigation categories of MARS / CalMS21,
Segalin et al. 2021, eLife 10:e63720, scored there by people or classifiers). Distances are Vole's
defaults, stored with every result and adjustable; they are not taken from those papers.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from vole.tracks import Tracks

# per animal: what this animal does to another (names needed)
OWN_KINDS = ("nose_nose_time", "nose_tail_time", "nose_body_time", "approaches", "approached",
             "contact_time_own", "nose_doubtful_time")
# the group: the same for every animal (names not needed)
GROUP_KINDS = ("contact_time", "contact_bouts", "mean_distance_between", "apart_time")
SOCIAL_KINDS = (*OWN_KINDS, *GROUP_KINDS)

FILE_SETH_2003 = ("File SE, Seth P (2003) A review of 25 years of the social interaction test. "
                  "Eur J Pharmacol 463:35-53. (The test; the distance that counts as contact is Vole's.)")
DEEPOF_2023 = ("Miranda L et al. (2023) DeepOF: a Python package for supervised and unsupervised pattern "
               "recognition in mice motion tracking data. Nat Commun 14:5084 (rule-based annotations; the distances "
               "here are Vole's).")
MARS_2021 = ("Segalin C et al. (2021) The Mouse Action Recognition System (MARS) software pipeline for automated "
             "analysis of social behaviors in mice. eLife 10:e63720. (The behaviour; the distance here is Vole's.)")


@dataclass(frozen=True)
class SocialRule:
    contact_cm: float = 1.0  # bodies in contact: outlines (tail left out) at most this far apart
    nose_cm: float = 2.0  # a nose this close to the other's nose, tail base or body
    approach_from_cm: float = 10.0  # an approach starts with the body centres at least this far apart
    approach_within_s: float = 3.0  # ...and ends in contact within this long
    min_bout_s: float = 0.2  # contact shorter than this does not count as a bout (it still counts as time)

    def to_dict(self) -> dict:
        return asdict(self)


def _outline_distance(tracks: Tracks, f: int, a: int, b: int) -> float:
    """Shortest distance between two animals' body outlines on frame ``f`` (pixels); NaN if either has
    none. Points of each outline against the other's edges' points (dense enough at outline spacing)."""
    pa, pb = tracks.outlines.get(f, a), tracks.outlines.get(f, b)
    if len(pa) < 3 or len(pb) < 3:
        return math.nan
    d = np.hypot(pa[:, None, 0] - pb[None, :, 0], pa[:, None, 1] - pb[None, :, 1])
    if _inside(pa, pb).any() or _inside(pb, pa).any():
        return 0.0
    return float(d.min())


def _inside(points: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """Which points lie inside the polygon (even-odd rule)."""
    x, y = points[:, 0][:, None], points[:, 1][:, None]
    x0, y0 = polygon[:, 0][None], polygon[:, 1][None]
    x1, y1 = np.roll(polygon[:, 0], -1)[None], np.roll(polygon[:, 1], -1)[None]
    crosses = ((y0 > y) != (y1 > y)) & (x < (x1 - x0) * (y - y0) / np.where(y1 != y0, y1 - y0, 1e-12) + x0)
    return crosses.sum(1) % 2 == 1


@dataclass
class SocialFrames:
    """Per-frame facts, computed once per video for all animals."""

    contact: np.ndarray  # (T, I, I) bool: bodies in contact (False where unknown)
    known: np.ndarray  # (T, I, I) bool: both animals have a position
    centre_dist: np.ndarray  # (T, I, I) pixels, NaN where unknown
    nose_nose: np.ndarray  # (T, I, I) bool: a's nose near b's nose
    nose_tail: np.ndarray  # (T, I, I) bool: a's nose near b's tail base
    nose_body: np.ndarray  # (T, I, I) bool: a's nose near b's body outline, but not near b's nose or tail base
    # (T, I) bool: a's nose lies inside another animal's outline and not inside its own. A nose cannot be inside
    # another mouse, so the point is wrong there (usually a pose point that jumped to the neighbour while they
    # touch); the nose measures leave such frames out and ``nose_doubtful_time`` says how much was left out.
    nose_doubtful: np.ndarray | None = None


def social_frames(tracks: Tracks, px_per_cm: float | None, rule: SocialRule) -> SocialFrames:
    T, n = tracks.n_frames, tracks.n_individuals
    scale = px_per_cm or 1.0
    centre = np.stack([tracks.point("body_centre", a) for a in range(n)], 1)
    has_pose = tracks.has_keypoint("nose") and tracks.has_keypoint("tail_base")
    nose = np.stack([tracks.point("nose", a) for a in range(n)], 1) if has_pose else np.full_like(centre, np.nan)
    tail = np.stack([tracks.point("tail_base", a) for a in range(n)], 1) if has_pose else np.full_like(centre, np.nan)

    def dist(p: np.ndarray, q: np.ndarray) -> np.ndarray:  # (T, I, 2) x (T, I, 2) -> (T, I, I)
        return np.hypot(p[:, :, None, 0] - q[:, None, :, 0], p[:, :, None, 1] - q[:, None, :, 1])

    cd = dist(centre, centre)
    known = np.isfinite(cd)
    contact = np.zeros((T, n, n), bool)
    nose_body = np.zeros((T, n, n), bool)
    near_px = rule.contact_cm * scale
    nose_px = rule.nose_cm * scale
    # only frames where the centres are within reach can be in contact: two body lengths at most
    reach = 2.5 * np.nanmedian(tracks.length) if np.isfinite(tracks.length).any() else np.inf
    for a in range(n):
        for b in range(a + 1, n):
            for f in np.flatnonzero(known[:, a, b] & (cd[:, a, b] <= reach)):
                d = _outline_distance(tracks, f, a, b)
                if math.isnan(d):  # no outline (imported points): centres within one body width
                    d = cd[f, a, b] - (np.nanmedian(tracks.width) if np.isfinite(tracks.width).any() else 0.0)
                contact[f, a, b] = contact[f, b, a] = d <= near_px
                for x, y in ((a, b), (b, a)):
                    nose_body[f, x, y] = _point_to_outline(nose[f, x], tracks.outlines.get(f, y)) <= nose_px
    doubtful = np.zeros((T, n), bool)
    if has_pose:
        for a in range(n):
            for b in range(n):
                if a == b:
                    continue
                for f in np.flatnonzero(known[:, a, b] & (cd[:, a, b] <= reach)):
                    other = tracks.outlines.get(f, b)
                    if len(other) >= 3 and np.isfinite(nose[f, a]).all() and _inside(nose[f, a][None], other)[0]:
                        own = tracks.outlines.get(f, a)
                        if not (len(own) >= 3 and _inside(nose[f, a][None], own)[0]):
                            doubtful[f, a] = True
    eye = np.eye(n, dtype=bool)[None]
    ok = ~doubtful[:, :, None]  # a's nose measures leave out frames where a's nose is doubtful
    nn = (dist(nose, nose) <= nose_px) & ~eye
    nt = (dist(nose, tail) <= nose_px) & ~eye & ok
    nb = nose_body & ~nn & ~nt & ~eye & ok
    nn = nn & ok & np.transpose(ok, (0, 2, 1))  # nose to nose: neither nose may be doubtful
    return SocialFrames(contact=contact & ~eye, known=known & ~eye, centre_dist=cd, nose_nose=nn, nose_tail=nt,
                        nose_body=nb, nose_doubtful=doubtful)


def _point_to_outline(p: np.ndarray, outline: np.ndarray) -> float:
    """Distance from a point to an outline (0 inside it); infinite without either."""
    if not np.isfinite(p).all() or len(outline) < 3:
        return math.inf
    if _inside(p[None], outline)[0]:
        return 0.0
    return float(np.hypot(outline[:, 0] - p[0], outline[:, 1] - p[1]).min())


def _bouts(flag: np.ndarray, time_s: np.ndarray, min_s: float) -> list[tuple[int, int]]:
    """Runs of True as (first, last) frame indices, at least ``min_s`` long."""
    padded = np.concatenate([[False], flag, [False]])
    starts = np.flatnonzero(~padded[:-1] & padded[1:])
    stops = np.flatnonzero(padded[:-1] & ~padded[1:]) - 1
    step = float(np.median(np.diff(time_s))) if len(time_s) > 1 else 0.0
    return [(int(s), int(e)) for s, e in zip(starts, stops, strict=True) if time_s[e] - time_s[s] + step >= min_s]


def approaches(sf: SocialFrames, time_s: np.ndarray, rule: SocialRule, px_per_cm: float | None
               ) -> list[tuple[int, int, int, int]]:
    """Possible approaches as (frame far apart, frame of contact, animal a, animal b): a contact between
    two animals reached within ``approach_within_s`` of their body centres being at least
    ``approach_from_cm`` apart. Who made it is decided by ``approach_initiator``."""
    scale = px_per_cm or 1.0
    out = []
    n = sf.contact.shape[1]
    for a in range(n):
        for b in range(a + 1, n):
            for s, _ in _bouts(sf.contact[:, a, b], time_s, rule.min_bout_s):
                t0 = time_s[s] - rule.approach_within_s
                far = np.flatnonzero((time_s >= t0) & (time_s < time_s[s])
                                     & (sf.centre_dist[:, a, b] >= rule.approach_from_cm * scale))
                if not len(far):
                    continue
                f0 = far[-1]
                out.append((f0, s, a, b))
    return out


def social_measures(tracks: Tracks, individual: int, px_per_cm: float | None, rule: SocialRule,
                    start_s: float, end_s: float, sf: SocialFrames | None = None) -> dict[str, float]:
    """Every social kind for one animal (the group kinds are the same for each)."""
    time_s = tracks.time_s
    n = tracks.n_individuals
    if n < 2:
        return {k: math.nan for k in SOCIAL_KINDS}
    sf = sf or social_frames(tracks, px_per_cm, rule)
    dt = np.diff(time_s, append=time_s[-1] + (np.median(np.diff(time_s)) if len(time_s) > 1 else 0.0))
    inside = np.clip(np.minimum(time_s + dt, end_s) - np.maximum(time_s, start_s), 0.0, None)
    win = inside > 0
    scale = px_per_cm or 1.0
    i = individual
    others = [j for j in range(n) if j != i]

    def seconds(flag: np.ndarray) -> float:
        return float(inside[flag].sum())

    any_contact = sf.contact.any((1, 2))
    all_known = sf.known[:, 0, 1] if n == 2 else np.all([sf.known[:, a, b] for a in range(n) for b in range(n) if a != b],
                                                          axis=0)
    out: dict[str, float] = {}
    out["contact_time"] = seconds(any_contact)
    out["contact_bouts"] = float(sum(1 for s, _ in _bouts(any_contact, time_s, rule.min_bout_s) if win[s]))
    pair = [sf.centre_dist[:, a, b] for a in range(n) for b in range(a + 1, n)]
    mean_d = np.nanmean(np.stack(pair, 1), axis=1) if pair else np.full(len(time_s), np.nan)
    ok = win & np.isfinite(mean_d)
    out["mean_distance_between"] = (float((mean_d[ok] * inside[ok]).sum() / inside[ok].sum()) / scale
                                    if ok.any() else math.nan)
    out["apart_time"] = seconds(all_known & ~any_contact)
    out["contact_time_own"] = seconds(sf.contact[:, i, others].any(1))
    out["nose_nose_time"] = seconds(sf.nose_nose[:, i, others].any(1))
    out["nose_tail_time"] = seconds(sf.nose_tail[:, i, others].any(1))
    out["nose_body_time"] = seconds(sf.nose_body[:, i, others].any(1))
    out["nose_doubtful_time"] = seconds(sf.nose_doubtful[:, i]) if sf.nose_doubtful is not None else 0.0
    made = got = 0
    for f0, s, a, b in approaches(sf, time_s, rule, px_per_cm):
        if not win[s] or i not in (a, b):
            continue
        initiator = approach_initiator(tracks, f0, s, a, b)
        if initiator is None:
            continue
        if initiator == i:
            made += 1
        else:
            got += 1
    out["approaches"] = float(made)
    out["approached"] = float(got)
    return out


def approach_initiator(tracks: Tracks, f0: int, f1: int, a: int, b: int) -> int | None:
    """Which of the two closed the gap between frames ``f0`` and ``f1``: each animal's movement along
    the line towards the other; the one that moved more towards the other, if it did at least twice as
    much (else None: both came together)."""
    ca0, ca1 = tracks.point("body_centre", a)[f0], tracks.point("body_centre", a)[f1]
    cb0, cb1 = tracks.point("body_centre", b)[f0], tracks.point("body_centre", b)[f1]
    if not (np.isfinite(ca0).all() and np.isfinite(ca1).all() and np.isfinite(cb0).all() and np.isfinite(cb1).all()):
        return None
    u = cb0 - ca0
    norm = float(np.hypot(*u))
    if norm == 0:
        return None
    u = u / norm
    toward_a = float((ca1 - ca0) @ u)  # a moving towards b
    toward_b = float((cb1 - cb0) @ -u)  # b moving towards a
    if toward_a >= 2 * max(toward_b, 0.0) and toward_a > 0:
        return a
    if toward_b >= 2 * max(toward_a, 0.0) and toward_b > 0:
        return b
    return None
