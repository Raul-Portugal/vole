"""Bouts of a behaviour: from yes/no on a time grid to intervals and back, and how two scorings agree.

Agreement is reported three ways (`docs/PHENOTYPING.md` section 3), because people disagree most
about where a bout starts and ends:

* **moments**: Cohen's kappa over the grid moments both scorings cover;
* **bouts**: a bout of one scoring is matched to a bout of the other when they overlap by at least
  ``min_overlap`` of the shorter of the two (one to one, largest overlap first); precision, recall
  and F1 follow;
* **totals**: seconds and number of bouts in the stretch, per video (compared across videos with
  the intraclass correlation in `vole.agreement`).
"""

from __future__ import annotations

import numpy as np

from vole.agreement import cohen_kappa


def bouts_from_flags(time_s: np.ndarray, flag: np.ndarray, min_s: float = 0.0, gap_s: float = 0.0,
                     step_s: float | None = None) -> list[tuple[float, float]]:
    """Intervals where ``flag`` is true. Gaps no longer than ``gap_s`` are joined first, then bouts
    shorter than ``min_s`` dropped. A moment covers ``step_s`` (default: the grid step) from its
    time, so one true moment is a bout one step long."""
    time_s = np.asarray(time_s, float)
    flag = np.asarray(flag, bool)
    if len(time_s) == 0:
        return []
    step = step_s if step_s is not None else (float(np.median(np.diff(time_s))) if len(time_s) > 1 else 0.0)
    padded = np.concatenate([[False], flag, [False]])
    starts = np.flatnonzero(~padded[:-1] & padded[1:])
    stops = np.flatnonzero(padded[:-1] & ~padded[1:])  # exclusive
    out: list[list[float]] = []
    for a, b in zip(starts, stops, strict=True):
        t0, t1 = float(time_s[a]), float(time_s[b - 1] + step)
        if out and t0 - out[-1][1] <= gap_s + 1e-9:
            out[-1][1] = t1
        else:
            out.append([t0, t1])
    return [(a, b) for a, b in out if b - a >= min_s - 1e-9]


def flags_from_bouts(time_s: np.ndarray, bouts: list[tuple[float, float]]) -> np.ndarray:
    """Yes/no on the grid: a moment is in a bout when its time lies in [start, stop)."""
    time_s = np.asarray(time_s, float)
    out = np.zeros(len(time_s), bool)
    for a, b in bouts:
        out[(time_s >= a) & (time_s < b)] = True
    return out


def clip_bouts(bouts: list[tuple[float, float]], t0: float, t1: float) -> list[tuple[float, float]]:
    return [(max(a, t0), min(b, t1)) for a, b in bouts if min(b, t1) > max(a, t0)]


def moment_kappa(first: np.ndarray, second: np.ndarray, known: np.ndarray | None = None) -> float:
    """Cohen's kappa of two yes/no scorings over the moments in ``known``."""
    a, b = np.asarray(first, bool), np.asarray(second, bool)
    if known is not None:
        a, b = a[known], b[known]
    confusion = np.array([[np.sum(~a & ~b), np.sum(~a & b)], [np.sum(a & ~b), np.sum(a & b)]], float)
    return cohen_kappa(confusion)


def match_bouts(reference: list[tuple[float, float]], detected: list[tuple[float, float]],
                min_overlap: float = 0.5) -> dict[str, float]:
    """Bouts matched one to one when they overlap by at least ``min_overlap`` of the shorter one."""
    pairs = []
    for i, (a0, a1) in enumerate(reference):
        for j, (b0, b1) in enumerate(detected):
            ov = min(a1, b1) - max(a0, b0)
            if ov > 0 and ov >= min_overlap * min(a1 - a0, b1 - b0):
                pairs.append((ov, i, j))
    used_i, used_j = set(), set()
    for _ov, i, j in sorted(pairs, reverse=True):
        if i not in used_i and j not in used_j:
            used_i.add(i)
            used_j.add(j)
    matched = len(used_i)
    n_ref, n_det = len(reference), len(detected)
    precision = matched / n_det if n_det else float("nan")
    recall = matched / n_ref if n_ref else float("nan")
    f1 = 2 * matched / (n_ref + n_det) if n_ref + n_det else float("nan")
    return {"reference": n_ref, "detected": n_det, "matched": matched, "precision": precision,
            "recall": recall, "f1": f1}


def behaviour_measures(bouts: list[tuple[float, float]], t0: float, t1: float, unknown_s: float = 0.0,
                       per_minute: bool = True) -> dict[str, float | list[float]]:
    """The measures every behaviour gets, over the window [t0, t1): seconds, % of the window, bouts,
    mean and longest bout, latency to the first (the window's length when there is none), and
    seconds in each whole or part minute. ``unknown_s``: time in the window without the animal,
    reported so a low total can be told from a lost animal."""
    inside = clip_bouts(sorted(bouts), t0, t1)
    lengths = [b - a for a, b in inside]
    window = max(t1 - t0, 0.0)
    out: dict[str, float | list[float]] = {
        "seconds": float(sum(lengths)),
        "percent": 100.0 * sum(lengths) / window if window > 0 else float("nan"),
        "bouts": float(len(inside)),
        "mean_bout_s": float(np.mean(lengths)) if lengths else float("nan"),
        "longest_bout_s": float(max(lengths)) if lengths else 0.0,
        "latency_s": float(inside[0][0] - t0) if inside else window,
        "unknown_s": float(unknown_s),
    }
    if per_minute:
        edges = np.arange(t0, t1, 60.0)
        out["seconds_per_minute"] = [float(sum(max(0.0, min(b, e + 60, t1) - max(a, e)) for a, b in inside)) for e in edges]
    return out
