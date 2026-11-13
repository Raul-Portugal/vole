"""Scoring a tracker's output against ground truth.

Both sides are :class:`~vole.tracks.Tracks`. Every number returned is a plain float or int so
results can be stored as JSON and compared over time.

Definitions used throughout (and in docs/DESIGN.md section 12):

* **present**: the truth has a position for the animal on this frame and enough of it is
  visible (``visible_fraction >= min_visible``). Frames where the animal is mostly hidden are
  scored separately, because "not found" is a correct answer there.
* **absent**: the truth says there is no animal (state ``NOT_FOUND``).
* **gross error**: the reported body centre is more than half a body length from the truth.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from vole.tracks import BODY_CENTRE, NOSE, TAIL_BASE, FrameState, Tracks

GROSS_ERROR_BODY_LENGTHS = 0.5
STILL_SPEED_BODY_LENGTHS_PER_S = 0.05  # truth slower than this counts as "resting" (~0.5 cm/s for a mouse)


def _align(pred: Tracks, truth: Tracks) -> tuple[np.ndarray, np.ndarray]:
    """Row numbers in ``pred`` and ``truth`` for the frames both contain."""
    common, ip, it = np.intersect1d(pred.frame, truth.frame, return_indices=True)
    return ip, it


def _stats(d: np.ndarray) -> dict[str, float]:
    if len(d) == 0:
        return {"n": 0, "median": float("nan"), "mean": float("nan"), "p95": float("nan"), "max": float("nan")}
    return {
        "n": int(len(d)),
        "median": float(np.median(d)),
        "mean": float(np.mean(d)),
        "p95": float(np.percentile(d, 95)),
        "max": float(np.max(d)),
    }


def _scaled(stats: dict[str, float], factor: float) -> dict[str, float]:
    return {k: (v if k == "n" else v * factor) for k, v in stats.items()}


def angle_difference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Smallest signed difference between two angles in radians, in (-pi, pi]."""
    return np.arctan2(np.sin(a - b), np.cos(a - b))


def path_length(xy: np.ndarray) -> float:
    """Sum of straight-line steps between consecutive rows; rows with NaN break the path."""
    step = np.hypot(*np.diff(xy, axis=0).T)
    return float(np.nansum(step))


def compare_tracks(
    pred: Tracks,
    truth: Tracks,
    *,
    individual: int = 0,
    truth_individual: int | None = None,
    visible_fraction: np.ndarray | None = None,
    min_visible: float = 0.5,
    px_per_cm: float | None = None,
) -> dict[str, Any]:
    """Score one animal's predicted track against the truth.

    ``visible_fraction`` is the truth's per-frame share of the body that can be seen, shape
    ``(T,)`` or ``(T, I)`` aligned with ``truth``; if omitted, the animal counts as fully
    visible whenever it is present.
    """
    ti = individual if truth_individual is None else truth_individual
    ip, it = _align(pred, truth)
    truth_frames_not_analysed = truth.n_frames - len(it)

    t_state = truth.state[it, ti]
    t_centre = truth.point(BODY_CENTRE, ti)[it]
    t_has = np.isfinite(t_centre).all(axis=1) & (t_state != FrameState.NOT_FOUND)
    if visible_fraction is None:
        vis = np.ones(len(it))
    else:
        vf = np.asarray(visible_fraction, float)
        vis = (vf[:, ti] if vf.ndim == 2 else vf)[it]
    present = t_has & (vis >= min_visible)
    hidden = t_has & ~present
    absent = ~t_has

    # frames of the truth that the tracker did not return at all count as misses
    all_centre = truth.point(BODY_CENTRE, ti)
    all_has = np.isfinite(all_centre).all(axis=1) & (truth.state[:, ti] != FrameState.NOT_FOUND)
    if visible_fraction is not None:
        all_has &= (vf[:, ti] if vf.ndim == 2 else vf) >= min_visible
    not_returned = np.ones(truth.n_frames, bool)
    not_returned[it] = False
    present_not_returned = int((all_has & not_returned).sum())

    p_centre = pred.point(BODY_CENTRE, individual)[ip]
    p_has = np.isfinite(p_centre).all(axis=1)
    p_state = pred.state[ip, individual]
    p_doubtful = p_state == FrameState.DOUBTFUL

    body_len = float(np.nanmedian(truth.length[it, ti][t_has])) if t_has.any() else float("nan")

    out: dict[str, Any] = {
        "frames": {
            "compared": int(len(it)),
            "truth_frames_not_analysed": int(truth_frames_not_analysed),
            "present": int(present.sum()),
            "hidden": int(hidden.sum()),
            "absent": int(absent.sum()),
        },
        "body_length_px": body_len,
    }

    # ---- is the animal found when it is there, and not invented when it is not?
    n_present, n_absent = int(present.sum()) + present_not_returned, int(absent.sum())
    out["found"] = {
        "rate_when_present": float((p_has & present).sum() / n_present) if n_present else float("nan"),
        "missed_when_present": int((~p_has & present).sum()) + present_not_returned,
        "positions_when_absent": int((p_has & absent).sum()),
        "rate_when_absent": float((p_has & absent).sum() / n_absent) if n_absent else float("nan"),
    }

    # ---- how far is the reported body centre from the truth?
    both = present & p_has
    err = np.hypot(*(p_centre[both] - t_centre[both]).T)
    centre = {"px": _stats(err)}
    if np.isfinite(body_len) and body_len > 0:
        centre["percent_body_length"] = _scaled(centre["px"], 100.0 / body_len)
        gross = err > GROSS_ERROR_BODY_LENGTHS * body_len
    else:
        gross = np.zeros(len(err), bool)
    if px_per_cm:
        centre["mm"] = _scaled(centre["px"], 10.0 / px_per_cm)
    centre["gross_errors"] = int(gross.sum())
    centre["gross_error_rate"] = float(gross.mean()) if len(gross) else float("nan")
    out["centre_error"] = centre

    # ---- other named points
    for name in (NOSE, TAIL_BASE):
        if pred.has_keypoint(name) and truth.has_keypoint(name):
            tp, pp = truth.point(name, ti)[it], pred.point(name, individual)[ip]
            ok = present & np.isfinite(tp).all(axis=1) & np.isfinite(pp).all(axis=1)
            e = np.hypot(*(pp[ok] - tp[ok]).T)
            entry = {"px": _stats(e), "reported_rate": float(ok.sum() / n_present) if n_present else float("nan")}
            if px_per_cm:
                entry["mm"] = _scaled(entry["px"], 10.0 / px_per_cm)
            out[f"{name}_error"] = entry

    # ---- heading
    t_ori, p_ori = truth.orientation[it, ti], pred.orientation[ip, individual]
    ok = present & np.isfinite(t_ori) & np.isfinite(p_ori)
    if ok.any():
        d = np.abs(np.degrees(angle_difference(p_ori[ok], t_ori[ok])))
        out["heading_error"] = {
            "deg": _stats(d),
            "flip_rate": float((d > 90).mean()),
            "reported_rate": float(ok.sum() / n_present) if n_present else float("nan"),
        }

    # ---- distance travelled, over consecutive frames where both sides have a position
    pair = both[1:] & both[:-1]
    t_step = np.hypot(*(t_centre[1:] - t_centre[:-1]).T)
    p_step = np.hypot(*(p_centre[1:] - p_centre[:-1]).T)
    t_dist, p_dist = float(t_step[pair].sum()), float(p_step[pair].sum())
    # While the animal rests, any path the tracker reports beyond the true (tiny) movement is
    # tracking jitter being counted as walking.
    dt = np.diff(truth.time_s[it])
    if np.isfinite(body_len) and body_len > 0:
        still = pair & (t_step < STILL_SPEED_BODY_LENGTHS_PER_S * body_len * dt)
    else:
        still = pair & (t_step == 0)
    still_minutes = float(dt[still].sum() / 60.0)
    excess = float((p_step[still] - t_step[still]).sum())
    distance = {
        "truth_px": t_dist,
        "reported_px": p_dist,
        "ratio": p_dist / t_dist if t_dist > 0 else float("nan"),
        "excess_while_resting_px": excess,
        "resting_minutes": still_minutes,
        "excess_while_resting_px_per_min": excess / still_minutes if still_minutes > 0 else float("nan"),
    }
    if px_per_cm and still_minutes > 0:
        distance["excess_while_resting_cm_per_min"] = distance["excess_while_resting_px_per_min"] / px_per_cm
    out["distance"] = distance

    # ---- do the frames marked doubtful point at the real problems, without crying wolf?
    problem = np.zeros(len(it), bool)
    problem[np.flatnonzero(both)[gross]] = True  # reported, but far from the truth
    problem |= p_has & absent  # reported an animal that is not there
    n_problem = int(problem.sum())
    analysed = p_state != FrameState.NOT_ANALYSED
    out["doubtful"] = {
        "problem_frames": n_problem,
        "problems_marked": float((problem & p_doubtful).sum() / n_problem) if n_problem else float("nan"),
        "share_of_frames_marked": float(p_doubtful.sum() / analysed.sum()) if analysed.any() else float("nan"),
    }
    return out
