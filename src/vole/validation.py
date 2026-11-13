"""The two-minute check: how far is the tracking from where a person says the animal is?

After a run the user is shown a few dozen frames of their own video **without** the tracker's
marks and clicks the middle of the animal's body on each (or says there is no animal in view).
Comparing those clicks with the track gives a measured error on the user's own setup, which is
what "validated" means in this program.

Two kinds of frame are shown, and reported separately because they answer different questions:

* frames picked **at random**, evenly spread over the analysis window. Their error is a fair
  estimate of the error of the whole track;
* frames the tracker itself marked **doubtful or not found**. Their error says whether the
  tracker's doubts point at real trouble.

The frames are shown without marks on purpose. A person asked to confirm a mark that is already
on the screen tends to agree with it, which would make the tracker look better than it is.

A person's click is itself uncertain by a millimetre or two (where exactly is the middle of a
mouse?), so an error of that size is agreement, not a fault.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from vole.arena import Arena
from vole.tracks import BODY_CENTRE, FrameState, Tracks

RANDOM = "random"
DOUBTFUL = "doubtful"
POSITION = "position"  # the user clicked the animal
NO_ANIMAL = "no_animal"  # the user says no animal is in view
CANNOT_TELL = "cannot_tell"  # the user could not judge this frame

# What counts as needing attention (docs/DESIGN.md section 12, bars for real frames).
MEDIAN_ERROR_LIMIT_CM = 0.5
MEDIAN_ERROR_LIMIT_BODY = 0.10  # used when the arena has no scale
MISSED_LIMIT = 0.05


@dataclass(frozen=True)
class CheckFrame:
    frame: int  # video frame number
    reason: str  # RANDOM or DOUBTFUL


@dataclass(frozen=True)
class Answer:
    frame: int
    reason: str
    verdict: str  # POSITION, NO_ANIMAL or CANNOT_TELL
    x: float | None = None  # picture pixels, for POSITION
    y: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Answer:
        return cls(**{k: data[k] for k in cls.__dataclass_fields__ if k in data})


def choose_check_frames(
    tracks: Tracks, window_s: tuple[float, float], n_random: int = 20, n_doubtful: int = 10,
    seed: int = 0, individual: int = 0,
) -> list[CheckFrame]:
    """Frames to show, in video order.

    Random frames: the window is cut into ``n_random`` equal stretches of time and one frame is
    drawn from each, so the sample covers the whole test. Doubtful frames: up to ``n_doubtful``
    separate stretches in which the tracker was doubtful or found nothing, one frame from each.
    The same ``seed`` always gives the same frames.
    """
    rng = np.random.default_rng(seed)
    t0, t1 = window_s
    rows = np.flatnonzero((tracks.time_s >= t0) & (tracks.time_s < t1))
    if len(rows) == 0:
        return []
    chosen: dict[int, str] = {}
    edges = np.linspace(t0, min(t1, float(tracks.time_s[rows[-1]]) + 1e-9), max(n_random, 1) + 1)
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        if n_random <= 0:
            break
        inside = rows[(tracks.time_s[rows] >= a) & (tracks.time_s[rows] < b)]
        if len(inside):
            chosen[int(rng.choice(inside))] = RANDOM

    state = tracks.state[:, individual]
    bad = np.zeros(tracks.n_frames, bool)
    bad[rows] = (state[rows] == FrameState.DOUBTFUL) | (state[rows] == FrameState.NOT_FOUND)
    starts = np.flatnonzero(bad & ~np.concatenate([[False], bad[:-1]]))
    stops = np.flatnonzero(bad & ~np.concatenate([bad[1:], [False]]))
    stretches = list(zip(starts, stops, strict=True))
    order = rng.permutation(len(stretches))
    n_taken = 0
    for j in order:
        if n_taken >= n_doubtful:
            break
        a, b = stretches[j]
        free = [r for r in range(a, b + 1) if r not in chosen]
        if free:
            chosen[int(rng.choice(free))] = DOUBTFUL
            n_taken += 1
    return [CheckFrame(int(tracks.frame[r]), chosen[r]) for r in sorted(chosen)]


# ---------------------------------------------------------------------------- scoring
def _plain_zone(arena: Arena, xy: np.ndarray) -> tuple[str | None, float]:
    """The zone a point lies in (deepest inside wins; ``None`` if in none), and how close the
    point is to the edge of another zone, in pixels (0 or less means inside that other zone)."""
    names = arena.zone_names
    sd = np.array([arena.signed_distance(n, xy[None, :])[0] for n in names])
    best = int(np.argmax(sd))
    zone = names[best] if sd[best] >= 0 else None
    others = np.delete(sd, best)
    to_other = float(-others.max()) if len(others) else float("inf")
    return zone, to_other


def _spread(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    v = np.asarray(values, float)
    return {"median": float(np.median(v)), "p95": float(np.percentile(v, 95)), "max": float(v.max()),
            "mean": float(v.mean())}


def _group(rows: list[dict[str, Any]], px_per_cm: float | None, body_px: float) -> dict[str, Any]:
    errors = [r["error_px"] for r in rows if r["error_px"] is not None]
    zone_rows = [r for r in rows if r["zone_clicked"] is not None or r["zone_tracked"] is not None]
    zone_rows = [r for r in zone_rows if r["verdict"] == POSITION and r["tracked_x"] is not None]
    different = [r for r in zone_rows if r["zone_clicked"] != r["zone_tracked"]]
    out: dict[str, Any] = {
        "n_shown": len(rows),
        "n_cannot_tell": sum(r["verdict"] == CANNOT_TELL for r in rows),
        "n_both": len(errors),
        "n_missed": sum(r["verdict"] == POSITION and r["tracked_x"] is None for r in rows),
        "n_false": sum(r["verdict"] == NO_ANIMAL and r["tracked_x"] is not None for r in rows),
        "n_agree_absent": sum(r["verdict"] == NO_ANIMAL and r["tracked_x"] is None for r in rows),
        "error_px": _spread(errors),
        "error_cm": _spread([e / px_per_cm for e in errors]) if px_per_cm else None,
        "error_body_lengths": _spread([e / body_px for e in errors]) if body_px > 0 else None,
        "zone": {"n_compared": len(zone_rows), "n_same": len(zone_rows) - len(different),
                 "n_different": len(different),
                 "n_different_near_line": sum(bool(r["near_line"]) for r in different)},
    }
    return out


def summarise(
    tracks: Tracks, arena: Arena, answers: list[Answer], point: str = BODY_CENTRE, individual: int = 0,
    near_line_cm: float = 1.0,
) -> dict[str, Any]:
    """Compare the user's answers with the track. Returns plain data that can be stored as JSON.

    ``tracks`` should be the tracker's own output, before any correction, so that the check
    measures the tracker and not the person who corrected it.
    """
    lengths = tracks.length[:, individual]
    body_px = float(np.nanmedian(lengths)) if np.isfinite(lengths).any() else 0.0
    near_px = near_line_cm * arena.px_per_cm if arena.px_per_cm else 0.1 * body_px
    pts = tracks.point(point, individual)
    rows: list[dict[str, Any]] = []
    for a in answers:
        row = int(np.searchsorted(tracks.frame, a.frame))
        in_track = row < tracks.n_frames and int(tracks.frame[row]) == a.frame
        tracked = pts[row].astype(float) if in_track and np.isfinite(pts[row]).all() else None
        r: dict[str, Any] = {
            "frame": a.frame, "reason": a.reason, "verdict": a.verdict, "x": a.x, "y": a.y,
            "time_s": float(tracks.time_s[row]) if in_track else None,
            "tracked_x": float(tracked[0]) if tracked is not None else None,
            "tracked_y": float(tracked[1]) if tracked is not None else None,
            "state": FrameState(int(tracks.state[row, individual])).name.lower() if in_track else None,
            "error_px": None, "zone_clicked": None, "zone_tracked": None, "near_line": False,
        }
        if tracked is not None:
            r["zone_tracked"], _ = _plain_zone(arena, tracked)
        if a.verdict == POSITION:
            click = np.array([a.x, a.y], float)
            r["zone_clicked"], to_other = _plain_zone(arena, click)
            r["near_line"] = bool(to_other <= near_px)
            if tracked is not None:
                r["error_px"] = float(np.hypot(*(tracked - click)))
        rows.append(r)
    summary: dict[str, Any] = {
        "point": point, "px_per_cm": arena.px_per_cm, "body_length_px": body_px,
        "near_line_cm": near_line_cm if arena.px_per_cm else None,
        "n_answers": len(rows),
        RANDOM: _group([r for r in rows if r["reason"] == RANDOM], arena.px_per_cm, body_px),
        DOUBTFUL: _group([r for r in rows if r["reason"] == DOUBTFUL], arena.px_per_cm, body_px),
        "frames": rows,
    }
    summary["attention"] = attention(summary)
    return summary


def attention(summary: dict[str, Any]) -> list[str]:
    """Plain sentences about anything in the random sample that should stop the user from
    trusting the results as they are. Empty when nothing stands out."""
    g = summary[RANDOM]
    out: list[str] = []
    judged = g["n_shown"] - g["n_cannot_tell"]
    if judged == 0:
        return ["No frame of the random sample was judged, so the tracking has not been checked."]
    if g["error_cm"] is not None and g["error_cm"]["median"] > MEDIAN_ERROR_LIMIT_CM:
        out.append(f"The typical distance between your marks and the tracking is "
                   f"{g['error_cm']['median']:.2f} cm, more than the {MEDIAN_ERROR_LIMIT_CM:g} cm this "
                   "program aims for.")
    elif g["error_cm"] is None and g["error_body_lengths"] is not None and (
            g["error_body_lengths"]["median"] > MEDIAN_ERROR_LIMIT_BODY):
        out.append(f"The typical distance between your marks and the tracking is "
                   f"{100 * g['error_body_lengths']['median']:.0f}% of the animal's length, more than "
                   f"the {100 * MEDIAN_ERROR_LIMIT_BODY:.0f}% this program aims for.")
    if g["n_false"]:
        out.append(f"On {g['n_false']} of the {judged} random frames you judged, the tracking reported an "
                   "animal where you saw none.")
    if g["n_missed"] > MISSED_LIMIT * judged:
        out.append(f"On {g['n_missed']} of the {judged} random frames you judged, you saw the animal and "
                   "the tracking did not find it.")
    z = g["zone"]
    clear = z["n_different"] - z["n_different_near_line"]
    if clear:
        out.append(f"On {clear} of {z['n_compared']} frames your mark and the tracking are in different "
                   "zones, away from any zone line.")
    return out


def _length(spread: dict[str, float], key: str, unit: str) -> str:
    return f"{spread[key]:.2f} {unit}" if unit == "cm" else f"{spread[key]:.1f} {unit}"


def _frames(n: int) -> str:
    return "1 frame" if n == 1 else f"{n} frames"


def words(summary: dict[str, Any]) -> str:
    """The result of the check in plain sentences, for the screen and for the methods text."""
    g, d = summary[RANDOM], summary[DOUBTFUL]
    judged = g["n_shown"] - g["n_cannot_tell"]
    if judged == 0:
        return "The tracking has not been checked against your own marks."
    spread, unit = (g["error_cm"], "cm") if g["error_cm"] is not None else (g["error_px"], "pixels")
    parts = []
    if spread is not None:
        parts.append(
            f"On {g['n_both']} frames picked at random, the tracked body centre was a median "
            f"{_length(spread, 'median', unit)} from your mark (largest {_length(spread, 'max', unit)}).")
    else:
        parts.append(f"{judged} frames picked at random were judged; none could be compared by position.")
    z = g["zone"]
    if z["n_compared"]:
        text = f"Your mark and the tracking were in the same zone on {z['n_same']} of {z['n_compared']} frames"
        if z["n_different"]:
            text += (f"; of the {z['n_different']} that differ, {z['n_different_near_line']} had your mark "
                     f"within {summary['near_line_cm']:g} cm of a zone line" if summary.get("near_line_cm")
                     else f"; {z['n_different']} differ")
        parts.append(text + ".")
    if g["n_missed"]:
        parts.append(f"On {_frames(g['n_missed'])} you saw the animal and the tracking did not find it.")
    if g["n_false"]:
        parts.append(f"On {_frames(g['n_false'])} the tracking reported an animal where you saw none.")
    dj = d["n_shown"] - d["n_cannot_tell"]
    if dj:
        ds = d["error_cm"] if d["error_cm"] is not None else d["error_px"]
        text = f"On {dj} further frames, which the tracking itself had marked as worth a look"
        if ds is not None:
            text += f", the median distance was {_length(ds, 'median', unit)} (largest {_length(ds, 'max', unit)})"
        if d["n_missed"]:
            text += f"; the animal was visible but not found on {d['n_missed']}"
        parts.append(text + ".")
    return " ".join(parts)


LIMITS = ("A check of this size shows the typical error. It cannot rule out a fault that is rare or "
          "confined to one part of the video, so also look at the stretches marked on the Review "
          "timeline.")
