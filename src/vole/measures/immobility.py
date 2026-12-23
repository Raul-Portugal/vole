"""When an animal is immobile (tail suspension, forced swim), from how much of its body changes
from frame to frame.

The signal is a track signal from ``vole.tracking.compartments``: ``changed_share``, the share of
the animal's pixels that differ from the previous frame, or ``shape_change``, the same after
lining the previous outline up on this frame's centre (a passive swing then hardly counts). It
is divided by the time between the
two frames (so a dropped frame is not a burst of movement and the threshold does not depend on
the frame rate), averaged over ``smooth_s`` seconds centred on each frame, and the animal is
immobile where that average is under ``threshold``. Immobile stretches shorter than
``min_bout_s`` count as movement. Frames without the animal are neither (unknown).

Since tail suspension's version 4 the signal is ``flow_residual``: the motion inside the animal (optical
flow) left after its rigid move, in animal sizes per second, which takes a passive swing out.

This follows the area-change approach of DBscorer (Can et al. / Ali et al.) and EthoVision's
mobility; their numeric thresholds do not transfer (other pictures, other frame rates), so the
threshold must be checked against a person's scoring on each set-up.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace

import numpy as np

from vole.tracks import Tracks

SIGNAL = "changed_share"
GAP_LIMIT = 2.5  # a frame further than this many usual frame times from the one before (a jump in the clock) is not
# compared with it (the same limit as vole.tracking.compartments.GAP_LIMIT)
LOW_FRAME_RATE = 12.0  # below this, immobility is not comparable with 30 fps videos (iMOSS at 10 fps: 6.5 s per mouse
# on average, 6 of 16 mice over 2 points; at 5 fps 15 s more immobile; session 33)
FLOW_SIGNAL = "flow_residual"  # (vole.tracking.compartments.FLOW_SIGNAL)
PER_SECOND_SIGNALS = ("changed_share_lagged", "changed_share_30", FLOW_SIGNAL)  # already divided by the time between
# the frames compared
OLDER_RULE = {FLOW_SIGNAL: ("changed_share_30", 3.5)}  # tracks made before a signal existed: the rule of the version
# before (tail suspension 3), its own threshold (the scales differ)

# what each signal measures, in words (the app's threshold box and the methods paragraph): unit, threshold range
# (low, high, step, decimals), and a sentence for "the line shows ..."
SIGNAL_WORDS = {
    FLOW_SIGNAL: ("body sizes per second", (0.02, 1.0, 0.01, 3),
                  "how much the body moved per second apart from swinging as a whole (in body sizes)"),
}
OUTLINE_WORDS = ("body areas per second", (0.5, 10.0, 0.25, 2), "how much of the body outline changed per second")


HEIGHT_SIGNAL = "body_height"  # (vole.tracking.compartments.HEIGHT_SIGNAL)
SHORT_SHARE = 0.5  # the body under half its usual height ...
SHORT_HOLD_S = 2.0  # ... for longer than this: shortened (possibly climbing its tail)
SHORT_WARN_S = 10.0  # more than this many seconds shortened in the window gives a warning


def shortened(tracks: Tracks, individual: int = 0) -> np.ndarray | None:
    """Frames in stretches longer than ``SHORT_HOLD_S`` where the outline is under ``SHORT_SHARE`` of its usual
    height (the median over the frames it was found): a mouse that has climbed its tail, or curls up and holds
    there. None for tracks made without the height."""
    if HEIGHT_SIGNAL not in tracks.signals:
        return None
    h = tracks.signals[HEIGHT_SIGNAL][:, individual].astype(float)
    out = np.zeros(len(h), bool)
    if not np.isfinite(h).any():
        return out
    short = np.nan_to_num(h, nan=np.inf) < SHORT_SHARE * float(np.nanmedian(h))
    t = tracks.time_s
    dt = frame_durations(t)
    edges = np.flatnonzero(np.diff(np.r_[0, short.astype(np.int8), 0]))
    for a, b in zip(edges[::2], edges[1::2], strict=True):
        if t[b - 1] + dt[b - 1] - t[a] > SHORT_HOLD_S:
            out[a:b] = True
    return out


def signal_words(signal: str) -> tuple[str, tuple[float, float, float, int], str]:
    """(unit, threshold range, what the line shows) for an immobility signal."""
    return SIGNAL_WORDS.get(signal, OUTLINE_WORDS)


@dataclass(frozen=True)
class ImmobilityRule:
    threshold: float = 3.5  # share of the body changing per second, averaged over smooth_s (chosen on
    # the owner's tail-suspension videos against a blind labelling, docs/notes/tail-suspension-each-mouse-has-its-own-start.md)
    signal: str = SIGNAL  # which track signal: "changed_share", "shape_change", "changed_share_lagged", "changed_share_30"
    # or "flow_residual"
    smooth_s: float = 1.0
    min_bout_s: float = 1.0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Immobility:
    rate: np.ndarray  # (T,) smoothed share of the body changing per second, NaN where unknown
    immobile: np.ndarray  # (T,) bool
    known: np.ndarray  # (T,) bool: the animal was found
    bouts: list[tuple[float, float]]  # immobile stretches (start, stop) in video time
    rule: ImmobilityRule


def _centred_mean(values: np.ndarray, time_s: np.ndarray, width_s: float) -> np.ndarray:
    """Mean of the finite values within ``width_s / 2`` seconds of each frame (NaN if none)."""
    ok = np.isfinite(values)
    csum = np.concatenate([[0.0], np.cumsum(np.where(ok, values, 0.0))])
    ccount = np.concatenate([[0], np.cumsum(ok)])
    lo = np.searchsorted(time_s, time_s - width_s / 2, side="left")
    hi = np.searchsorted(time_s, time_s + width_s / 2, side="right")
    count = ccount[hi] - ccount[lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(count > 0, (csum[hi] - csum[lo]) / np.maximum(count, 1), np.nan)


def _runs(flags: np.ndarray) -> list[tuple[int, int]]:
    """``(first, last)`` rows of each run of True."""
    if not flags.any():
        return []
    edges = np.diff(np.concatenate([[0], flags.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1, strict=True))


def frame_durations(time_s: np.ndarray) -> np.ndarray:
    if len(time_s) < 2:
        return np.zeros(len(time_s))
    dt = np.diff(time_s)
    return np.concatenate([dt, [float(np.median(dt))]])


def immobility(tracks: Tracks, rule: ImmobilityRule, individual: int = 0) -> Immobility:
    time_s = tracks.time_s
    if rule.signal in OLDER_RULE and rule.signal not in tracks.signals:
        older, threshold = OLDER_RULE[rule.signal]
        rule = replace(rule, signal=older, threshold=threshold)  # the returned rule says which was used
    if rule.signal == "changed_share_30" and rule.signal not in tracks.signals and SIGNAL in tracks.signals:
        # tracks made before the signal existed: consecutive frames, the same at 30 frames per second
        rule = replace(rule, signal=SIGNAL)
    if rule.signal not in tracks.signals:
        raise ValueError("these tracks have no record of how much the animal moved between frames "
                         f"(signal {rule.signal!r}); analyse the video with the compartment tracker")
    share = tracks.signals[rule.signal][:, individual].astype(float)
    gap = np.diff(time_s, prepend=math.nan)
    if rule.signal in PER_SECOND_SIGNALS:
        per_s = share
    else:
        if len(gap) > 1:  # a jump in the video's clock: the change across it is bounded, so it would read as stillness
            gap[gap > GAP_LIMIT * float(np.nanmedian(gap))] = math.nan
        with np.errstate(invalid="ignore", divide="ignore"):
            per_s = share / gap
    known = tracks.found(individual)
    rate = np.where(known, _centred_mean(per_s, time_s, rule.smooth_s), np.nan)
    immobile = known & np.isfinite(rate) & (rate < rule.threshold)
    dt = frame_durations(time_s)
    bouts = []
    for a, b in _runs(immobile):
        if float(dt[a:b + 1].sum()) < rule.min_bout_s:
            immobile[a:b + 1] = False
        else:
            bouts.append((float(time_s[a]), float(time_s[b] + dt[b])))
    return Immobility(rate=rate, immobile=immobile, known=known, bouts=bouts, rule=rule)


def immobility_measures(imm: Immobility, time_s: np.ndarray, start_s: float, end_s: float) -> dict[str, float]:
    """Immobile and mobile time, latency to the first immobile stretch, the longest stretch and
    the number of stretches, within ``[start_s, end_s)``. Stretches are cut at the window's
    edges; one already going on when the window opens gives a latency of 0. All are empty (NaN) when
    nothing is known about the animal there (it was never found, or the video ended before): 0 s
    would say it was watched and never still."""
    dt = frame_durations(time_s)
    inside = np.clip(np.minimum(time_s + dt, end_s) - np.maximum(time_s, start_s), 0.0, None)
    cut = [(max(a, start_s), min(b, end_s)) for a, b in imm.bouts if b > start_s and a < end_s]
    if not float(inside[imm.known].sum()) > 0:
        return dict.fromkeys(("immobile_time", "mobile_time", "immobile_latency", "immobile_longest", "immobile_bouts"),
                             math.nan)
    return {
        "immobile_time": float(inside[imm.immobile].sum()),
        "mobile_time": float(inside[imm.known & ~imm.immobile].sum()),
        "immobile_latency": (cut[0][0] - start_s) if cut else math.nan,
        "immobile_longest": max((b - a for a, b in cut), default=0.0),
        "immobile_bouts": float(len(cut)),
    }


BORDER_SHARE = 0.2  # "close to the threshold": within this share of it, either side


def borderline(tracks: Tracks, rule: ImmobilityRule, individual: int, start_s: float, end_s: float,
               share: float = BORDER_SHARE) -> dict[str, float]:
    """How sure one animal's result is: the seconds of ``[start_s, end_s)`` on which its (smoothed) movement was
    within ``share`` of the threshold either side (``near_s``), and its immobile time with the threshold that much
    lower and higher (``low_s`` at ``low``, ``high_s`` at ``high``). A mouse with much time near the threshold
    is the one to check by hand."""
    t = tracks.time_s
    dt = frame_durations(t)
    inside = np.clip(np.minimum(t + dt, end_s) - np.maximum(t, start_s), 0.0, None)
    imm = immobility(tracks, rule, individual)
    thr = imm.rule.threshold  # (the rule actually used: older tracks fall back to an older one)
    lo, hi = thr * (1 - share), thr * (1 + share)
    near = imm.known & (imm.rate >= lo) & (imm.rate <= hi)
    out = {"near_s": float(inside[near].sum()), "low": lo, "high": hi}
    for name, value in (("low_s", lo), ("high_s", hi)):
        other = immobility(tracks, replace(imm.rule, threshold=value), individual)
        out[name] = float(inside[other.immobile].sum())
    return out

