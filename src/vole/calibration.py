"""A threshold for still or moving suggested from the user's own scoring (tail suspension, forced swim,
freezing).

The user scores a few mice by hand on Validate; each threshold the signal allows is tried, and the one under
which the software agrees best with the person (on average over the mice, each mouse weighing the same) is
suggested. Time within ``MARGIN_S`` of each change the person marked is left out, as DBscorer does (Kara et
al. 2021): a key is pressed a moment after the mouse starts or stops, and people disagree about the exact
moment. With two mice or more, each mouse is also checked with the threshold chosen on the others only (its
agreement and its still time against the person's), the only fair picture of how the suggestion will do on
mice nobody scored. Ties go to the threshold nearest the one in use.

No interface code: the application's Validate step calls :func:`suggest_threshold` through the session.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from vole.measures.immobility import ImmobilityRule, frame_durations, immobility, signal_words
from vole.scoring import IMMOBILE, MOBILE, labels_at
from vole.tracks import IntervalLayer, Tracks

MARGIN_S = 1.5  # time on each side of a change the person marked that is left out of the agreement
MIN_SCORED_S = 30.0  # less scored time than this (after the margins) is too little to suggest from


@dataclass
class ScoredMouse:
    """One mouse the user scored by hand: its tracks, which animal, the person's layer and the stretch scored."""
    name: str
    tracks: Tracks
    animal: int
    layer: IntervalLayer
    stretch: tuple[float, float]


@dataclass
class _Prepared:
    name: str
    tracks: Tracks
    animal: int
    rows: np.ndarray  # frames inside the stretch that the person labelled and that are not near a change
    weight: np.ndarray  # their durations
    person: np.ndarray  # the person's still (True) / moving on them
    all_rows: np.ndarray  # every frame inside the stretch the person labelled (for the still time)
    all_weight: np.ndarray
    all_person: np.ndarray


@dataclass
class ThresholdSuggestion:
    threshold: float  # the suggestion
    current: float  # the threshold in use
    agree: float  # share of the scored time (margins left out) on which the software agrees with the person, mean
    # over the mice, with the suggestion ...
    agree_current: float  # ... and with the threshold in use
    n_mice: int
    scored_s: float  # scored time used (after the margins), all mice together
    left_out_s: float  # time left out around the person's changes
    held_out: list[dict] = field(default_factory=list)  # with 2+ mice, per mouse: name, threshold (chosen on the
    # others), agree, person_s, software_s (still time over its stretch)
    unit: str = ""


def candidate_thresholds(signal: str, in_use: float | None = None) -> np.ndarray:
    """Every threshold the box for this signal offers (its range and step), and the one ``in_use``: a test's
    default may lie between two steps (forced swim's 0.225), and without it the suggestion could be worse than
    what it replaces."""
    _, (low, high, step, _), _ = signal_words(signal)
    grid = np.round(np.arange(low, high + step / 2, step), 6)
    return grid if in_use is None else np.unique(np.append(grid, float(in_use)))


def _prepare(m: ScoredMouse, margin_s: float) -> _Prepared | None:
    t = m.tracks.time_s
    dt = frame_durations(t)
    lab = labels_at(m.layer, t)
    inside = (t >= m.stretch[0]) & (t < m.stretch[1])
    labelled = inside & np.isin(lab, [IMMOBILE, MOBILE])
    changes = []
    order = np.argsort(m.layer.start_s)
    starts, stops = np.asarray(m.layer.start_s)[order], np.asarray(m.layer.stop_s)[order]
    labels = [m.layer.label[i] for i in order]
    for k in range(1, len(labels)):
        if labels[k] != labels[k - 1] or starts[k] > stops[k - 1] + 1e-6:
            changes.append(float(starts[k]))
    near = np.zeros(len(t), bool)
    for c in changes:
        near |= np.abs(t - c) < margin_s
    rows = np.flatnonzero(labelled & ~near)
    all_rows = np.flatnonzero(labelled)
    if not len(all_rows):
        return None
    return _Prepared(m.name, m.tracks, m.animal, rows, dt[rows], lab[rows] == IMMOBILE,
                     all_rows, dt[all_rows], lab[all_rows] == IMMOBILE)


def _agreement(p: _Prepared, still: np.ndarray, known: np.ndarray) -> float:
    ok = known[p.rows]
    w = p.weight[ok]
    if w.sum() <= 0:
        return float("nan")
    return float(w[(still[p.rows] == p.person)[ok]].sum() / w.sum())


def suggest_threshold(mice: list[ScoredMouse], rule: ImmobilityRule, margin_s: float = MARGIN_S,
                      ) -> ThresholdSuggestion | None:
    """The threshold under which the software agrees best with the person's scoring (see the module text), or
    None if there is too little scored time or the tracks lack the rule's signal (made by an older version)."""
    prepared = [p for p in (_prepare(m, margin_s) for m in mice) if p is not None]
    # a mouse whose every scored moment is close to a change has nothing to agree on
    prepared = [p for p in prepared if p.weight.sum() > 0]
    if not prepared or any(rule.signal not in p.tracks.signals for p in prepared):
        return None
    scored = float(sum(p.weight.sum() for p in prepared))
    if scored < MIN_SCORED_S:
        return None
    grid = candidate_thresholds(rule.signal, rule.threshold)
    # agreement[i, j]: mouse i under threshold j; still time per mouse too (for the held-out check)
    agree = np.full((len(prepared), len(grid)), np.nan)
    still_s = np.zeros((len(prepared), len(grid)))
    for i, p in enumerate(prepared):
        for j, thr in enumerate(grid):
            imm = immobility(p.tracks, replace(rule, threshold=float(thr)), p.animal)
            agree[i, j] = _agreement(p, imm.immobile, imm.known)
            ok = imm.known[p.all_rows]
            still_s[i, j] = float(p.all_weight[ok & imm.immobile[p.all_rows]].sum())
    seen = np.isfinite(agree).any(axis=1)  # a mouse not found in its scored time has no agreement either
    if not seen.any():
        return None
    prepared, agree, still_s = [p for p, s in zip(prepared, seen, strict=True) if s], agree[seen], still_s[seen]
    scored = float(sum(p.weight.sum() for p in prepared))

    def best(rows: list[int]) -> int:
        score = np.nanmean(agree[rows], axis=0)
        top = np.nanmax(score)
        tied = np.flatnonzero(score >= top - 1e-9)
        return int(tied[np.argmin(np.abs(grid[tied] - rule.threshold))])

    everyone = list(range(len(prepared)))
    j = best(everyone)
    now = []
    for p in prepared:
        imm = immobility(p.tracks, rule, p.animal)
        now.append(_agreement(p, imm.immobile, imm.known))
    held = []
    if len(prepared) >= 2:
        for i, p in enumerate(prepared):
            k = best([r for r in everyone if r != i])
            held.append({"name": p.name, "threshold": float(grid[k]), "agree": float(agree[i, k]),
                         "person_s": float(p.all_weight[p.all_person].sum()), "software_s": float(still_s[i, k])})
    return ThresholdSuggestion(
        threshold=float(grid[j]), current=float(rule.threshold), agree=float(np.nanmean(agree[:, j])),
        agree_current=float(np.nanmean(now)), n_mice=len(prepared), scored_s=scored,
        left_out_s=float(sum(p.all_weight.sum() - p.weight.sum() for p in prepared)), held_out=held,
        unit=signal_words(rule.signal)[0])


def suggestion_words(s: ThresholdSuggestion, still: str = "immobile") -> str:
    """The suggestion in plain words for the Validate step."""
    mice = "1 mouse" if s.n_mice == 1 else f"{s.n_mice} mice"
    text = f"From {mice} scored by hand ({s.scored_s / 60:.1f} min, leaving out {MARGIN_S:g} s around each change you marked): "
    if s.threshold == s.current:
        text += (f"the threshold in use ({s.current:g}) already agrees best with you, on {100 * s.agree:.0f}% of "
                 "that time.")
    else:
        text += (f"a threshold of {s.threshold:g} agrees with you on {100 * s.agree:.0f}% of that time; the one in "
                 f"use ({s.current:g}) on {100 * s.agree_current:.0f}%.")
    if s.held_out:
        diffs = ", ".join(f"{h['software_s'] - h['person_s']:+.0f} s" for h in s.held_out)
        agrees = ", ".join(f"{100 * h['agree']:.0f}%" for h in s.held_out)
        text += (f" Each mouse with the threshold chosen on the others only: agreement {agrees}; time {still} "
                 f"against yours {diffs}. That is how it should do on mice nobody scored.")
    else:
        text += (" With one mouse the threshold is chosen and checked on the same mouse, which flatters it: "
                 "score a second mouse to see how it does on a mouse it was not chosen on.")
    return text
