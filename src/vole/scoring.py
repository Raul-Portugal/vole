"""Scoring behaviour by hand with keys, and comparing a hand scoring with the automatic one.

A hand scoring is a behaviour layer (:class:`vole.tracks.IntervalLayer`), the same structure
that automatic detectors write, so one comparison works for both.

Two ways of scoring, chosen by the scheme:

* **states** (``exclusive=True``): the animal is always in exactly one of the states, and a key
  press says "from now on it is in this one". This is how a plus maze is scored by hand: open
  arm, closed arm, centre.
* **behaviours** (``exclusive=False``): each key marks one behaviour that is either happening or
  not; a press starts it and a release (or a second press) stops it.

Times are video times in seconds, from the frame timestamps, whatever speed the video was
played at.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from vole.agreement import (
    NONE,
    cohen_kappa,
    compare_totals,
    edit_distance,
    event_agreement,
    time_confusion,
)
from vole.arena import Arena
from vole.measures import AssayResult
from vole.measures.engine import count_alternations, sequence_text
from vole.tracks import IntervalLayer


@dataclass(frozen=True)
class Behaviour:
    key: str  # one keyboard key, upper case, e.g. "O"
    label: str  # the label written into the layer, e.g. "open"
    words: str = ""  # what the user sees, e.g. "In an open arm"


@dataclass(frozen=True)
class ScoringScheme:
    name: str
    behaviours: tuple[Behaviour, ...]
    exclusive: bool = True

    def label_for_key(self, key: str) -> str | None:
        for b in self.behaviours:
            if b.key.upper() == key.upper():
                return b.label
        return None

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "exclusive": self.exclusive,
                "behaviours": [{"key": b.key, "label": b.label, "words": b.words} for b in self.behaviours]}


def plus_maze_scheme() -> ScoringScheme:
    """Where the animal is in a plus maze. The labels match the zone groups of the arena."""
    return ScoringScheme("Elevated plus maze: where the animal is", (
        Behaviour("O", "open", "In an open arm"),
        Behaviour("C", "closed", "In a closed arm"),
        Behaviour("X", "centre", "In the centre square"),
    ), exclusive=True)


def y_maze_scheme() -> ScoringScheme:
    """Where the animal is in a Y-maze. The labels are the zone names of the arena. Pressing X
    when the animal is in the middle is what makes leaving an arm and going back into it count
    as a new entry; a person who only presses the arm keys scores no same-arm returns."""
    return ScoringScheme("Y-maze: where the animal is", (
        Behaviour("A", "arm_a", "In arm A"),
        Behaviour("B", "arm_b", "In arm B"),
        Behaviour("C", "arm_c", "In arm C"),
        Behaviour("X", "centre", "In the middle, between the arms"),
    ), exclusive=True)


def open_field_scheme() -> ScoringScheme:
    """Where the animal is in an open field. The labels match the zone groups of the arena."""
    return ScoringScheme("Open field: where the animal is", (
        Behaviour("C", "centre", "In the centre"),
        Behaviour("W", "wall", "Near the walls (outside the centre)"),
    ), exclusive=True)


def zero_maze_scheme() -> ScoringScheme:
    """Where the animal is in an elevated zero maze (no centre)."""
    return ScoringScheme("Elevated zero maze: where the animal is", (
        Behaviour("O", "open", "In an open quarter"),
        Behaviour("C", "closed", "In a closed quarter"),
    ), exclusive=True)


def light_dark_scheme() -> ScoringScheme:
    """Where the animal is in a light/dark box. Press D when it goes through the door into the
    dark, even if it can no longer be seen there."""
    return ScoringScheme("Light/dark box: where the animal is", (
        Behaviour("L", "light", "In the light compartment"),
        Behaviour("D", "dark", "In the dark compartment"),
    ), exclusive=True)


def water_maze_scheme() -> ScoringScheme:
    """Which quadrant of a water maze the animal is in."""
    return ScoringScheme("Water maze: which quadrant", (
        Behaviour("T", "target", "In the target quadrant (where the platform is)"),
        Behaviour("A", "adjacent", "In a quadrant beside the target"),
        Behaviour("O", "opposite", "In the quadrant opposite the target"),
    ), exclusive=True)


def barnes_scheme() -> ScoringScheme:
    """Which quadrant of a Barnes maze the animal is in (the target quadrant holds the escape hole)."""
    return ScoringScheme("Barnes maze: which quadrant", (
        Behaviour("T", "target", "In the target quadrant (where the escape hole is)"),
        Behaviour("A", "adjacent", "In a quadrant beside the target"),
        Behaviour("O", "opposite", "In the quadrant opposite the target"),
    ), exclusive=True)


def t_maze_scheme() -> ScoringScheme:
    """Where the animal is in a T-maze (left and right are the animal's, coming up the start arm)."""
    return ScoringScheme("T-maze: where the animal is", (
        Behaviour("L", "left", "In the left goal arm"),
        Behaviour("R", "right", "In the right goal arm"),
        Behaviour("S", "start", "In the start arm"),
        Behaviour("C", "centre", "At the junction"),
    ), exclusive=True)


def place_preference_scheme() -> ScoringScheme:
    """Which compartment of a place-preference box the animal is in (left and right as seen in
    the picture). A box of two compartments has no centre: C is then never pressed."""
    return ScoringScheme("Place preference: which compartment", (
        Behaviour("L", "left", "In the left compartment"),
        Behaviour("C", "centre", "In the centre"),
        Behaviour("R", "right", "In the right compartment"),
    ), exclusive=True)


SCHEMES = {"plus_maze": plus_maze_scheme, "y_maze": y_maze_scheme, "open_field": open_field_scheme,
           "zero_maze": zero_maze_scheme, "light_dark": light_dark_scheme, "water_maze": water_maze_scheme,
           "place_preference": place_preference_scheme, "barnes_maze": barnes_scheme,
           "t_maze": t_maze_scheme}


ZONE_KEYS = "1234567890ABCDEFGHIJKLMNOPQRSTUVWXY"  # a built test's zones, in the order they were named


def zone_scheme(name: str, zones: list[str]) -> ScoringScheme:
    """Keys for scoring by hand where the animal is in a test built in the builder: one per zone,
    in the order named (1, 2, 3 ...), the rest of the floor last."""
    if len(zones) > len(ZONE_KEYS):
        raise ValueError(f"at most {len(ZONE_KEYS)} zones can be scored by hand")
    return ScoringScheme(f"{name}: where the animal is", tuple(
        Behaviour(k, z, "Elsewhere on the floor" if z == "elsewhere" else f"In {z.replace('_', ' ')}")
        for k, z in zip(ZONE_KEYS, zones, strict=False)), exclusive=True)


IMMOBILE, MOBILE = "immobile", "mobile"  # the labels of a hand scoring of immobility, whatever the test calls them


def immobility_scheme(still: str = "immobile", test: str = "Tail suspension") -> ScoringScheme:
    """Keys for scoring by hand whether one animal is still or moving (tail suspension, forced swim,
    freezing). ``still`` is what the test calls the still state ("immobile", "floating",
    "freezing"); its first letter is its key, M is moving. The labels are always ``immobile`` and
    ``mobile``, so the comparison with the software is the same for every test."""
    key = still[:1].upper() or "I"
    if key == "M":
        key = "I"
    return ScoringScheme(f"{test}: still or moving", (
        Behaviour(key, IMMOBILE, still[:1].upper() + still[1:]),
        Behaviour("M", MOBILE, "Moving"),
    ), exclusive=True)


def immobility_layer(time_s: np.ndarray, known: np.ndarray, immobile: np.ndarray,
                     window_s: tuple[float, float], name: str = "immobility", individual: str = "") -> IntervalLayer:
    """The software's still / moving on every frame, as a behaviour layer over the window: a frame
    lasts from its timestamp to the next one's; frames where the animal was not found have no
    label (they count as unscored in a comparison)."""
    t = np.asarray(time_s, float)
    if len(t) == 0:
        return IntervalLayer(name=name, source="auto:immobility", start_s=np.zeros(0), stop_s=np.zeros(0),
                             label=[], individual=[])
    step = float(np.median(np.diff(t))) if len(t) > 1 else 0.0
    stop = np.concatenate([t[1:], [t[-1] + step]])
    t0, t1 = float(window_s[0]), float(window_s[1])
    lab = np.where(np.asarray(immobile, bool), IMMOBILE, MOBILE).astype(object)
    lab[~np.asarray(known, bool)] = None
    starts: list[float] = []
    stops: list[float] = []
    labels: list[str] = []
    for i in np.flatnonzero((stop > t0) & (t < t1)):
        if lab[i] is None:
            continue
        a, b = max(float(t[i]), t0), min(float(stop[i]), t1)
        if labels and labels[-1] == lab[i] and abs(stops[-1] - a) < 1e-9:
            stops[-1] = b
        elif b > a:
            starts.append(a)
            stops.append(b)
            labels.append(str(lab[i]))
    return IntervalLayer(name=name, source="auto:immobility", start_s=np.array(starts, float),
                         stop_s=np.array(stops, float), label=labels, individual=[individual] * len(labels))


def scheme_for(arena_kind: str) -> ScoringScheme:
    """The scheme for scoring by hand where the animal is, for an arena made from a template."""
    return SCHEMES.get(arena_kind, plus_maze_scheme)()


@dataclass
class ManualScore:
    """Key presses collected while a video plays, turned into a behaviour layer on request."""

    scheme: ScoringScheme
    scorer: str = ""
    events: list[tuple[float, str, bool]] = field(default_factory=list)  # (time, label, on)

    def press(self, label: str, t: float) -> None:
        """A key went down at video time ``t``. With states: the animal is in ``label`` from now
        on. With behaviours: ``label`` starts (or, if it is already on, stops)."""
        self._check(label)
        if self.scheme.exclusive:
            self.events.append((float(t), label, True))
        else:
            self.events.append((float(t), label, not self.is_on(label)))

    def release(self, label: str, t: float) -> None:
        """A key came up. Only meaningful for behaviours scored by holding the key."""
        self._check(label)
        if not self.scheme.exclusive and self.is_on(label):
            self.events.append((float(t), label, False))

    def is_on(self, label: str) -> bool:
        for _, lab, on in reversed(self.events):
            if self.scheme.exclusive:
                return lab == label
            if lab == label:
                return on
        return False

    def current(self) -> str | None:
        """With states: the state the animal is in after the latest press."""
        return self.events[-1][1] if self.scheme.exclusive and self.events else None

    def undo(self) -> None:
        if self.events:
            self.events.pop()

    def truncate(self, t: float) -> None:
        """Forget everything scored at or after video time ``t`` (the user went back to redo it)."""
        self.events = [e for e in self.events if e[0] < t]

    def _check(self, label: str) -> None:
        if label not in {b.label for b in self.scheme.behaviours}:
            raise ValueError(f"{label!r} is not part of this scoring scheme")

    def to_layer(self, end_s: float, name: str = "manual", individual: str = "") -> IntervalLayer:
        """The scoring as intervals. Anything still on at ``end_s`` ends there."""
        events = sorted(self.events, key=lambda e: e[0])
        starts: list[float] = []
        stops: list[float] = []
        labels: list[str] = []
        if self.scheme.exclusive:
            for i, (t, lab, _) in enumerate(events):
                if t >= end_s:
                    break
                nxt = events[i + 1][0] if i + 1 < len(events) else end_s
                nxt = min(nxt, end_s)
                if labels and labels[-1] == lab and stops[-1] == t:
                    stops[-1] = nxt  # the same key twice in a row: one visit, not two
                elif nxt > t:
                    starts.append(t)
                    stops.append(nxt)
                    labels.append(lab)
        else:
            open_at: dict[str, float] = {}
            for t, lab, on in events:
                if on and lab not in open_at:
                    open_at[lab] = t
                elif not on and lab in open_at:
                    a = open_at.pop(lab)
                    if min(t, end_s) > a:
                        starts.append(a)
                        stops.append(min(t, end_s))
                        labels.append(lab)
            for lab, a in open_at.items():
                if end_s > a:
                    starts.append(a)
                    stops.append(end_s)
                    labels.append(lab)
            order = np.argsort(starts, kind="stable")
            starts = [starts[i] for i in order]
            stops = [stops[i] for i in order]
            labels = [labels[i] for i in order]
        return IntervalLayer(name=name, source=f"manual:{self.scorer}", start_s=np.array(starts, float),
                             stop_s=np.array(stops, float), label=labels, individual=[individual] * len(labels))


# ---------------------------------------------------------------------------- automatic layer
def zone_group_layer(result: AssayResult, arena: Arena, name: str = "zones", individual: str = "",
                     by_zone: bool | None = None) -> IntervalLayer:
    """Where the software says the animal was, as a behaviour layer labelled by zone group
    (``open``, ``closed``, ``centre``; a zone in no group keeps its own name). Neighbouring
    visits to zones of one group are joined. With ``by_zone`` the labels are the zone names
    themselves; by default that is done for a Y-maze, whose arms are told apart, and not for a
    plus maze, whose two open arms count as one place."""
    if by_zone is None:
        by_zone = arena.kind == "y_maze"
    group_of = {} if by_zone else {z: g for g, members in arena.groups.items() for z in members}
    starts: list[float] = []
    stops: list[float] = []
    labels: list[str] = []
    for v in result.occupancy.visits:
        lab = group_of.get(v.zone, v.zone)
        if labels and labels[-1] == lab and abs(stops[-1] - v.start_s) < 1e-9:
            stops[-1] = v.stop_s
        else:
            starts.append(v.start_s)
            stops.append(v.stop_s)
            labels.append(lab)
    return IntervalLayer(name=name, source="auto:zones", start_s=np.array(starts, float),
                         stop_s=np.array(stops, float), label=labels, individual=[individual] * len(labels))


# ---------------------------------------------------------------------------- comparison
def layer_seconds(layer: IntervalLayer, t0: float, t1: float) -> dict[str, float]:
    """Seconds of each label between ``t0`` and ``t1``."""
    out: dict[str, float] = {}
    for a, b, lab in zip(layer.start_s, layer.stop_s, layer.label, strict=True):
        out[lab] = out.get(lab, 0.0) + max(0.0, min(b, t1) - max(a, t0))
    return out


def layer_onsets(layer: IntervalLayer, label: str, t0: float, t1: float) -> list[float]:
    """Moments in the window at which ``label`` began after something else. The interval the
    scoring opens with is not an onset: the animal was put there, it did not go there. The same
    label again after a gap (the animal lost from view for a while, or not scored) is not one
    either: that is how the exported entries are counted."""
    out = []
    for i, (a, lab) in enumerate(zip(layer.start_s, layer.label, strict=True)):
        if lab == label and i > 0 and layer.label[i - 1] != lab and t0 <= a < t1:
            out.append(float(a))
    return out


def compare_layers(manual: IntervalLayer, automatic: IntervalLayer, t0: float, t1: float,
                   tolerance_s: float = 1.0) -> dict[str, Any]:
    """A hand scoring against an automatic one over the same window.

    Per label: seconds by each, the difference (automatic minus manual), the number of times the
    label began by each, and how many of those beginnings match within ``tolerance_s``. Overall:
    the share of time on which the two agree and Cohen's kappa, both weighted by time.
    """
    names, table = time_confusion(manual, automatic, t0, t1)
    total = float(table.sum())
    man_s, auto_s = layer_seconds(manual, t0, t1), layer_seconds(automatic, t0, t1)
    per_label: dict[str, Any] = {}
    for lab in [n for n in names if n != NONE]:
        events = event_agreement(layer_onsets(manual, lab, t0, t1), layer_onsets(automatic, lab, t0, t1),
                                 tolerance_s)
        i = names.index(lab)
        both = float(table[i, i])
        either = float(table[i, :].sum() + table[:, i].sum() - both)
        per_label[lab] = {
            "manual_s": man_s.get(lab, 0.0), "automatic_s": auto_s.get(lab, 0.0),
            "difference_s": auto_s.get(lab, 0.0) - man_s.get(lab, 0.0),
            "overlap_share": both / either if either > 0 else math.nan,
            "manual_events": int(events["n_reference"]), "automatic_events": int(events["n_detected"]),
            "matched_events": int(events["n_matched"]),
            "recall": events["recall"], "precision": events["precision"],
        }
    return {
        "window_s": [float(t0), float(t1)], "tolerance_s": float(tolerance_s),
        "labels": per_label,
        "agreement_share": float(np.trace(table) / total) if total > 0 else math.nan,
        "kappa": cohen_kappa(table),
        "unscored_manual_s": float(table[names.index(NONE), :].sum()),
        "unscored_automatic_s": float(table[:, names.index(NONE)].sum()),
    }


def layer_sequence(layer: IntervalLayer, labels: list[str], t0: float, t1: float) -> list[str]:
    """The order in which the given labels began between ``t0`` and ``t1``, by the rule the
    measures use for arm entries: what the scoring opens with is where the animal was put, not
    an entry; a label that follows a different one is an entry; the same label again after an
    unscored gap is not."""
    order = np.argsort(layer.start_s, kind="stable")
    out: list[str] = []
    previous: str | None = None
    for i in order:
        a, b, lab = float(layer.start_s[i]), float(layer.stop_s[i]), layer.label[i]
        if b <= t0:
            previous = lab
            continue
        if a >= t1:
            break
        if previous is not None and lab != previous and lab in labels and a > t0:
            out.append(lab)
        previous = lab
    return out


def compare_sequences(manual: IntervalLayer, automatic: IntervalLayer, labels: list[str], t0: float,
                      t1: float) -> dict[str, Any]:
    """The order of arm entries scored by hand against the software's, over the same window:
    both orders, how many entries would have to be added, dropped or changed to make them equal,
    and the alternation percentage each gives (alternations / (entries - (arms - 1)))."""
    out: dict[str, Any] = {"window_s": [float(t0), float(t1)]}
    seqs = []
    k = len(labels)
    for key, layer in (("manual", manual), ("automatic", automatic)):
        seq = layer_sequence(layer, labels, t0, t1)
        seqs.append(seq)
        possible = len(seq) - (k - 1)
        out[key] = sequence_text(seq)
        out[f"{key}_entries"] = len(seq)
        out[f"{key}_alternation_pct"] = (100.0 * count_alternations(seq, k) / possible if possible > 0
                                         else math.nan)
    out["differences"] = edit_distance(*seqs)
    return out


def sequence_words(comparison: dict[str, Any]) -> str:
    """:func:`compare_sequences` in plain sentences."""
    def pct(v: float) -> str:
        return "not defined (fewer than three entries)" if math.isnan(v) else f"{v:.1f}%"

    m, a, d = comparison["manual"], comparison["automatic"], int(comparison["differences"])
    if d == 0:
        text = f"You and the software found the same order of arm entries: {m or 'none'}."
    else:
        text = (f"Order of arm entries: you {m or 'none'}; software {a or 'none'}. "
                f"{d} entr{'y' if d == 1 else 'ies'} would have to be added, dropped or changed to make "
                "them the same.")
    return (text + f" Alternation: you {pct(comparison['manual_alternation_pct'])}, software "
            f"{pct(comparison['automatic_alternation_pct'])}.")


MIN_VIDEOS_FOR_AGREEMENT = 3  # fewer than this and a correlation across videos means nothing


def agreement_across(comparisons: list[dict[str, Any]]) -> dict[str, Any]:
    """Several videos scored by hand, each already compared with the software
    (:func:`compare_layers`): per label, the per-video seconds and entries by hand against the
    software's, as Pearson r, intraclass correlation (absolute agreement and consistency) and
    Bland-Altman bias and limits. Differences are software minus hand. A label one video's
    comparison does not mention counts as zero seconds and zero entries there by both."""
    labels: list[str] = []
    for c in comparisons:
        labels.extend(lab for lab in c["labels"] if lab not in labels)
    out: dict[str, Any] = {"n_videos": len(comparisons), "labels": {}}
    for lab in labels:
        rows = [c["labels"].get(lab, {}) for c in comparisons]
        man_s = [float(r.get("manual_s", 0.0)) for r in rows]
        auto_s = [float(r.get("automatic_s", 0.0)) for r in rows]
        man_n = [float(r.get("manual_events", 0)) for r in rows]
        auto_n = [float(r.get("automatic_events", 0)) for r in rows]
        out["labels"][lab] = {
            "seconds": {**compare_totals(auto_s, man_s), "manual": man_s, "automatic": auto_s},
            "entries": {**compare_totals(auto_n, man_n), "manual": man_n, "automatic": auto_n},
        }
    return out


def agreement_across_words(agreement: dict[str, Any], names: dict[str, str] | None = None) -> str:
    """:func:`agreement_across` in plain sentences."""
    names = names or {}
    n = int(agreement["n_videos"])
    if n < MIN_VIDEOS_FOR_AGREEMENT:
        return (f"{n} video{'s' if n != 1 else ''} scored by hand. Agreement across videos "
                f"(intraclass correlation, Bland-Altman limits) needs at least {MIN_VIDEOS_FOR_AGREEMENT}.")
    text = f"Across the {n} videos scored by hand (differences are software minus hand):"
    for lab, v in agreement["labels"].items():
        s, e = v["seconds"], v["entries"]
        text += f" {_first_upper(names.get(lab, lab))}, time: "
        text += (f"intraclass correlation {s['icc_a1']:.2f}" if not math.isnan(s["icc_a1"])
                 else "intraclass correlation not defined (the values do not vary)")
        text += (f", mean difference {s['bias']:+.1f} s, 95% limits of agreement {s['lower']:+.1f} to "
                 f"{s['upper']:+.1f} s; entries: mean difference {e['bias']:+.1f}, limits {e['lower']:+.1f} "
                 f"to {e['upper']:+.1f}.")
    if n < 10:
        text += f" With only {n} videos these figures are rough."
    return text


def comparison_words(comparison: dict[str, Any], names: dict[str, str] | None = None) -> str:
    """A hand scoring against the software's, in plain sentences. ``names`` maps a label to the
    words to show for it (e.g. ``"open"`` to ``"open arms"``)."""
    names = names or {}
    t0, t1 = comparison["window_s"]
    share, kappa = comparison["agreement_share"], comparison["kappa"]
    if math.isnan(share):
        return "Nothing was scored by hand in the analysis window."
    text = (f"Over the {t1 - t0:.0f} s you scored, you and the software agreed on where the animal was "
            f"{100 * share:.1f}% of the time")
    text += f" (Cohen's kappa {kappa:.2f})." if not math.isnan(kappa) else "."
    for lab, v in comparison["labels"].items():
        text += (f" {_first_upper(names.get(lab, lab))}: you {v['manual_s']:.1f} s, software "
                 f"{v['automatic_s']:.1f} s; entries {v['manual_events']} and {v['automatic_events']}.")
    return text


def _first_upper(text: str) -> str:
    """The text with its first letter in upper case and the rest untouched ("arm B" stays so)."""
    return text[:1].upper() + text[1:]


# ---------------------------------------------------------------------------- the whole video, frame by frame
def scored_stretch(layer: IntervalLayer, window_s: tuple[float, float]) -> tuple[float, float] | None:
    """The part of the analysis window a hand scoring covers (None if it covers none of it). The
    comparison with the software is made over exactly this stretch."""
    t0, t1 = float(window_s[0]), float(window_s[1])
    if len(layer.start_s):
        t0 = max(t0, float(np.min(layer.start_s)))
        t1 = min(t1, float(np.max(layer.stop_s)))
    return (t0, t1) if t1 > t0 else None


def labels_at(layer: IntervalLayer, times: np.ndarray) -> np.ndarray:
    """The layer's label at each of ``times`` (an object array; None where no interval covers the
    time). An interval covers its start and not its stop; a later interval wins where two overlap."""
    times = np.asarray(times, float)
    out = np.full(len(times), None, dtype=object)
    for a, b, lab in zip(layer.start_s, layer.stop_s, layer.label, strict=True):
        i0, i1 = np.searchsorted(times, [a, b], side="left")
        out[i0:i1] = lab
    return out


@dataclass
class ZoneTimeline:
    """Where the animal was on every frame of the video, by the software's zone rule and, if the
    video was scored by hand, by the person; and where the two differ.

    ``software`` and ``hand`` hold the same labels the comparison uses (zone groups such as
    ``open``, or the arms of a Y-maze), None where there is none (before the first visit, outside
    the scored stretch)."""

    frame: np.ndarray  # video frame of each row (the tracks' rows)
    time_s: np.ndarray
    software: np.ndarray  # object: label or None
    found: np.ndarray  # bool: the animal has a position on this frame (tracked, corrected or filled in)
    window_s: tuple[float, float]
    hand: np.ndarray | None = None
    scored_s: tuple[float, float] | None = None  # the stretch the hand scoring covers, within the window

    def differs(self) -> np.ndarray:
        """Frames inside the scored stretch on which the hand scoring and the software disagree."""
        if self.hand is None or self.scored_s is None:
            return np.zeros(len(self.time_s), bool)
        inside = (self.time_s >= self.scored_s[0]) & (self.time_s < self.scored_s[1])
        return inside & (self.software != self.hand)

    def spans(self, mask: np.ndarray) -> list[tuple[int, int]]:
        """Runs of True in ``mask`` as (first row, last row)."""
        m = np.asarray(mask, bool)
        if not m.any():
            return []
        edges = np.diff(np.concatenate([[0], m.astype(np.int8), [0]]))
        return list(zip(np.flatnonzero(edges == 1).tolist(), (np.flatnonzero(edges == -1) - 1).tolist(),
                        strict=True))

    def _stop_of(self, last: int) -> float:
        if last + 1 < len(self.time_s):
            return float(self.time_s[last + 1])
        step = float(np.median(np.diff(self.time_s))) if len(self.time_s) > 1 else 0.0
        return float(self.time_s[last]) + step

    def differences(self, min_s: float = 0.0) -> list[dict[str, Any]]:
        """Each stretch where the two disagree and that lasts at least ``min_s``: its start and stop
        (video time), its first video frame, and what each said (the most common label in it)."""
        out = []
        for a, b in self.spans(self.differs()):
            t0, t1 = float(self.time_s[a]), self._stop_of(b)
            if t1 - t0 < min_s:
                continue
            out.append({"start_s": t0, "stop_s": t1, "frame": int(self.frame[a]),
                        "software": _most_common(self.software[a:b + 1]),
                        "hand": _most_common(self.hand[a:b + 1])})  # type: ignore[index]
        return out

    def row_at(self, frame: int) -> int | None:
        """The row of a video frame, or None if the tracks have no row for it."""
        row = int(np.searchsorted(self.frame, frame))
        return row if row < len(self.frame) and self.frame[row] == frame else None


def _most_common(labels: np.ndarray) -> str | None:
    values, counts = np.unique(np.array([str(x) for x in labels]), return_counts=True)
    best = str(values[int(np.argmax(counts))])
    return None if best == "None" else best


def zone_timeline(result: AssayResult, arena: Arena, tracks, manual: IntervalLayer | None = None,  # noqa: ANN001
                  individual: int = 0) -> ZoneTimeline:
    """The software's zones (by the assay's zone rule, as :func:`zone_group_layer` labels them) and
    the hand scoring sampled on every frame of ``tracks`` (the tracks the result was measured on)."""
    times = np.asarray(tracks.time_s, float)
    software = labels_at(zone_group_layer(result, arena), times)
    found = np.asarray(tracks.found(individual), bool)
    window = (float(result.window_s[0]), float(result.window_s[1]))
    hand = scored = None
    if manual is not None:
        scored = scored_stretch(manual, window)
        hand = labels_at(manual, times)
    return ZoneTimeline(frame=np.asarray(tracks.frame), time_s=times, software=software, found=found,
                        window_s=window, hand=hand, scored_s=scored)


def immobility_timeline(time_s: np.ndarray, frame: np.ndarray, known: np.ndarray, immobile: np.ndarray,
                        window_s: tuple[float, float], manual: IntervalLayer | None = None) -> ZoneTimeline:
    """Still or moving on every frame by the software and, if scored by hand, by the person (labels
    ``immobile`` / ``mobile``; None where the animal was not found or outside the window), in the
    same form as the zone timeline, so the same strips and "next difference" serve both."""
    times = np.asarray(time_s, float)
    window = (float(window_s[0]), float(window_s[1]))
    software = labels_at(immobility_layer(times, known, immobile, window), times)
    hand = scored = None
    if manual is not None:
        scored = scored_stretch(manual, window)
        hand = labels_at(manual, times)
    return ZoneTimeline(frame=np.asarray(frame), time_s=times, software=software, found=np.asarray(known, bool),
                        window_s=window, hand=hand, scored_s=scored)


def hand_measures(manual: IntervalLayer, automatic: IntervalLayer, labels: list[str],
                  window_s: tuple[float, float]) -> list[dict[str, Any]]:
    """The measures a hand scoring gives, per label, over the stretch it covers, beside the
    software's over the same stretch: seconds, share of the stretch, entries (a label that follows
    another; where the scoring opens is not an entry) and seconds from the stretch's start to the
    first moment there (0 if it opens there; empty if never)."""
    stretch = scored_stretch(manual, window_s)
    if stretch is None:
        return []
    t0, t1 = stretch
    rows = []
    for lab in labels:
        row: dict[str, Any] = {"zone": lab, "scored_from_s": t0, "scored_to_s": t1}
        for who, layer in (("hand", manual), ("software", automatic)):
            secs = layer_seconds(layer, t0, t1).get(lab, 0.0)
            first = [max(float(a), t0) - t0 for a, b, x in zip(layer.start_s, layer.stop_s, layer.label, strict=True)
                     if x == lab and b > t0 and a < t1]
            row[f"{who}_s"] = secs
            row[f"{who}_share_pct"] = 100.0 * secs / (t1 - t0)
            row[f"{who}_entries"] = len(layer_onsets(layer, lab, t0, t1))
            row[f"{who}_first_s"] = min(first) if first else math.nan
        rows.append(row)
    return rows


NOT_EXPLORING = "not_exploring"
# what is explored in each test, as (zone or role, key, words); NOSE_ONLY tests ignore the head's direction
EXPLORED = {
    "object_box": (("object_1", "1", "Exploring object 1"), ("object_2", "2", "Exploring object 2")),
    "three_chamber": (("cup_left", "L", "Sniffing the left cup"), ("cup_right", "R", "Sniffing the right cup")),
    "hole_board": (("all_holes", "H", "Nose in a hole (head dip)"),),
}
NOSE_ONLY_KINDS = ("three_chamber", "hole_board")


def exploration_scheme(arena_kind: str) -> ScoringScheme:
    """Keys for scoring exploration by hand (hold a key while the animal explores; X while it does not)."""
    if arena_kind not in EXPLORED:
        raise ValueError(f"exploration is not scored by hand in a {arena_kind} test")
    return ScoringScheme("What the nose is exploring", tuple(
        Behaviour(k, lab, w) for lab, k, w in EXPLORED[arena_kind]) + (
        Behaviour("X", NOT_EXPLORING, "Not exploring"),), exclusive=True)


def exploration_layer(time_s: np.ndarray, known: np.ndarray, flags: dict[str, np.ndarray],
                      window_s: tuple[float, float], name: str = "exploration") -> IntervalLayer:
    """The software's exploration on every frame as a behaviour layer over the window: the label of the
    object explored (the first in ``flags`` if two at once), ``not_exploring`` otherwise, and no label
    where the nose is not known (unscored in a comparison)."""
    t = np.asarray(time_s, float)
    lab = np.full(len(t), NOT_EXPLORING, dtype=object)
    for label in reversed(list(flags)):
        lab[np.asarray(flags[label], bool)] = label
    lab[~np.asarray(known, bool)] = None
    if len(t) == 0:
        return IntervalLayer(name=name, source="auto:exploration", start_s=np.zeros(0), stop_s=np.zeros(0),
                             label=[], individual=[])
    step = float(np.median(np.diff(t))) if len(t) > 1 else 0.0
    stop = np.concatenate([t[1:], [t[-1] + step]])
    t0, t1 = float(window_s[0]), float(window_s[1])
    starts: list[float] = []
    stops: list[float] = []
    labels: list[str] = []
    for i in np.flatnonzero((stop > t0) & (t < t1)):
        if lab[i] is None:
            continue
        a, b = max(float(t[i]), t0), min(float(stop[i]), t1)
        if labels and labels[-1] == lab[i] and abs(stops[-1] - a) < 1e-9:
            stops[-1] = b
        elif b > a:
            starts.append(a)
            stops.append(b)
            labels.append(str(lab[i]))
    return IntervalLayer(name=name, source="auto:exploration", start_s=np.array(starts, float),
                         stop_s=np.array(stops, float), label=labels, individual=[""] * len(labels))


def software_exploration(tracks, arena: Arena, rule, window_s: tuple[float, float]) -> IntervalLayer:  # noqa: ANN001
    """The exploration layer of a test from its tracks and arena, by the test's own rule
    (``AssayDefinition.exploration_rule``)."""
    from vole.measures.exploration import exploring

    kind = arena.kind
    if kind not in EXPLORED:
        raise ValueError(f"exploration is not scored in a {kind} test")
    flags: dict[str, np.ndarray] = {}
    known = np.isfinite(tracks.point("nose")[:, 0]) if tracks.has_keypoint("nose") else np.zeros(tracks.n_frames, bool)
    for label, _k, _w in EXPLORED[kind]:
        names = arena.roles.get(label, [label])
        f = np.zeros(tracks.n_frames, bool)
        for n in names:
            layer = arena.layer_of(n)
            poly = arena.layers[layer][n] if layer is not None else arena.zones[n]
            f |= exploring(tracks, poly, arena.px_per_cm, rule, nose_only=kind in NOSE_ONLY_KINDS).frames
        flags[label] = f
    return exploration_layer(tracks.time_s, known, flags, window_s)
