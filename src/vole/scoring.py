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


SCHEMES = {"plus_maze": plus_maze_scheme, "y_maze": y_maze_scheme, "open_field": open_field_scheme,
           "zero_maze": zero_maze_scheme, "light_dark": light_dark_scheme, "water_maze": water_maze_scheme}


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
    scoring opens with is not an onset: the animal was put there, it did not go there."""
    out = []
    for i, (a, lab) in enumerate(zip(layer.start_s, layer.label, strict=True)):
        if lab == label and i > 0 and t0 <= a < t1:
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
