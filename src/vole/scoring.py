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

from vole.agreement import NONE, cohen_kappa, event_agreement, time_confusion
from vole.arena import Arena
from vole.measures import AssayResult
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
def zone_group_layer(result: AssayResult, arena: Arena, name: str = "zones", individual: str = "") -> IntervalLayer:
    """Where the software says the animal was, as a behaviour layer labelled by zone group
    (``open``, ``closed``, ``centre``; a zone in no group keeps its own name). Neighbouring
    visits to zones of one group are joined."""
    group_of = {z: g for g, members in arena.groups.items() for z in members}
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
        text += (f" {names.get(lab, lab).capitalize()}: you {v['manual_s']:.1f} s, software "
                 f"{v['automatic_s']:.1f} s; entries {v['manual_events']} and {v['automatic_events']}.")
    return text
