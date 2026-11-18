"""Building a test without code: zones the user names and draws, measures picked from a list, and
formulas over them. The result is an ``AssayDefinition`` like every built-in test, saved as a file
that can be shared between labs and opened again.

A built test uses the arena kind ``custom``: its zones are polygons drawn on a frame of the video
(``vole.arena.Arena`` with ``kind="custom"``), named by the user. The measures refer to those names.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .definitions import _DISTANCE_DEF, _SPEED_DEF, _UNKNOWN_DEF
from .engine import CAPPED, AssayDefinition, MeasureSpec, evaluate_formula
from .kinematics import MotionRule
from .zones import ZoneRule

ASSAY_FILE_FORMAT = "vole-assay"
ASSAY_FILE_VERSION = 1
CUSTOM_PREFIX = "custom:"
MAX_ZONES = 20
RESERVED_IDS = ("unknown_time", "window_duration")  # names Vole uses itself
# the rest of the floor: drawn as the outline of the whole apparatus on the Arena step, and the zone
# the animal is in when it is in none of the user's zones (``Arena.background``)
FLOOR_ZONE = "elsewhere"


@dataclass(frozen=True)
class Choice:
    """One kind of measure the builder offers."""

    kind: str  # the engine's kind, or "time_pct" (time in zones as % of the window, a formula)
    words: str  # what the user sees in the list
    unit: str
    zones: str  # "none", "one or more" (counted together) or "two or more" (an order of entries)


CHOICES: dict[str, Choice] = {c.kind: c for c in (
    Choice("time_in", "Time in zones", "s", "one or more"),
    Choice("time_pct", "Time in zones, % of the test", "%", "one or more"),
    Choice("entries", "Entries into zones", "count", "one or more"),
    Choice("latency", "Latency to the first entry", "s", "one or more"),
    Choice("distance", "Distance travelled in zones", "cm", "one or more"),
    Choice("speed", "Mean speed in zones", "cm/s", "one or more"),
    Choice("mean_distance", "Mean distance to the middle of a zone", "cm", "one or more"),
    Choice("path_to_entry", "Path length to the first entry", "cm", "one or more"),
    Choice("sequence", "Order of entries", "", "two or more"),
    Choice("sequence_length", "Number of entries among zones", "count", "two or more"),
    Choice("alternation_pct", "Alternation (each zone once in a row)", "%", "two or more"),
    Choice("distance_total", "Distance travelled (whole test)", "cm", "none"),
    Choice("speed_total", "Mean speed (whole test)", "cm/s", "none"),
)}


class BuilderError(ValueError):
    """A built test that cannot be used, with words for the user."""


def slug(text: str) -> str:
    """A measure or test id from words: lower case, letters, digits and underscores."""
    s = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    if not s:
        raise BuilderError("A name needs at least one letter or digit.")
    return s if not s[0].isdigit() else f"z_{s}"


def zone_list(zones: tuple[str, ...]) -> str:
    """'open', 'open and closed', 'a, b and c'."""
    z = list(zones)
    return z[0] if len(z) == 1 else ", ".join(z[:-1]) + " and " + z[-1]


def make_measure(kind: str, zones: tuple[str, ...] = (), label: str = "", measure_id: str = "",
                 capped: bool = False) -> MeasureSpec:
    """A measure from the builder's list, with its plain-language definition written for it.
    ``time_pct`` gives a formula over a hidden time measure: use :func:`expand` on the list."""
    if kind not in CHOICES and kind != "formula":
        raise BuilderError(f"Unknown kind of measure: {kind!r}.")
    choice = CHOICES.get(kind)
    zones = tuple(zones)
    if choice is not None:
        if choice.zones == "none" and zones:
            raise BuilderError(f"'{choice.words}' is about the whole test; it takes no zones.")
        if choice.zones == "one or more" and not zones:
            raise BuilderError(f"'{choice.words}' needs at least one zone.")
        if choice.zones == "two or more" and len(zones) < 2:
            raise BuilderError(f"'{choice.words}' needs at least two zones.")
        if len(set(zones)) != len(zones):
            raise BuilderError("A zone is named twice in one measure.")
    where = zone_list(zones) if zones else ""
    label = label.strip() or (f"{choice.words}: {where}" if where else choice.words)
    mid = measure_id or slug(label)
    together = " (together)" if len(zones) > 1 else ""
    if kind == "time_in":
        return MeasureSpec(mid, label, "time_in", "s", f"Seconds in {where}{together} during the window.", zones)
    if kind == "time_pct":
        return MeasureSpec(mid, label, "formula", "%",
                           f"Time in {where}{together} as a share of the analysis window.",
                           expression=f"100 * {mid}__time / window_duration")
    if kind == "entries":
        return MeasureSpec(mid, label, "entries", "count",
                           f"Number of entries into {where}{together} by the test's zone rule. The zone the animal "
                           "is in when the window opens is not an entry.", zones)
    if kind == "latency":
        cap = (" An animal that never entered is given the length of the window." if capped else
               " Empty if the animal never entered (or started there and never left).")
        return MeasureSpec(mid, label, "latency", "s",
                           f"Seconds from the start of the window to the first entry into {where}{together}." + cap,
                           zones, options=(CAPPED,) if capped else ())
    if kind == "distance":
        return MeasureSpec(mid, label, "distance", "cm", f"Path length while in {where}{together}. " + _DISTANCE_DEF,
                           zones)
    if kind == "speed":
        return MeasureSpec(mid, label, "speed", "cm/s", f"Distance travelled in {where}{together} divided by the "
                           "time spent there with a known position.", zones)
    if kind == "mean_distance":
        if len(zones) != 1:
            raise BuilderError("'Mean distance to the middle of a zone' takes exactly one zone.")
        return MeasureSpec(mid, label, "mean_distance", "cm", f"Average distance from the body centre to the middle "
                           f"of {where} over the window (time-weighted).", zones)
    if kind == "path_to_entry":
        return MeasureSpec(mid, label, "path_to_entry", "cm", f"Distance travelled from the start of the window to "
                           f"the first entry into {where}{together} (the whole window if there was none).", zones)
    if kind == "sequence":
        return MeasureSpec(mid, label, "sequence", "", f"The zones among {where} in the order entered.", zones)
    if kind == "sequence_length":
        return MeasureSpec(mid, label, "sequence_length", "count", f"Entries into any of {where}; going into the "
                           "same zone again after leaving it for another counts again.", zones)
    if kind == "alternation_pct":
        n = len(zones)
        return MeasureSpec(mid, label, "alternation_pct", "%",
                           f"100 x runs of {n} consecutive entries into {n} different zones among {where} / "
                           f"(entries - {n - 1}), over overlapping runs (as for a Y-maze).", zones)
    if kind == "distance_total":
        return MeasureSpec(mid, label, "distance", "cm", _DISTANCE_DEF)
    if kind == "speed_total":
        return MeasureSpec(mid, label, "speed", "cm/s", _SPEED_DEF)
    raise BuilderError("Use make_formula for a formula.")


def make_formula(label: str, expression: str, unit: str = "", measure_id: str = "") -> MeasureSpec:
    """A measure computed from others: + - * / and brackets over measure ids (and
    ``window_duration``), e.g. ``(novel_time - familiar_time) / (novel_time + familiar_time)``."""
    label = label.strip()
    if not label:
        raise BuilderError("A formula needs a name.")
    if not expression.strip():
        raise BuilderError("A formula needs something to compute.")
    return MeasureSpec(measure_id or slug(label), label, "formula", unit,
                       f"Computed as {expression.strip()}. Division by zero, or an empty value, gives an empty result.",
                       expression=expression.strip())


def hidden_time(measure: MeasureSpec, zones: tuple[str, ...]) -> MeasureSpec:
    """The seconds a "% of the test" measure is a share of (``<id>__time``), listed just before it."""
    return MeasureSpec(f"{measure.id}__time", f"{measure.label} (seconds)", "time_in", "s",
                       f"Seconds in {zone_list(zones)} during the window.", zones)


@dataclass
class BuiltTest:
    """What the builder holds: a name, the zones (names only; they are drawn on the Arena step),
    the measures in order with the builder kind each came from, the zone rule and the length."""

    name: str
    zones: list[str]
    measures: list[tuple[str, dict[str, Any]]]  # (builder kind or "formula", arguments)
    duration_s: float | None = 300.0
    entry_depth_cm: float = 0.0  # small zones (objects): a depth eats into them from both sides
    notes: str = ""
    entry_share: float | None = None  # the share-of-body rule (e.g. 0.8) instead of the entry depth

    def definition(self) -> AssayDefinition:
        """The test as an assay definition. Raises :class:`BuilderError` with words for the user."""
        name = self.name.strip()
        if not name:
            raise BuilderError("Give the test a name.")
        zones = [z.strip() for z in self.zones]
        if not zones:
            raise BuilderError("Name at least one zone.")
        if len(zones) > MAX_ZONES:
            raise BuilderError(f"At most {MAX_ZONES} zones.")
        for z in zones:
            if not z or slug(z) != z:
                raise BuilderError(f"Zone names use lower-case letters, digits and _ only: {z!r}.")
        if len(set(zones)) != len(zones):
            raise BuilderError("Two zones have the same name.")
        if FLOOR_ZONE in zones:
            raise BuilderError(f"'{FLOOR_ZONE}' is the rest of the floor, there already: choose another name.")
        if self.duration_s is not None and not (isinstance(self.duration_s, (int, float))
                                                and math.isfinite(self.duration_s) and self.duration_s >= 0):
            raise BuilderError("The test's length must be a number of seconds, 0 or more (0: the whole video).")
        if not (isinstance(self.entry_depth_cm, (int, float)) and math.isfinite(self.entry_depth_cm)
                and 0 <= self.entry_depth_cm <= 50):
            raise BuilderError("The entry depth must be between 0 and 50 cm.")
        if self.entry_share is not None and not (isinstance(self.entry_share, (int, float))
                                                 and 0 < self.entry_share <= 1):
            raise BuilderError("The share of the body in a zone must be between 0 and 100%.")
        allowed = [*zones, FLOOR_ZONE]
        if not self.measures:
            raise BuilderError("Pick at least one measure.")
        specs: list[MeasureSpec] = []
        for kind, args in self.measures:
            if kind == "formula":
                m = make_formula(args.get("label", ""), args.get("expression", ""), args.get("unit", ""),
                                 args.get("id", ""))
            else:
                bad = [z for z in args.get("zones", ()) if z not in allowed]
                if bad:
                    raise BuilderError(f"A measure names a zone the test does not have: {', '.join(bad)}.")
                m = make_measure(kind, tuple(args.get("zones", ())), args.get("label", ""), args.get("id", ""),
                                 bool(args.get("capped", False)))
            if kind == "time_pct":
                specs.append(hidden_time(m, tuple(args.get("zones", ()))))
            specs.append(m)
        ids = [m.id for m in specs]
        taken = sorted(set(ids) & set(RESERVED_IDS))
        if taken:
            raise BuilderError(f"'{taken[0]}' is a name Vole uses itself: rename that measure.")
        if len(set(ids)) != len(ids):
            dup = sorted({i for i in ids if ids.count(i) > 1})
            raise BuilderError(f"Two measures have the same name ({', '.join(dup)}): rename one.")
        specs.append(MeasureSpec("unknown_time", "Time not accounted for", "time_unknown", "s", _UNKNOWN_DEF))
        check_formulas(specs)
        return AssayDefinition(
            id=CUSTOM_PREFIX + slug(name), name=name, version=1, arena_kind="custom", duration_s=self.duration_s,
            zone_rule=(ZoneRule(point="body_share", body_share=float(self.entry_share), min_visit_s=0.0,
                                max_gap_s=0.5) if self.entry_share else
                       ZoneRule(point="body_centre", entry_depth_cm=float(self.entry_depth_cm), min_visit_s=0.0,
                                max_gap_s=0.5)),
            motion_rule=MotionRule(), measures=specs,
            notes=(self.notes.strip() + " " if self.notes.strip() else "")
            + f"Built in Vole's test builder. Zones: {', '.join(zones)}; '{FLOOR_ZONE}' is the rest of the floor.",
        )

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "zones": list(self.zones), "duration_s": self.duration_s,
                "entry_depth_cm": self.entry_depth_cm, "notes": self.notes, "entry_share": self.entry_share,
                "measures": [{"kind": k, **a} for k, a in self.measures]}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BuiltTest:
        measures = []
        for m in data.get("measures", []):
            m = dict(m)
            kind = m.pop("kind")
            if "zones" in m:
                m["zones"] = tuple(m["zones"])
            measures.append((kind, m))
        return cls(name=data.get("name", ""), zones=list(data.get("zones", [])), measures=measures,
                   duration_s=data.get("duration_s", 300.0), entry_depth_cm=float(data.get("entry_depth_cm", 0.0)),
                   notes=data.get("notes", ""), entry_share=data.get("entry_share"))


def check_formulas(specs: list[MeasureSpec]) -> None:
    """Every formula refers only to measures computed before it (or ``window_duration``) and can be
    worked out. Raises :class:`BuilderError` naming the formula."""
    known: set[str] = {"window_duration"}
    for m in specs:
        if m.kind == "formula":
            try:
                evaluate_formula(m.expression, dict.fromkeys(known, 1.0))
            except ValueError as e:
                raise BuilderError(f"The formula '{m.label}' cannot be worked out: {e}. A formula may use the "
                                   "names of the measures above it and window_duration.") from e
        known.add(m.id)


def save_test(path: str | Path, test: BuiltTest) -> Path:
    """The test as a file to keep or share: what the builder holds, and the definition it gives
    (so another program can read the measures without Vole's builder)."""
    definition = test.definition()
    path = Path(path)
    path.write_text(json.dumps({"format": ASSAY_FILE_FORMAT, "format_version": ASSAY_FILE_VERSION,
                                "builder": test.to_dict(), "definition": definition.to_dict()},
                               indent=1, default=_json_default), encoding="utf-8")
    return path


def _json_default(v: Any) -> Any:
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if isinstance(v, tuple):
        return list(v)
    raise TypeError(type(v))


def load_test(path: str | Path) -> BuiltTest:
    """A test saved by :func:`save_test`. Raises :class:`BuilderError` with words for the user."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise BuilderError(f"This file could not be read as a test ({e}).") from e
    if not isinstance(data, dict) or data.get("format") != ASSAY_FILE_FORMAT:
        raise BuilderError("This file is not a test saved by Vole.")
    try:
        version = int(data.get("format_version", 1))
    except (TypeError, ValueError) as e:
        raise BuilderError("This test file is damaged (its version is not a number).") from e
    if version > ASSAY_FILE_VERSION:
        raise BuilderError("This test was saved by a newer version of Vole.")
    builder = data.get("builder") or {}
    if not isinstance(builder, dict):
        raise BuilderError("This test file is damaged (it does not describe a test).")
    try:
        test = BuiltTest.from_dict(builder)
    except (KeyError, TypeError, ValueError, AttributeError) as e:
        raise BuilderError(f"This test file is damaged or incomplete ({type(e).__name__}: {e}).") from e
    if not isinstance(test.name, str) or not isinstance(test.zones, list) \
            or not all(isinstance(z, str) for z in test.zones):
        raise BuilderError("This test file is damaged (its name or zones are not text).")
    test.definition()  # refuse a damaged file now, with words
    return test
