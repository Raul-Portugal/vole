"""Computing an assay's measures from a track and an arena.

An assay is data, not code: an :class:`AssayDefinition` names the rule for being in a zone, the
analysis window, and a list of measures. Each measure is one of a small set of kinds
(``time_in``, ``entries``, ``latency``, ``distance``, ``speed``, ``time_unknown``, ``formula``)
with its own plain-language definition and citation, which travel with every result.

The built-in assays are written in exactly this form, so an assay made in the editor gets the
same treatment as a built-in one.
"""

from __future__ import annotations

import ast
import math
import operator
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from vole.arena import Arena
from vole.tracks import Tracks

from .kinematics import Motion, MotionRule, motion
from .zones import UNKNOWN, ZoneOccupancy, ZoneRule, assign_zones

DEFINITION_FORMAT_VERSION = 1
KINDS = ("time_in", "entries", "latency", "distance", "speed", "time_unknown", "formula")


@dataclass(frozen=True)
class MeasureSpec:
    id: str  # short name used in formulas and exports, e.g. "open_time"
    label: str  # what the user sees
    kind: str
    unit: str
    definition: str  # plain-language definition, shown in the application and in exports
    zones: tuple[str, ...] = ()  # zone or group names (for time_in, entries, latency, distance)
    expression: str = ""  # for kind="formula": arithmetic over other measure ids
    citation: str = ""

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"measure {self.id!r}: unknown kind {self.kind!r}")
        if self.kind == "formula" and not self.expression:
            raise ValueError(f"measure {self.id!r}: a formula needs an expression")


@dataclass
class AssayDefinition:
    id: str
    name: str
    version: int
    arena_kind: str
    duration_s: float | None  # length of the analysis window; None = to the end of the video
    zone_rule: ZoneRule
    motion_rule: MotionRule
    measures: list[MeasureSpec]
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": "vole-assay", "format_version": DEFINITION_FORMAT_VERSION,
            "id": self.id, "name": self.name, "version": self.version, "arena_kind": self.arena_kind,
            "duration_s": self.duration_s, "zone_rule": self.zone_rule.to_dict(),
            "motion_rule": self.motion_rule.to_dict(),
            "measures": [{**asdict(m), "zones": list(m.zones)} for m in self.measures],
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AssayDefinition:
        if data.get("format") != "vole-assay":
            raise ValueError("this is not an assay definition")
        if int(data.get("format_version", 1)) > DEFINITION_FORMAT_VERSION:
            raise ValueError("this assay definition was written by a newer version of the software")
        return cls(
            id=data["id"], name=data["name"], version=int(data["version"]), arena_kind=data["arena_kind"],
            duration_s=data.get("duration_s"), zone_rule=ZoneRule(**data["zone_rule"]),
            motion_rule=MotionRule(**data["motion_rule"]),
            measures=[MeasureSpec(**{**m, "zones": tuple(m.get("zones", ()))}) for m in data["measures"]],
            notes=data.get("notes", ""),
        )


@dataclass
class AssayResult:
    definition: AssayDefinition
    values: dict[str, float]  # measure id -> value (NaN where not defined)
    window_s: tuple[float, float]  # start and end of the analysis window, video time
    occupancy: ZoneOccupancy
    motion: Motion
    settings: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def rows(self, individual: str = "") -> list[dict[str, Any]]:
        """One row per measure, ready for a table or a CSV file."""
        return [
            {"assay": self.definition.id, "measure": m.id, "label": m.label, "individual": individual,
             "value": self.values[m.id], "unit": m.unit, "definition": m.definition, "citation": m.citation}
            for m in self.definition.measures
        ]


# ---------------------------------------------------------------------------- formulas
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.USub: operator.neg, ast.UAdd: operator.pos}


def evaluate_formula(expression: str, values: dict[str, float]) -> float:
    """Evaluate arithmetic (+ - * / and brackets) over named measures.

    Division by zero and anything involving an undefined value give NaN, never an error and
    never zero.
    """
    def walk(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id not in values:
                raise ValueError(f"the formula uses {node.id!r}, which is not a measure of this assay")
            return float(values[node.id])
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            a, b = walk(node.left), walk(node.right)
            if isinstance(node.op, ast.Div) and b == 0:
                return math.nan
            return _OPS[type(node.op)](a, b)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](walk(node.operand))
        raise ValueError("a formula may only use numbers, measure names, + - * / and brackets")

    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as e:
        raise ValueError(f"the formula {expression!r} could not be read") from e
    return walk(tree)


# ---------------------------------------------------------------------------- computing
def _members(arena: Arena, names: tuple[str, ...]) -> set[int]:
    """Zone indices for a mix of zone names and group names."""
    out: set[int] = set()
    for name in names:
        if name in arena.groups:
            out.update(arena.zone_names.index(z) for z in arena.groups[name])
        elif name in arena.zones:
            out.add(arena.zone_names.index(name))
        else:
            raise ValueError(f"the arena has no zone or group called {name!r}")
    return out


def compute_assay(
    tracks: Tracks,
    arena: Arena,
    definition: AssayDefinition,
    start_s: float | None = None,
    duration_s: float | None = None,
    individual: int = 0,
) -> AssayResult:
    """Compute every measure of ``definition`` over the analysis window.

    The window starts at ``start_s`` (default: the trial start found by the tracker, else the
    start of the video) and lasts ``duration_s`` (default: the definition's duration).
    """
    time_s = tracks.time_s
    if start_s is None:
        start_s = tracks.attrs.get("trial_start_s")
    if start_s is None:
        start_s = float(time_s[0]) if len(time_s) else 0.0
    duration = duration_s if duration_s is not None else definition.duration_s
    video_end = float(time_s[-1]) if len(time_s) else 0.0
    end_s = start_s + duration if duration is not None else math.inf

    occ = assign_zones(tracks, arena, definition.zone_rule, individual)
    mot = motion(tracks, arena.px_per_cm, definition.motion_rule, individual)
    warnings: list[str] = []

    # seconds of each frame that fall inside the window
    frame_start = time_s
    frame_end = time_s + occ.dt
    inside = np.clip(np.minimum(frame_end, end_s) - np.maximum(frame_start, start_s), 0.0, None)
    in_window = (time_s >= start_s) & (time_s < end_s)
    covered = float(inside.sum())
    if duration is not None and covered < duration - 0.5:
        warnings.append(
            f"The video ends {duration - covered:.1f} s before the end of the {duration:.0f} s analysis window."
        )
    scale = 1.0 / arena.px_per_cm if arena.px_per_cm else None
    if scale is None:
        warnings.append("The arena has no scale, so distances and speeds are in pixels.")

    def to_len(px: float) -> float:
        return px * scale if scale is not None else px

    values: dict[str, float] = {}
    for m in definition.measures:
        if m.kind == "formula":
            continue
        zones = _members(arena, m.zones) if m.zones else set()
        in_zone = np.isin(occ.zone, list(zones)) if zones else np.ones(len(time_s), bool)
        if m.kind == "time_in":
            values[m.id] = float(inside[in_zone].sum())
        elif m.kind == "time_unknown":
            values[m.id] = float(inside[occ.zone == UNKNOWN].sum())
        elif m.kind == "entries":
            values[m.id] = float(_count_entries(occ, zones, start_s, end_s))
        elif m.kind == "latency":
            first = _first_entry(occ, zones, start_s, end_s)
            values[m.id] = first - start_s if first is not None else math.nan
        elif m.kind == "distance":
            values[m.id] = to_len(mot.distance_px(in_window & in_zone))
        elif m.kind == "speed":
            seconds = float(inside[in_zone & (occ.zone != UNKNOWN)].sum())
            values[m.id] = to_len(mot.distance_px(in_window & in_zone)) / seconds if seconds > 0 else math.nan
    values["window_duration"] = covered  # available to formulas
    for m in definition.measures:
        if m.kind == "formula":
            values[m.id] = evaluate_formula(m.expression, values)

    return AssayResult(
        definition=definition, values=values, window_s=(float(start_s), float(min(end_s, video_end))),
        occupancy=occ, motion=mot, warnings=warnings,
        settings={"start_s": float(start_s), "duration_s": duration, "px_per_cm": arena.px_per_cm,
                  "zone_rule": definition.zone_rule.to_dict(), "motion_rule": definition.motion_rule.to_dict(),
                  "assay": definition.id, "assay_version": definition.version},
    )


def _entry_times(occ: ZoneOccupancy, zones: set[int]) -> list[float]:
    """Moments at which the animal came into the group from somewhere else known.

    The zone the animal is in when it is first seen is not an entry (it was placed there), and
    reappearing in the same group after a stretch of "unknown" is not a new entry.
    """
    names = occ.zone_names
    times = []
    previous: int | None = None  # the last known zone
    for v in occ.visits:
        z = names.index(v.zone)
        if previous is not None and z in zones and previous not in zones:
            times.append(v.start_s)
        previous = z
    return times


def _count_entries(occ: ZoneOccupancy, zones: set[int], start_s: float, end_s: float) -> int:
    return sum(1 for t in _entry_times(occ, zones) if start_s <= t < end_s)


def _first_entry(occ: ZoneOccupancy, zones: set[int], start_s: float, end_s: float) -> float | None:
    for t in _entry_times(occ, zones):
        if start_s <= t < end_s:
            return t
    return None
