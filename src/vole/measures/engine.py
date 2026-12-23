"""Computing an assay's measures from a track and an arena.

An assay is data, not code: an :class:`AssayDefinition` names the rule for being in a zone, the
analysis window, and a list of measures. Each measure is one of a small set of kinds
(``time_in``, ``entries``, ``latency``, ``distance``, ``speed``, ``time_unknown``, ``formula``,
and the kinds that work on the order in which zones were entered: ``sequence``,
``sequence_length``, ``alternations``, ``alternation_pct``, ``same_returns``,
``alternate_returns``, ``start_zone``), and the kinds that work on how still the animal is
(``immobile_time``, ``mobile_time``, ``immobile_latency``, ``immobile_longest``,
``immobile_bouts``; ``vole.measures.immobility``), each with its own plain-language definition
and citation, which travel with every result.

The built-in assays are written in exactly this form, so an assay made in the editor gets the
same treatment as a built-in one.
"""

from __future__ import annotations

import ast
import math
import operator
from dataclasses import asdict, dataclass, field, replace
from typing import Any

import cv2
import numpy as np

from vole.arena import Arena
from vole.tracks import Tracks

from .exploration import ExplorationRule, exploration_measures, exploring, nose_lost_beside
from .immobility import (
    LOW_FRAME_RATE,
    SHORT_WARN_S,
    ImmobilityRule,
    immobility,
    immobility_measures,
    shortened,
)
from .kinematics import Motion, MotionRule, motion
from .social import SOCIAL_KINDS, SocialRule, social_frames, social_measures
from .zones import UNKNOWN, ZoneOccupancy, ZoneRule, assign_zones

DEFINITION_FORMAT_VERSION = 1
SEQUENCE_KINDS = ("sequence", "sequence_length", "alternations", "alternation_pct", "same_returns",
                  "alternate_returns", "start_zone", "first_entry")
TEXT_KINDS = ("sequence", "start_zone", "first_entry")  # their value is text, kept in ``AssayResult.texts``
IMMOBILITY_KINDS = ("immobile_time", "mobile_time", "immobile_latency", "immobile_longest", "immobile_bouts")
SHORT_KINDS = ("shortened_time",)  # a hanging mouse's body under half its height for over 2 s (climbing its tail)
# distance from the animal to the middle of a zone (a water maze's platform): the time-weighted mean
# over the window (Gallagher's proximity), and its sum over time (cumulative search error, cm x s)
PLACE_KINDS = ("mean_distance", "cumulative_distance")
# vanishing into a zone the camera cannot see into (a Barnes maze's escape tunnel) and staying out of
# sight for at least ESCAPE_UNSEEN_S, or until the video ends: seconds from the window's start
ESCAPE_KINDS = ("escape_latency",)
ESCAPE_UNSEEN_S = 5.0
# exploring an object with the nose (vole.measures.exploration): seconds, bouts, latency to the first
EXPLORE_KINDS = ("explore_time", "explore_bouts", "explore_latency")
# seconds of the window in which the nose was not found: exploration and nose contacts are not seen then
NOSE_KINDS = ("nose_unknown",)
# a Barnes maze's holes checked with the nose (vole.measures.exploration.hole_measures); zones: the role or
# zones naming every hole, the target hole first
HOLE_KINDS = ("primary_errors", "wrong_hole_visits", "primary_hole_distance", "first_target_visit_s")
# time with the body centre on a zone, frame by frame, with no entry rule (the centre of a maze counted
# whenever the body centre is on it, the convention of software that scores by the centre point alone)
ON_KINDS = ("time_on",)
KINDS = ("time_in", "entries", "latency", "distance", "speed", "time_unknown", "formula", "path_to_entry", *ON_KINDS,
         *PLACE_KINDS, *SEQUENCE_KINDS, *IMMOBILITY_KINDS, *ESCAPE_KINDS, *EXPLORE_KINDS, *NOSE_KINDS, *HOLE_KINDS,
         *SOCIAL_KINDS, *SHORT_KINDS)
# options of the sequence kinds
WITH_START = "with_start"  # the zone the animal was in when the window opened counts as the first entry
NO_REPEATS = "no_repeats"  # leaving a zone and coming back into it is not a new entry
PER_ENTRY = "per_entry"  # alternation %: divide by all entries, not by the number of possible alternations
# latency: an animal that never got there is given the length of the window (a water maze's escape
# latency, by convention the trial's cap), not "not defined"
CAPPED = "capped"
# exploration: the nose near the zone is enough (no heading or on-top test): hole-board holes, contact zones
NOSE_ONLY = "nose_only"
# when to say that a lost nose may hide exploration: at least this many seconds beside the object, and more
# than this share of the time that was, or may have been, exploring
SLANT_WARN = 1.15  # the scale differing this much across the floor is said beside distances
NOSE_LOST_WARN_S, NOSE_LOST_WARN_SHARE = 1.0, 0.05
STOOD_IN_WARN_S = 0.5  # seconds judged by a stand-in body before the result says so
OPTIONS = (WITH_START, NO_REPEATS, PER_ENTRY, CAPPED, NOSE_ONLY)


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
    options: tuple[str, ...] = ()  # for the sequence kinds: see OPTIONS
    warn_below: float | None = None  # a value under this adds a warning to the result
    warn_text: str = ""  # what the warning says after the value
    # immobility kinds only: measured from this many seconds after the window opens (many labs score
    # only the last 4 minutes of a 6-minute swim or suspension: 120). Formulas then have
    # ``window_duration_from_<seconds>``, the seconds of the window covered from there.
    from_s: float = 0.0
    # immobility kinds only: measured up to this many seconds after the window opens (0: to its end).
    # Formulas then have ``window_duration_from_<from_s>_to_<to_s>``. Used for a time bin, such as
    # each minute of a freezing test.
    to_s: float = 0.0

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"measure {self.id!r}: unknown kind {self.kind!r}")
        unknown = [o for o in self.options if o not in OPTIONS]
        if unknown:
            raise ValueError(f"measure {self.id!r}: unknown options {unknown}")
        if self.kind in SEQUENCE_KINDS and not self.zones:
            raise ValueError(f"measure {self.id!r}: name the zones whose order of entry is meant")
        if self.kind == "formula" and not self.expression:
            raise ValueError(f"measure {self.id!r}: a formula needs an expression")
        if self.kind in (*PLACE_KINDS, *ESCAPE_KINDS, *EXPLORE_KINDS, "path_to_entry") and not self.zones:
            raise ValueError(f"measure {self.id!r}: name the zone it is about")
        if CAPPED in self.options and self.kind not in ("latency", *ESCAPE_KINDS):
            raise ValueError(f"measure {self.id!r}: only a latency can be capped")
        if self.from_s and self.kind not in IMMOBILITY_KINDS:
            raise ValueError(f"measure {self.id!r}: only immobility measures can start later in the window")
        if self.to_s and (self.kind not in IMMOBILITY_KINDS or self.to_s <= self.from_s):
            raise ValueError(f"measure {self.id!r}: only immobility measures can stop early, after they start")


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
    immobility_rule: ImmobilityRule | None = None  # for the immobility kinds
    exploration_rule: ExplorationRule | None = None  # for the exploration kinds
    social_rule: SocialRule | None = None  # for the social kinds (animals sharing an arena)

    def to_dict(self) -> dict[str, Any]:
        extra = {"immobility_rule": self.immobility_rule.to_dict()} if self.immobility_rule is not None else {}
        if self.exploration_rule is not None:
            extra["exploration_rule"] = self.exploration_rule.to_dict()
        if self.social_rule is not None:
            extra["social_rule"] = self.social_rule.to_dict()
        return {**extra,
            "format": "vole-assay", "format_version": DEFINITION_FORMAT_VERSION,
            "id": self.id, "name": self.name, "version": self.version, "arena_kind": self.arena_kind,
            "duration_s": self.duration_s, "zone_rule": self.zone_rule.to_dict(),
            "motion_rule": self.motion_rule.to_dict(),
            "measures": [{**asdict(m), "zones": list(m.zones), "options": list(m.options)}
                         for m in self.measures],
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
            measures=[MeasureSpec(**{**m, "zones": tuple(m.get("zones", ())),
                                     "options": tuple(m.get("options", ()))}) for m in data["measures"]],
            notes=data.get("notes", ""),
            immobility_rule=ImmobilityRule(**data["immobility_rule"]) if data.get("immobility_rule") else None,
            exploration_rule=(ExplorationRule(**data["exploration_rule"])
                              if data.get("exploration_rule") else None),
            social_rule=SocialRule(**data["social_rule"]) if data.get("social_rule") else None,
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
    texts: dict[str, str] = field(default_factory=dict)  # measures whose value is text (an arm sequence)

    def value(self, measure_id: str) -> float | str:
        """A measure's value: its text if it is a text measure, else its number."""
        return self.texts[measure_id] if measure_id in self.texts else self.values[measure_id]

    def rows(self, individual: str = "") -> list[dict[str, Any]]:
        """One row per measure, ready for a table or a CSV file."""
        return [
            {"assay": self.definition.id, "measure": m.id, "label": m.label, "individual": individual,
             "value": self.value(m.id), "unit": m.unit, "definition": m.definition, "citation": m.citation}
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
def _centre_of(polygon: np.ndarray) -> np.ndarray:
    """The middle (centroid) of a zone's area."""
    m = cv2.moments(np.asarray(polygon, np.float32).reshape(-1, 1, 2))
    if abs(m["m00"]) < 1e-9:
        return np.asarray(polygon, float).mean(axis=0)
    return np.array([m["m10"] / m["m00"], m["m01"] / m["m00"]])


def _zone_polygon(arena: Arena, name: str) -> np.ndarray:
    layer = arena.layer_of(name)
    if layer is not None:
        return arena.layers[layer][name]
    if name in arena.zones:
        return arena.zones[name]
    raise ValueError(f"the arena has no zone called {name!r}")


def _members(arena: Arena, names: tuple[str, ...]) -> set[int]:
    """Zone indices for a mix of zone names and group names."""
    out: set[int] = set()
    for name in names:
        if name in arena.groups:
            out.update(arena.zone_names.index(z) for z in arena.groups[name])
        elif name in arena.roles:
            out.update(arena.zone_names.index(z) for z in arena.roles[name])
        elif name in arena.zones:
            out.add(arena.zone_names.index(name))
        else:
            raise ValueError(f"the arena has no zone or group called {name!r}")
    return out


def nose_source_warning(tracks: Tracks) -> str:
    """Where the nose of these tracks comes from, and what that has (not) been checked against: a
    sentence for the results, or "" for points imported from another program (the application says
    so on its own)."""
    pm = tracks.attrs.get("pose_model")
    if str(tracks.attrs.get("tracker", "")).startswith("import:"):
        return ""
    if pm:
        err = (pm.get("held_out_error") or {}) if isinstance(pm, dict) else {}
        words = f"The nose comes from the pose model {pm.get('file', '')}"
        if err.get("mean_px") is not None:
            words += (f" (error {float(err['mean_px']):.1f} px on labelled frames kept aside from training"
                      + (", taken from the same recordings as the training frames, so likely too kind"
                         if pm.get("held_out_same_recordings") else "") + ")")
        elif isinstance(pm, dict) and pm.get("measured_error"):
            from vole.pose.general import unseen_lab_words

            unseen = unseen_lab_words(pm.get("measured_error"))
            if unseen:
                words += f", {unseen}"
        share = pm.get("nose_from_model_share")
        if share is not None and share < 0.95:
            words += (f"; the model was sure of the nose in only {100 * share:.0f}% of the frames where the animal "
                      "was found, and the outline's nose stands in for the rest")
        return words + ". Exploration from it has not been compared with a person's scoring."
    return ("The nose comes from the outline of the body (no pose model was run); it passed its bar on one "
            "public open-field set but has not been checked on this set-up, nor exploration against a person.")


def compute_assay(
    tracks: Tracks,
    arena: Arena,
    definition: AssayDefinition,
    start_s: float | None = None,
    duration_s: float | None = None,
    individual: int = 0,
) -> AssayResult:
    """Compute every measure of ``definition`` over the analysis window.

    The window starts at ``start_s`` (default: the trial start found by the tracker, for this
    animal if the tracker found one per animal, else the start of the video) and lasts
    ``duration_s`` (default: the definition's duration).
    """
    time_s = tracks.time_s
    if start_s is None and tracks.attrs.get("trial_starts_s") is not None:
        start_s = tracks.attrs["trial_starts_s"][individual]
    if start_s is None:
        start_s = tracks.attrs.get("trial_start_s")
    if start_s is None:
        start_s = float(time_s[0]) if len(time_s) else 0.0
    duration = duration_s if duration_s is not None else definition.duration_s
    video_end = float(time_s[-1]) if len(time_s) else 0.0
    end_s = start_s + duration if duration is not None else math.inf

    rule = definition.zone_rule

    def rule_for(sub: Arena) -> ZoneRule:
        """The zone rule for one partition: a hidden zone applies only where it is a zone (it may
        belong to a layer, as a Barnes maze's target hole does)."""
        return rule if not rule.hidden_zone or rule.hidden_zone in sub.zones else replace(rule, hidden_zone="")

    if rule.hidden_zone and rule.hidden_zone not in arena.zones and arena.layer_of(rule.hidden_zone) is None:
        raise ValueError(f"the hidden zone {rule.hidden_zone!r} is not a zone of this arena")
    occ = assign_zones(tracks, arena, rule_for(arena), individual)
    mot = motion(tracks, arena.px_per_cm, definition.motion_rule, individual)
    layer_occ: dict[str, tuple[ZoneOccupancy, Arena]] = {}

    def partition(names: tuple[str, ...]) -> tuple[ZoneOccupancy, set[int]]:
        """The zone assignment the named zones belong to (the arena's own, or one of its layers)."""
        names = tuple(z for n in names for z in (arena.roles[n] if n in arena.roles else [n]))
        if not names:
            return occ, set()
        layers = {arena.layer_of(n) for n in names}
        if len(layers) > 1:
            raise ValueError(f"the zones {list(names)} belong to different layers of the arena")
        layer = layers.pop()
        if layer is None:
            return occ, _members(arena, names)
        if layer not in layer_occ:
            sub = arena.layer_arena(layer)
            layer_occ[layer] = (assign_zones(tracks, sub, rule_for(sub), individual), sub)
        o, sub = layer_occ[layer]
        return o, {sub.zone_names.index(n) for n in names}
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
    if scale is None and any(m.kind in ("distance", "speed") for m in definition.measures):
        warnings.append("The arena has no scale, so distances and speeds are in pixels.")
    in_cm = any(m.kind in ("distance", "speed", "path_to_entry", *PLACE_KINDS, *EXPLORE_KINDS, *SOCIAL_KINDS)
                for m in definition.measures)
    spread = arena.scale_spread()
    if in_cm and spread > SLANT_WARN:
        warnings.append(f"The camera looks at the floor at a slant: a centimetre takes {spread:.1f} times as many pixels at "
                        "one side of the floor as at the other. The zones allow for that, but distances and speeds use one "
                        "scale for the whole floor, so they read too short where the floor is far from the camera and too "
                        "long where it is near. Compare them only between animals filmed the same way.")
    aspect = float((tracks.attrs.get("video") or {}).get("pixel_aspect") or 1.0)
    if in_cm and abs(aspect - 1.0) > 0.005:
        warnings.append(f"The pixels of this video are not square (each is {aspect:.2f} times as wide as it is high), and "
                        "distances do not allow for that: they can be off by as much. Convert the video to square pixels "
                        "and analyse the copy.")
    if definition.immobility_rule is not None and len(time_s) > 1:
        fps = 1.0 / float(np.median(np.diff(time_s)))
        if fps < LOW_FRAME_RATE:
            warnings.append(f"The video has {fps:.0f} frames per second; under {LOW_FRAME_RATE:.0f}, immobility reads "
                            "differently from 30 frames per second (slower videos read as more immobile), so compare "
                            "it only with videos of the same frame rate.")

    def to_len(px: float) -> float:
        return px * scale if scale is not None else px

    values: dict[str, float] = {}
    texts: dict[str, str] = {}
    imm = None
    if any(m.kind in IMMOBILITY_KINDS for m in definition.measures):
        if definition.immobility_rule is None:
            raise ValueError(f"assay {definition.id!r} has immobility measures but no immobility rule")
        imm = immobility(tracks, definition.immobility_rule, individual)
        if imm.rule.signal != definition.immobility_rule.signal:
            warnings.append(f"These tracks were made before the movement measure {definition.immobility_rule.signal!r} "
                            f"existed, so the earlier one ({imm.rule.signal!r}, threshold {imm.rule.threshold:g}) was "
                            "used; analyse the video again for the current one.")
        values.update(immobility_measures(imm, time_s, start_s, end_s))
        for later, until in sorted({(m.from_s, m.to_s) for m in definition.measures
                                    if m.kind in IMMOBILITY_KINDS and (m.from_s or m.to_s)}):
            stop = min(end_s, start_s + until) if until else end_s
            part = immobility_measures(imm, time_s, start_s + later, stop)
            suffix = _part_suffix(later, until)
            values.update({f"{k}{suffix}": v for k, v in part.items()})
            sub = np.clip(np.minimum(frame_end, stop) - np.maximum(frame_start, start_s + later), 0.0, None)
            values[f"window_duration{suffix}"] = float(sub.sum())
    explore_cache: dict[tuple, dict[str, float]] = {}
    nose_lost: dict[str, tuple[float, float]] = {}  # object -> seconds without a nose beside it, seconds exploring
    hole_cache: dict[tuple, dict[str, float]] = {}
    social: dict[str, float] | None = None
    if any(m.kind in SOCIAL_KINDS for m in definition.measures):
        s_rule = definition.social_rule or SocialRule()
        # per-frame facts are the same for every animal of the video: worked out once per tracks
        key = ("social_frames", tuple(sorted(s_rule.to_dict().items())), arena.px_per_cm)
        cache = tracks.__dict__.setdefault("_measure_cache", {})
        if key not in cache:
            cache[key] = social_frames(tracks, arena.px_per_cm, s_rule)
        social = social_measures(tracks, individual, arena.px_per_cm, s_rule, start_s, end_s, cache[key])
    for m in definition.measures:
        if m.kind in SOCIAL_KINDS:
            values[m.id] = social[m.kind] if social is not None else math.nan
            continue
        if m.kind in HOLE_KINDS:
            names = tuple(z for n in m.zones for z in (arena.roles[n] if n in arena.roles else [n]))
            if not names:  # the table's holes were not laid out
                values[m.id] = math.nan
                continue
            if names not in hole_cache:
                from .exploration import hole_measures, hole_visits

                polys = {n: _zone_polygon(arena, n) for n in names}
                visits = hole_visits(tracks, polys, arena.px_per_cm, definition.exploration_rule or ExplorationRule(),
                                     individual)
                hole_cache[names] = hole_measures(visits, names[0], list(names), start_s, end_s)
            values[m.id] = hole_cache[names][m.kind]
            continue
        if m.kind in NOSE_KINDS:
            values[m.id] = (float(inside[~np.isfinite(tracks.point("nose", individual)).all(1)].sum())
                            if tracks.has_keypoint("nose") else math.nan)
            continue
        if m.kind in EXPLORE_KINDS:
            names = tuple(z for n in m.zones for z in (arena.roles[n] if n in arena.roles else [n]))
            if not names:  # a role naming no object for this animal
                values[m.id] = math.nan
                continue
            key = (names, NOSE_ONLY in m.options)
            if key not in explore_cache:
                ex_rule = definition.exploration_rule or ExplorationRule()
                flags, known, bouts = None, None, []
                for n in names:
                    ex = exploring(tracks, _zone_polygon(arena, n), arena.px_per_cm, ex_rule, individual,
                                   nose_only=NOSE_ONLY in m.options)
                    flags = ex.frames if flags is None else flags | ex.frames
                    known = ex.known
                    bouts += ex.bouts
                if len(names) > 1:  # bouts of the union: recount from the joined frames
                    from .exploration import _bouts
                    flags, bouts = _bouts(flags, time_s, occ.dt, 0.0, 0.0)
                from .exploration import Exploring
                explore_cache[key] = exploration_measures(Exploring(flags, known, bouts), time_s, start_s, end_s)
                if len(names) == 1 and names[0] not in nose_lost:
                    nose_lost[names[0]] = (
                        nose_lost_beside(tracks, _zone_polygon(arena, names[0]), arena.px_per_cm, ex_rule, inside,
                                         individual), explore_cache[key]["explore_time"])
                if NOSE_ONLY not in m.options:
                    msg = nose_source_warning(tracks)
                    if msg and msg not in warnings:
                        warnings.append(msg)
            values[m.id] = explore_cache[key][m.kind]
            continue
        if m.kind in SHORT_KINDS:
            short = shortened(tracks, individual)
            values[m.id] = math.nan if short is None else float(inside[short].sum())
            if short is not None and values[m.id] > SHORT_WARN_S:
                warnings.append(f"The body was under half its usual height for {values[m.id]:.0f} s (over "
                                f"{SHORT_WARN_S:g} s): the mouse may have climbed its tail. A mouse holding on "
                                "up there reads as immobile; look at it on Review, and leave it out if it climbed.")
            continue
        if m.kind in IMMOBILITY_KINDS:
            values[m.id] = values[f"{m.kind}{_part_suffix(m.from_s, m.to_s)}" if (m.from_s or m.to_s) else m.kind]
            continue
        if m.kind == "formula":
            continue
        if m.kind in PLACE_KINDS:
            point = definition.zone_rule.point if definition.zone_rule.point in tracks.keypoints else "body_centre"
            xy = tracks.point(point, individual)
            goal = _centre_of(_zone_polygon(arena, m.zones[0]))
            d = np.hypot(xy[:, 0] - goal[0], xy[:, 1] - goal[1])
            seen = np.isfinite(d) & (inside > 0)
            total = float((d[seen] * inside[seen]).sum())
            if m.kind == "mean_distance":
                weight = float(inside[seen].sum())
                values[m.id] = to_len(total / weight) if weight > 0 else math.nan
            else:
                values[m.id] = to_len(total)
            continue
        zone_occ, zones = partition(m.zones) if m.zones else (occ, set())
        if m.zones and not zones:  # a role naming no zone: not given, or not in this box
            values[m.id] = math.nan
            continue
        if m.kind in ESCAPE_KINDS:
            seen = np.isfinite(tracks.point("body_centre", individual)[:, 0])
            t_escape = _escape_time(zone_occ, zones, seen, time_s, start_s, end_s)
            if t_escape is not None:
                values[m.id] = t_escape - start_s
            else:
                values[m.id] = min(end_s, video_end) - start_s if CAPPED in m.options else math.nan
            continue
        if m.kind == "path_to_entry":
            first = _first_entry(zone_occ, zones, start_s, end_s)
            stop = first if first is not None else end_s
            values[m.id] = to_len(mot.distance_px(in_window & (time_s <= stop)))  # incl. the step onto it
            continue
        if m.kind in SEQUENCE_KINDS:
            number, text = _sequence_measure(m, zone_occ, zones, start_s, end_s)
            values[m.id] = number
            if text is not None:
                texts[m.id] = text
            continue
        if m.kind == "time_on":
            names = [z for n in m.zones for z in (arena.groups.get(n) or [n])]
            centre = tracks.point("body_centre", individual)
            on = np.zeros(len(time_s), bool)
            for n in names:
                on |= arena.signed_distance(n, centre) >= 0  # not found (NaN) is never on it
            values[m.id] = float(inside[on].sum())
            continue
        in_zone = np.isin(zone_occ.zone, list(zones)) if zones else np.ones(len(time_s), bool)
        if m.kind == "time_in":
            values[m.id] = float(inside[in_zone].sum())
        elif m.kind == "time_unknown":
            values[m.id] = float(inside[occ.zone == UNKNOWN].sum())
        elif m.kind == "entries":
            values[m.id] = float(_count_entries(zone_occ, zones, start_s, end_s))
        elif m.kind == "latency":
            first = _first_entry(zone_occ, zones, start_s, end_s)
            if first is not None:
                values[m.id] = first - start_s
            else:
                values[m.id] = min(end_s, video_end) - start_s if CAPPED in m.options else math.nan
        elif m.kind == "distance":
            values[m.id] = to_len(mot.distance_px(in_window & in_zone))
        elif m.kind == "speed":
            seconds = float(inside[in_zone & (occ.zone != UNKNOWN)].sum())
            values[m.id] = to_len(mot.distance_px(in_window & in_zone)) / seconds if seconds > 0 else math.nan
    lost = [f"{gone:.0f} s beside {name.replace('_', ' ')}" for name, (gone, seconds) in sorted(nose_lost.items())
            if gone >= NOSE_LOST_WARN_S and gone > NOSE_LOST_WARN_SHARE * (gone + seconds)]
    if lost:
        warnings.append(f"The nose was not found for {' and '.join(lost)}. Exploration there cannot be seen and counts "
                        "as none, so these times are too short and an index comparing them may be wrong.")
    if social is not None and tracks.has_keypoint("nose"):
        unseen = ~np.isfinite(tracks.point("nose", individual)).all(1)
        touching = cache[key].contact[:, individual].any(1)
        gone, together = float(inside[unseen & touching].sum()), float(inside[touching].sum())
        if gone >= NOSE_LOST_WARN_S and gone > NOSE_LOST_WARN_SHARE * together:
            warnings.append(f"The nose of {tracks.individuals[individual]} was not found for {gone:.0f} s of its "
                            f"{together:.0f} s in contact, so its nose times are too short.")
    if occ.stood_in is not None:
        stood = float(inside[occ.stood_in].sum())
        if stood >= STOOD_IN_WARN_S:
            warnings.append(f"For {stood:.0f} s there is a position but no body outline (put right by hand, or points from "
                            "another program). There an oval of the animal's size stood in for the outline to decide "
                            "which zone it was in.")
    values["window_duration"] = covered  # available to formulas
    for m in definition.measures:
        if m.kind == "formula":
            values[m.id] = evaluate_formula(m.expression, values)
    for m in definition.measures:
        v = values[m.id]
        if m.warn_below is not None and math.isfinite(v) and v < m.warn_below:
            warnings.append(f"{m.label}: {v:g}, fewer than {m.warn_below:g}. {m.warn_text}".strip())

    return AssayResult(
        definition=definition, values=values, window_s=(float(start_s), float(min(end_s, video_end))),
        occupancy=occ, motion=mot, warnings=warnings, texts=texts,
        settings={"start_s": float(start_s), "duration_s": duration, "px_per_cm": arena.px_per_cm,
                  "zone_rule": definition.zone_rule.to_dict(), "motion_rule": definition.motion_rule.to_dict(),
                  "assay": definition.id, "assay_version": definition.version,
                  **({"immobility_rule": imm.rule.to_dict()} if imm is not None else {}),  # the one used
                  **({"exploration_rule": (definition.exploration_rule or ExplorationRule()).to_dict()}
                     if explore_cache else {}),
                  **({"social_rule": (definition.social_rule or SocialRule()).to_dict()} if social is not None else {})},
    )


def _part_suffix(from_s: float, to_s: float) -> str:
    """How the values of a part of the window are named: ``_from_120`` (to the end, as before
    bins existed) or ``_from_60_to_120``."""
    return f"_from_{from_s:g}" + (f"_to_{to_s:g}" if to_s else "")


def _escape_time(occ: ZoneOccupancy, zones: set[int], seen: np.ndarray, time_s: np.ndarray,
                 start_s: float, end_s: float) -> float | None:
    """When the animal first went out of sight into one of ``zones`` (given to it by the hidden-zone
    rule) and stayed unseen for ``ESCAPE_UNSEEN_S`` or until the video ended; None if it never did
    within the window."""
    in_zone = np.isin(occ.zone, list(zones))
    n = len(seen)
    t = 0
    while t < n:
        if seen[t] or not in_zone[t]:
            t += 1
            continue
        a = t
        while t < n and not seen[t] and in_zone[t]:
            t += 1
        if not start_s <= time_s[a] < end_s:
            continue
        last = time_s[t - 1] + float(occ.dt[t - 1])
        if t == n or last - time_s[a] >= ESCAPE_UNSEEN_S:
            return float(time_s[a])
    return None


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


# ---------------------------------------------------------------------------- order of entries
def entry_sequence(occ: ZoneOccupancy, zones: set[int], start_s: float, end_s: float,
                   ) -> tuple[str | None, list[tuple[str, float]]]:
    """The order in which the animal entered the given zones during the window.

    Returns the zone it was in when the window opened (``None`` if that was not one of
    ``zones``, for example the centre) and the entries after that as ``(zone, time)``. An entry
    is a visit to one of the zones that follows a visit to any other zone, so leaving an arm for
    the centre and coming back is an entry into the same arm again, while being lost from view
    and reappearing in the same zone is not.
    """
    names = occ.zone_names
    wanted = {names[z] for z in zones}
    start_zone: str | None = None
    start_seen = False
    entries: list[tuple[str, float]] = []
    previous: str | None = None
    for v in occ.visits:
        if v.start_s >= end_s:
            break
        is_start = False
        if not start_seen and v.stop_s > start_s:
            start_seen = True
            if v.start_s <= start_s or previous is None:
                is_start = True  # where it was when the window opened, or where it was first seen
                start_zone = v.zone if v.zone in wanted else None
        if (not is_start and previous is not None and v.zone != previous and v.zone in wanted
                and start_s <= v.start_s < end_s):
            entries.append((v.zone, v.start_s))
        previous = v.zone
    return start_zone, entries


def zone_letter(name: str) -> str:
    """``arm_a`` is written ``A`` in a sequence; other zones keep their name."""
    return name[4:].upper() if name.startswith("arm_") and len(name) > 4 else name


def sequence_text(zones: list[str]) -> str:
    letters = [zone_letter(z) for z in zones]
    return ("" if all(len(x) == 1 for x in letters) else " ").join(letters)


def count_alternations(sequence: list[str], n_zones: int) -> int:
    """Runs of ``n_zones`` consecutive entries that are all into different zones, counted over
    overlapping runs (for a Y-maze: triplets such as A B C within A B C A C)."""
    if n_zones < 2:
        return 0
    return sum(1 for i in range(len(sequence) - n_zones + 1)
               if len(set(sequence[i:i + n_zones])) == n_zones)


def _sequence_measure(m: MeasureSpec, occ: ZoneOccupancy, zones: set[int], start_s: float,
                      end_s: float) -> tuple[float, str | None]:
    """The number (NaN for a text measure) and the text (None for a number) of a sequence measure."""
    start_zone, entries = entry_sequence(occ, zones, start_s, end_s)
    seq = [z for z, _ in entries]
    if WITH_START in m.options and start_zone is not None:
        seq = [start_zone, *seq]
    if NO_REPEATS in m.options:
        seq = [z for i, z in enumerate(seq) if i == 0 or z != seq[i - 1]]
    k = len(zones)
    if m.kind == "sequence":
        return math.nan, sequence_text(seq)
    if m.kind == "start_zone":
        return math.nan, zone_letter(start_zone) if start_zone is not None else ""
    if m.kind == "first_entry":  # the first of the zones entered (a T-maze's choice); "" if none
        return math.nan, zone_letter(seq[0]) if seq else ""
    if m.kind == "sequence_length":
        return float(len(seq)), None
    if m.kind == "alternations":
        return float(count_alternations(seq, k)), None
    if m.kind == "same_returns":
        return float(sum(1 for i in range(1, len(seq)) if seq[i] == seq[i - 1])), None
    if m.kind == "alternate_returns":
        return float(sum(1 for i in range(2, len(seq)) if seq[i] == seq[i - 2] != seq[i - 1])), None
    # alternation_pct
    possible = len(seq) if PER_ENTRY in m.options else len(seq) - (k - 1)
    if possible <= 0 or len(seq) < k:  # no set of three entries: no alternation was possible
        return math.nan, None
    return 100.0 * count_alternations(seq, k) / possible, None
