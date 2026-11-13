"""Built-in assay definitions. Sources and alternatives: docs/research/assay-conventions.md."""

from __future__ import annotations

from .engine import AssayDefinition, MeasureSpec
from .kinematics import MotionRule
from .zones import ZoneRule

_WF = "Walf & Frye 2007, Nat Protoc 2:322, doi:10.1038/nprot.2007.44"
_PELLOW = "Pellow et al. 1985, J Neurosci Methods 14:149"

_ENTRY_NOTE = (
    "An entry is counted when the body centre (tail excluded) has moved at least the entry depth "
    "past the edge of the zone it is leaving. The default depth of 2 cm approximates the "
    "'all four paws in the arm' rule of Walf & Frye, because a mouse's hind paws are about that far "
    "behind its body centre. The zone the animal is placed in is not an entry."
)


def elevated_plus_maze() -> AssayDefinition:
    """Elevated plus maze, 5 minutes from the trial start."""
    return AssayDefinition(
        id="elevated_plus_maze",
        name="Elevated plus maze",
        version=1,
        arena_kind="plus_maze",
        duration_s=300.0,
        zone_rule=ZoneRule(point="body_centre", entry_depth_cm=2.0, min_visit_s=0.0, max_gap_s=0.5),
        motion_rule=MotionRule(),
        measures=[
            MeasureSpec("open_time", "Time in open arms", "time_in", "s",
                        "Seconds spent in either open arm during the analysis window.", ("open",), citation=_WF),
            MeasureSpec("closed_time", "Time in closed arms", "time_in", "s",
                        "Seconds spent in either closed arm during the analysis window.", ("closed",), citation=_WF),
            MeasureSpec("centre_time", "Time in the centre", "time_in", "s",
                        "Seconds spent in the centre square. Reported separately so that it is clear "
                        "where time outside the arms went.", ("centre",)),
            MeasureSpec("unknown_time", "Time not accounted for", "time_unknown", "s",
                        "Seconds in the window when the animal was not found for longer than the "
                        "allowed gap. This time is not assigned to any zone."),
            MeasureSpec("open_entries", "Open-arm entries", "entries", "count",
                        "Number of entries into an open arm. " + _ENTRY_NOTE, ("open",), citation=_WF),
            MeasureSpec("closed_entries", "Closed-arm entries", "entries", "count",
                        "Number of entries into a closed arm. " + _ENTRY_NOTE, ("closed",), citation=_WF),
            MeasureSpec("total_entries", "Total arm entries", "formula", "count",
                        "Open-arm entries plus closed-arm entries; often used as an index of activity.",
                        expression="open_entries + closed_entries", citation=_PELLOW),
            MeasureSpec("open_time_pct_of_arms", "Open-arm time (% of arm time)", "formula", "%",
                        "100 x open-arm time / (open-arm time + closed-arm time). Time in the centre "
                        "is left out of the denominator.",
                        expression="100 * open_time / (open_time + closed_time)", citation=_PELLOW),
            MeasureSpec("open_time_pct_of_test", "Open-arm time (% of test)", "formula", "%",
                        "100 x open-arm time / length of the analysis window. Time in the centre is "
                        "part of the denominator.",
                        expression="100 * open_time / window_duration"),
            MeasureSpec("open_entries_pct", "Open-arm entries (% of arm entries)", "formula", "%",
                        "100 x open-arm entries / (open-arm entries + closed-arm entries).",
                        expression="100 * open_entries / (open_entries + closed_entries)", citation=_PELLOW),
            MeasureSpec("latency_open", "Latency to first open-arm entry", "latency", "s",
                        "Seconds from the start of the window to the first open-arm entry. Empty if "
                        "the animal never entered an open arm.", ("open",)),
            MeasureSpec("distance_total", "Distance travelled", "distance", "cm",
                        "Path length of the body centre over the window, after smoothing over 0.2 s "
                        "and ignoring movements smaller than 0.5 cm, so that tracking jitter is not "
                        "counted as walking."),
            MeasureSpec("distance_open", "Distance in open arms", "distance", "cm",
                        "Path length, as above, while in an open arm.", ("open",)),
            MeasureSpec("distance_closed", "Distance in closed arms", "distance", "cm",
                        "Path length, as above, while in a closed arm.", ("closed",)),
            MeasureSpec("mean_speed", "Mean speed", "speed", "cm/s",
                        "Distance travelled divided by the time the animal's position was known."),
        ],
        notes="Head dips and stretch-attend postures are not scored in this version.",
    )


BUILT_IN = {"elevated_plus_maze": elevated_plus_maze}
