"""Built-in assay definitions. Sources and alternatives: docs/research/assay-conventions.md."""

from __future__ import annotations

from .engine import AssayDefinition, MeasureSpec
from .immobility import ImmobilityRule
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


_ANYMAZE_Y = ("ANY-maze guide 'Automatically scoring spontaneous alternations in the Y-maze test' "
              "(any-maze.com); the same formula is used by SimBA's spontaneous alternation calculator")
_PJ = "Prieur & Jadavji 2019, Bio-protocol 9:e3162, doi:10.21769/BioProtoc.3162"

_Y_ENTRY_NOTE = (
    "An arm entry is counted according to the entry rule stored with the result (by default, when "
    "at least 85% of the body outline, tail excluded, is in the arm; alternatively when the body "
    "centre is a set depth past the edge of the zone it is leaving), so an animal that only leans "
    "into an arm, or sits on the line, makes no entry. Leaving an arm for the centre and going back into the same "
    "arm is an entry (a same-arm return). The arm the animal is in when the test starts is not an "
    "entry unless the measure says so."
)
_FEW_ENTRIES = ("The alternation percentage then rests on very few triplets. Published protocols give "
                "no agreed minimum; decide in advance how such animals are treated.")


def y_maze_alternation() -> AssayDefinition:
    """Y-maze spontaneous alternation, 8 minutes from the trial start."""
    arms = ("arms",)
    measures = [
        MeasureSpec("arm_entries", "Arm entries", "sequence_length", "count",
                    "Number of entries into any arm during the analysis window. " + _Y_ENTRY_NOTE, arms,
                    warn_below=8, warn_text=_FEW_ENTRIES),
        MeasureSpec("alternations", "Alternations", "alternations", "count",
                    "Number of times three consecutive arm entries were into three different arms, "
                    "counted over overlapping sets of three (A B C A has two).", arms, citation=_ANYMAZE_Y),
        MeasureSpec("alternation_pct", "Spontaneous alternation (%)", "alternation_pct", "%",
                    "100 x alternations / (arm entries - 2). The denominator is the number of sets of "
                    "three consecutive entries, the most alternations there could have been. Not "
                    "defined with fewer than three entries.", arms, citation=_ANYMAZE_Y),
        MeasureSpec("same_arm_returns", "Same-arm returns", "same_returns", "count",
                    "Entries into the arm the animal had just left (A A).", arms),
        MeasureSpec("alternate_arm_returns", "Alternate-arm returns", "alternate_returns", "count",
                    "Entries into the arm visited before the last one (A B A).", arms),
        MeasureSpec("arm_sequence", "Order of arm entries", "sequence", "",
                    "The arms in the order they were entered during the analysis window.", arms),
        MeasureSpec("start_arm", "Arm at the start", "start_zone", "",
                    "The arm the animal was in when the analysis window opened; empty if it was in "
                    "the centre.", arms),
        MeasureSpec("alternation_pct_per_entry", "Alternation (% of all entries)", "alternation_pct", "%",
                    "100 x alternations / arm entries, the formula as written by Prieur & Jadavji. It "
                    "is always lower than the usual percentage, by more the fewer entries there are. Not "
                    "defined with fewer than three entries.",
                    arms, citation=_PJ, options=("per_entry",)),
        MeasureSpec("arm_entries_without_returns", "Arm entries, same-arm returns not counted",
                    "sequence_length", "count",
                    "Arm entries when going back into the arm just left is not counted as an entry.",
                    arms, options=("no_repeats",)),
        MeasureSpec("alternation_pct_without_returns", "Alternation, same-arm returns not counted (%)",
                    "alternation_pct", "%",
                    "100 x alternations / (arm entries - 2), with same-arm returns left out of the "
                    "order of entries, as some laboratories score it.", arms, options=("no_repeats",)),
        MeasureSpec("arm_entries_with_start", "Arm entries, start arm counted", "sequence_length", "count",
                    "Arm entries when the arm the animal starts in is counted as its first entry.",
                    arms, options=("with_start",)),
        MeasureSpec("alternation_pct_with_start", "Alternation, start arm counted (%)", "alternation_pct", "%",
                    "100 x alternations / (arm entries - 2), with the arm the animal starts in counted "
                    "as its first entry.", arms, options=("with_start",)),
    ]
    for k in ("a", "b", "c"):
        measures.append(MeasureSpec(f"arm_{k}_entries", f"Entries into arm {k.upper()}", "entries", "count",
                                    f"Number of entries into arm {k.upper()}. " + _Y_ENTRY_NOTE, (f"arm_{k}",)))
    for k in ("a", "b", "c"):
        measures.append(MeasureSpec(f"arm_{k}_time", f"Time in arm {k.upper()}", "time_in", "s",
                                    f"Seconds spent in arm {k.upper()} during the analysis window.",
                                    (f"arm_{k}",)))
    measures += [
        MeasureSpec("centre_time", "Time in the centre", "time_in", "s",
                    "Seconds spent in the triangle where the three arms meet.", ("centre",)),
        MeasureSpec("unknown_time", "Time not accounted for", "time_unknown", "s",
                    "Seconds in the window when the animal was not found for longer than the "
                    "allowed gap. This time is not assigned to any zone."),
        MeasureSpec("distance_total", "Distance travelled", "distance", "cm",
                    "Path length of the body centre over the window, after smoothing over 0.2 s "
                    "and ignoring movements smaller than 0.5 cm, so that tracking jitter is not "
                    "counted as walking."),
        MeasureSpec("mean_speed", "Mean speed", "speed", "cm/s",
                    "Distance travelled divided by the time the animal's position was known."),
    ]
    return AssayDefinition(
        id="y_maze_alternation",
        name="Y-maze, spontaneous alternation",
        version=2,
        arena_kind="y_maze",
        duration_s=480.0,
        # An arm is entered once 85% of the body outline is in it (ANY-maze's Y-maze example; a
        # stand-in for "all four paws in the arm"). Version 1 used the body centre 2 cm in.
        zone_rule=ZoneRule(point="body_share", body_share=0.85, entry_depth_cm=0.0, min_visit_s=0.0,
                           max_gap_s=0.5),
        motion_rule=MotionRule(),
        measures=measures,
        notes="An arm entry is counted when at least 85% of the body outline (tail excluded) is in "
              "the arm, the convention of ANY-maze's Y-maze guide and a stand-in for all four paws. "
              "Alternation is reported under four conventions because published protocols differ: "
              "the usual one, per entry, without same-arm returns, and with the start arm counted.",
    )


CAN_2012 = ("Can A, Dao DT, Terrillion CE, Piantadosi SC, Bhat S, Gould TD (2012). The tail suspension test. "
            "J Vis Exp 59:e3769. doi:10.3791/3769")


def tail_suspension() -> AssayDefinition:
    """Tail suspension: each mouse hangs by its tail in its own compartment; the whole 6 minutes
    from when it is hung are scored (Can et al. 2012)."""
    rule = ("Immobile: less than the threshold share of the body changes per second, averaged over "
            "1 s; immobile stretches shorter than 1 s count as movement. A passive pendulum swing "
            "counts as movement here, although scorers by hand do not count it.")
    measures = [
        MeasureSpec("immobile_time", "Time immobile", "immobile_time", "s",
                    "Seconds the animal hung immobile during the window. " + rule, citation=CAN_2012),
        MeasureSpec("immobile_pct", "Time immobile, % of the window", "formula", "%",
                    "Time immobile as a share of the analysis window.",
                    expression="100 * immobile_time / window_duration", citation=CAN_2012),
        MeasureSpec("immobile_latency", "Latency to the first immobility", "immobile_latency", "s",
                    "Seconds from the start of the window to the first immobile stretch.", citation=CAN_2012),
        MeasureSpec("immobile_longest", "Longest immobile stretch", "immobile_longest", "s",
                    "The longest uninterrupted immobile stretch within the window."),
        MeasureSpec("immobile_bouts", "Immobile stretches", "immobile_bouts", "count",
                    "How many separate immobile stretches began in (or were going on at the start of) "
                    "the window."),
        MeasureSpec("mobile_time", "Time moving", "mobile_time", "s",
                    "Seconds the animal was found and not immobile."),
        MeasureSpec("unknown_time", "Time not accounted for", "time_unknown", "s",
                    "Seconds in the window when the animal was not found for longer than the allowed "
                    "gap (for example hidden by the experimenter's hand)."),
    ]
    return AssayDefinition(
        id="tail_suspension",
        name="Tail suspension",
        version=1,
        arena_kind="compartments",
        duration_s=360.0,
        zone_rule=ZoneRule(point="body_centre", entry_depth_cm=0.0, min_visit_s=0.0, max_gap_s=0.5),
        motion_rule=MotionRule(),
        measures=measures,
        immobility_rule=ImmobilityRule(),
        notes="One animal per compartment; the window of each starts when its mouse has been hung "
              "(present for 5 s without a break). The immobility threshold must be checked against "
              "a person's scoring on each set-up.",
    )


BUILT_IN = {"elevated_plus_maze": elevated_plus_maze, "y_maze_alternation": y_maze_alternation,
            "tail_suspension": tail_suspension}
