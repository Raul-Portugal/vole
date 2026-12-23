"""Built-in assay definitions. Sources and alternatives: docs/research/assay-conventions.md."""

from __future__ import annotations

import math

from .engine import NOSE_ONLY, AssayDefinition, MeasureSpec
from .exploration import ExplorationRule
from .immobility import ImmobilityRule
from .kinematics import MotionRule
from .social import DEEPOF_2023, FILE_SETH_2003, MARS_2021, SocialRule
from .zones import ZoneRule

_WF = "Walf & Frye 2007, Nat Protoc 2:322, doi:10.1038/nprot.2007.44"
_PELLOW = "Pellow et al. 1985, J Neurosci Methods 14:149"

_ENTRY_NOTE = (
    "An entry is counted when the body centre (tail excluded) has moved at least the entry depth "
    "past the edge of the zone it is leaving. The default depth of 2 cm approximates the "
    "'all four paws in the arm' rule of Walf & Frye, because a mouse's hind paws are about that far "
    "behind its body centre. The zone the animal is placed in is not an entry. Time in a zone follows "
    "the same rule: the animal counts as in the zone it came from until it has entered the next one, "
    "so times differ by a few seconds from times computed from the body centre's position alone."
)


def elevated_plus_maze() -> AssayDefinition:
    """Elevated plus maze, 5 minutes from the trial start."""
    return AssayDefinition(
        id="elevated_plus_maze",
        name="Elevated plus maze",
        version=2,  # 2: the centre counted with the body centre on it, no entry rule, added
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
            MeasureSpec("centre_time_on", "Time with the body centre on the centre square", "time_on", "s",
                        'Seconds with the body centre on the centre square, frame by frame, with no entry rule: an animal half out of an arm and half on the square counts here, not in the arm. The convention of software that counts only frames where the animal was found (short gaps are not bridged, unlike the zone times). An alternative convention, not checked against a person; compare it only with results made the same way.', ("centre",)),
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
        MeasureSpec("centre_time_on", "Time with the body centre on the centre triangle", "time_on", "s",
                    'Seconds with the body centre on the triangle where the arms meet, frame by frame, with no entry rule: an animal half out of an arm and half on the triangle counts here, not in the arm. The convention of software that counts only frames where the animal was found (short gaps are not bridged, unlike the zone times). An alternative convention, not checked against a person; compare it only with results made the same way.', ("centre",)),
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
        version=4,  # 4: positions without an outline (put right by hand, imported) judged by a stand-in body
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


TST_THRESHOLD = 0.30  # flow_residual: chosen on iMOSS's 16 mice against a person (held out by video 0.30-0.32)


def tail_suspension() -> AssayDefinition:
    """Tail suspension: each mouse hangs by its tail in its own compartment; the whole 6 minutes
    from when it is hung are scored (Can et al. 2012)."""
    rule = ("Immobile: the body moves less than the threshold per second once its swing as a whole is taken "
            "out (optical flow inside the mouse minus its best rigid move, in body sizes, frames about 1/30 s "
            "apart), averaged over 1 s; immobile stretches shorter than 1 s count as movement. A passive "
            "pendulum swing therefore counts as immobile, as scorers by hand count it. The threshold (0.30) "
            "was chosen on another laboratory's videos against a person (iMOSS, 16 mice).")
    measures = [
        MeasureSpec("immobile_time", "Time immobile", "immobile_time", "s",
                    "Seconds the animal hung immobile during the window. " + rule, citation=CAN_2012),
        MeasureSpec("immobile_pct", "Time immobile, % of the window", "formula", "%",
                    "Time immobile as a share of the analysis window.",
                    expression="100 * immobile_time / window_duration", citation=CAN_2012),
        MeasureSpec("immobile_time_last4", "Time immobile, last 4 minutes", "immobile_time", "s",
                    "Seconds the animal was immobile from 2 minutes after the window opens to its end (minutes 2-6 of a "
                    "6-minute test), the part many labs score.", citation=CAN_2012, from_s=120.0),
        MeasureSpec("immobile_pct_last4", "Time immobile, % of the last 4 minutes", "formula", "%",
                    "Time immobile in the last 4 minutes as a share of that part of the window.",
                    expression="100 * immobile_time_last4 / window_duration_from_120", citation=CAN_2012),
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
        MeasureSpec("shortened_time", "Time shortened (possible tail climbing)", "shortened_time", "s",
                    "Seconds in the window the body was under half its usual height for more than 2 s at a time: "
                    "a mouse that has climbed its tail (or curls up and stays so). Such a mouse holding on reads "
                    "as immobile; labs usually leave mice that climb out, or prevent it with a tube over the "
                    "tail. Over 10 s gives a warning. Empty for videos analysed before this measure existed."),
    ]
    return AssayDefinition(
        id="tail_suspension",
        name="Tail suspension",
        version=5,  # 2: the last 4 minutes added; 3: frames about 1/30 s apart, repeated frames left out;
        # 4: movement inside the mouse with its swing taken out (flow_residual), threshold 0.30;
        # 5: each mouse's window starts when a hand or shelf lets it go; time shortened (climbing) reported
        arena_kind="compartments",
        duration_s=360.0,
        zone_rule=ZoneRule(point="body_centre", entry_depth_cm=0.0, min_visit_s=0.0, max_gap_s=0.5),
        motion_rule=MotionRule(),
        measures=measures,
        immobility_rule=ImmobilityRule(signal="flow_residual", threshold=TST_THRESHOLD),
        notes="One animal per compartment; the window of each starts when its mouse has been hung "
              "(present for 5 s without a break). The immobility threshold must be checked against "
              "a person's scoring on each set-up.",
    )


FST_THRESHOLD = 0.225  # flow_residual; chosen on the 10 Sturman et al. (2020) videos against four people's floating
# labels (the same with each video held out); version 2 used the outline at 1.75


def forced_swim() -> AssayDefinition:
    """Forced swim, filmed from above: one mouse per cylinder (one compartment each); the whole
    6 minutes from when the mouse is in the water are scored, as by the four scorers of Sturman
    et al. (2020). Many labs score only the last 4 minutes: exported as well."""
    rule = ("Immobile (floating): the body moves less than the threshold per second once its drift as a whole is "
            "taken out (optical flow inside the mouse minus its best rigid move, in body sizes, frames about "
            "1/30 s apart), averaged over 1 s; stretches shorter than 1 s count as movement. The threshold "
            "(0.225) was chosen on 10 videos against four people's floating labels (Sturman et al. 2020); "
            "another set-up may need its own.")
    measures = [
        MeasureSpec("immobile_time", "Time floating", "immobile_time", "s",
                    "Seconds the animal floated (was immobile) during the window. " + rule, citation=STURMAN_2020),
        MeasureSpec("immobile_pct", "Time floating, % of the window", "formula", "%",
                    "Time floating as a share of the analysis window.",
                    expression="100 * immobile_time / window_duration"),
        MeasureSpec("immobile_time_last4", "Time floating, last 4 minutes", "immobile_time", "s",
                    "Seconds the animal floated from 2 minutes after the window opens to its end (minutes 2-6 of a "
                    "6-minute test), the part many labs score.", citation=STURMAN_2020, from_s=120.0),
        MeasureSpec("immobile_pct_last4", "Time floating, % of the last 4 minutes", "formula", "%",
                    "Time floating in the last 4 minutes as a share of that part of the window.",
                    expression="100 * immobile_time_last4 / window_duration_from_120", citation=STURMAN_2020),
        MeasureSpec("immobile_latency", "Latency to the first floating", "immobile_latency", "s",
                    "Seconds from the start of the window to the first floating stretch."),
        MeasureSpec("immobile_longest", "Longest floating stretch", "immobile_longest", "s",
                    "The longest uninterrupted floating stretch within the window."),
        MeasureSpec("immobile_bouts", "Floating stretches", "immobile_bouts", "count",
                    "How many separate floating stretches began in (or were going on at the start of) the window."),
        MeasureSpec("mobile_time", "Time swimming or struggling", "mobile_time", "s",
                    "Seconds the animal was found and not floating."),
        MeasureSpec("unknown_time", "Time not accounted for", "time_unknown", "s",
                    "Seconds in the window when the animal was not found for longer than the allowed gap."),
    ]
    return AssayDefinition(
        id="forced_swim",
        name="Forced swim",
        version=3,  # 2: the last 4 minutes added; 3: movement inside the mouse with its drift taken out
        # (flow_residual), threshold 0.225
        arena_kind="compartments",
        duration_s=360.0,
        zone_rule=ZoneRule(point="body_centre", entry_depth_cm=0.0, min_visit_s=0.0, max_gap_s=0.5),
        motion_rule=MotionRule(),
        measures=measures,
        immobility_rule=ImmobilityRule(signal="flow_residual", threshold=FST_THRESHOLD),
        notes="One animal per cylinder, filmed from above; the window starts when the mouse is in the water "
              "(present for 5 s without a break). Checked against people on one set-up only.",
    )


ANAGNOSTARAS_2010 = ("Anagnostaras SG, Wood SC, Shuman T, Cai DJ, LeDuc AD, Zurn KR, Zurn JB, Sage JR, Herrera GM "
                     "(2010). Automated assessment of Pavlovian conditioned freezing and shock reactivity in mice "
                     "using the Video Freeze system. Front Behav Neurosci 4:158. doi:10.3389/fnbeh.2010.00158")
FREEZING_THRESHOLD = 0.9  # on frames 0.2 s apart; between the best of BehaviorDEPOT's two scored videos (0.8, 0.95)
FREEZING_CHECK = ("The threshold was " + "checked on two videos of another laboratory, each scored frame by frame by one person (BehaviorDEPOT's demo videos, Gabriel et al. 2022): with the threshold chosen on the other video, Vole agreed with the person on 88% and 85% of seconds (kappa 0.67 and 0.65 on frames) and was 10 s over and 9 s under the person's 27 s and 45 s of freezing" + ". Two videos and one person: check it on your own set-up.")


def freezing(duration_s: float = 300.0) -> AssayDefinition:
    """Freezing in a fear-conditioning test: one mouse per chamber (a compartment each), the whole
    window and each minute of it. Freezing is the absence of all movement but breathing; the rule
    is the immobility rule with a low threshold and stretches of at least 1 s (Video Freeze: below
    its threshold for 30 frames at 30 per second, Anagnostaras et al. 2010). Movement is measured
    between frames 0.2 s apart (the compartment tracker's ``changed_share_lagged``), so the threshold
    does not depend on the frame rate; it was checked against one person's scoring on two videos
    (``eval/results/bd_freezing/``)."""
    rule = ("Freezing: less than the threshold share of the body outline changes per second (comparing frames "
            "0.2 s apart), averaged over 1 s, for at least 1 s (Anagnostaras et al. 2010 use 1 s too). "
            + FREEZING_CHECK)
    measures = [
        MeasureSpec("freezing_time", "Time freezing", "immobile_time", "s",
                    "Seconds the animal froze during the window. " + rule, citation=ANAGNOSTARAS_2010),
        MeasureSpec("freezing_pct", "Freezing, % of the window", "formula", "%",
                    "Time freezing as a share of the analysis window, the usual way freezing is reported.",
                    expression="100 * freezing_time / window_duration", citation=ANAGNOSTARAS_2010),
        MeasureSpec("freezing_latency", "Latency to the first freezing", "immobile_latency", "s",
                    "Seconds from the start of the window to the first freezing stretch."),
        MeasureSpec("freezing_bouts", "Freezing stretches", "immobile_bouts", "count",
                    "How many separate freezing stretches began in (or were going on at the start of) the window."),
        MeasureSpec("freezing_longest", "Longest freezing stretch", "immobile_longest", "s",
                    "The longest uninterrupted freezing stretch within the window."),
    ]
    minutes = max(1, int(math.ceil(duration_s / 60.0 - 1e-9)))
    for k in range(minutes):
        a, b = 60.0 * k, min(60.0 * (k + 1), duration_s)
        measures.append(MeasureSpec(
            f"freezing_min_{k + 1}", f"Freezing, minute {k + 1}", "immobile_time", "s",
            f"Seconds freezing from {a:g} to {b:g} s after the window opens.", from_s=a, to_s=b))
        measures.append(MeasureSpec(
            f"freezing_pct_min_{k + 1}", f"Freezing, minute {k + 1}, %", "formula", "%",
            f"Time freezing in minute {k + 1} as a share of that minute (tones and shocks are usually given at "
            "set minutes: read the minutes that hold them).",
            expression=f"100 * freezing_min_{k + 1} / window_duration_from_{a:g}_to_{b:g}"))
    measures.append(MeasureSpec("unknown_time", "Time not accounted for", "time_unknown", "s",
                                "Seconds in the window when the animal was not found for longer than the allowed gap."))
    return AssayDefinition(
        id="freezing",
        name="Freezing (fear conditioning)",
        version=2,  # 2: frames 0.2 s apart, threshold 0.9 (was consecutive frames, 0.5)
        arena_kind="compartments",
        duration_s=float(duration_s),
        zone_rule=ZoneRule(point="body_centre", entry_depth_cm=0.0, min_visit_s=0.0, max_gap_s=0.5),
        motion_rule=MotionRule(),
        measures=measures,
        immobility_rule=ImmobilityRule(threshold=FREEZING_THRESHOLD, signal="changed_share_lagged", min_bout_s=1.0),
        notes="One animal per chamber; the window starts when the mouse is in the chamber (present for 5 s "
              "without a break), which is usually the start of the test. Freezing per minute is given for "
              "every minute of the window (for the first 30 minutes when the whole video is measured). The "
              "threshold was checked on two videos of one other laboratory: check it against your own scoring.",
    )


_DISTANCE_DEF = ("Path length of the body centre over the window, after smoothing over 0.2 s and ignoring "
                 "movements smaller than 0.5 cm, so that tracking jitter is not counted as walking.")
_UNKNOWN_DEF = ("Seconds in the window when the animal was not found for longer than the allowed gap. This "
                "time is not assigned to any zone.")
_SPEED_DEF = "Distance travelled divided by the time the animal's position was known."

SEIBENHENER_2015 = ("Seibenhener ML, Wooten MC (2015). Use of the open field maze to measure locomotor and "
                    "anxiety-like behavior in mice. J Vis Exp 96:e52434. doi:10.3791/52434")
PRUT_2003 = ("Prut L, Belzung C (2003). The open field as a paradigm to measure the effects of drugs on "
             "anxiety-like behaviors: a review. Eur J Pharmacol 463:3-33")
STURMAN_2020 = ("Sturman O et al. (2020). Deep learning-based behavioral analysis reaches human accuracy and "
                "is capable of outperforming commercial solutions. Neuropsychopharmacology 45:1942-1952. "
                "doi:10.1038/s41386-020-0776-y")
SHEPHERD_1994 = ("Shepherd JK, Grewal SS, Fletcher A, Bill DJ, Dourish CT (1994). Behavioural and "
                 "pharmacological characterisation of the elevated 'zero-maze' as an animal model of anxiety. "
                 "Psychopharmacology 116:56-64")
BOURIN_2003 = "Bourin M, Hascoet M (2003). The mouse light/dark box test. Eur J Pharmacol 463:55-65"

_OF_ENTRY_NOTE = (
    "An entry is counted when the body centre (tail excluded) has moved at least 2 cm past the edge of "
    "the zone it is leaving, so an animal walking along the edge of the centre makes no entries. The "
    "zone the animal is in when the window opens is not an entry."
)


def open_field() -> AssayDefinition:
    """Open field, 10 minutes from the trial start; the centre is the middle square holding the
    share of the floor area stored with the arena (half by default)."""
    centre, wall = ("centre",), ("wall",)
    centre_note = ("The centre is the square in the middle of the floor holding the share of the floor area "
                   "stored with the arena (by default one half, the convention of the TSE system used by "
                   "Sturman et al. 2020; a quarter is also common, so compare only results made with the "
                   "same centre).")
    return AssayDefinition(
        id="open_field",
        name="Open field",
        version=1,
        arena_kind="open_field",
        duration_s=600.0,
        zone_rule=ZoneRule(point="body_centre", entry_depth_cm=2.0, min_visit_s=0.0, max_gap_s=0.5),
        motion_rule=MotionRule(),
        measures=[
            MeasureSpec("distance_total", "Distance travelled", "distance", "cm", _DISTANCE_DEF,
                        citation=SEIBENHENER_2015),
            MeasureSpec("mean_speed", "Mean speed", "speed", "cm/s", _SPEED_DEF),
            MeasureSpec("centre_time", "Time in the centre", "time_in", "s",
                        "Seconds spent in the centre during the window. " + centre_note, centre,
                        citation=STURMAN_2020),
            MeasureSpec("centre_time_pct", "Time in the centre (% of test)", "formula", "%",
                        "100 x time in the centre / length of the analysis window.",
                        expression="100 * centre_time / window_duration", citation=PRUT_2003),
            MeasureSpec("wall_time", "Time near the walls", "time_in", "s",
                        "Seconds spent on the floor outside the centre, the band along the walls.", wall),
            MeasureSpec("wall_time_pct", "Thigmotaxis, time (% of test)", "formula", "%",
                        "100 x time near the walls / length of the analysis window.",
                        expression="100 * wall_time / window_duration", citation=PRUT_2003),
            MeasureSpec("centre_entries", "Centre entries", "entries", "count",
                        "Number of entries into the centre. " + _OF_ENTRY_NOTE, centre, citation=SEIBENHENER_2015),
            MeasureSpec("latency_centre", "Latency to first centre entry", "latency", "s",
                        "Seconds from the start of the window to the first centre entry. Empty if the animal "
                        "never entered the centre (or started there and never left).", centre),
            MeasureSpec("distance_centre", "Distance in the centre", "distance", "cm",
                        "Path length, as for distance travelled, while in the centre.", centre),
            MeasureSpec("distance_wall", "Distance near the walls", "distance", "cm",
                        "Path length, as for distance travelled, while near the walls.", wall),
            MeasureSpec("distance_centre_pct", "Distance in the centre (% of distance)", "formula", "%",
                        "100 x distance in the centre / distance travelled.",
                        expression="100 * distance_centre / distance_total", citation=PRUT_2003),
            MeasureSpec("unknown_time", "Time not accounted for", "time_unknown", "s", _UNKNOWN_DEF),
        ],
        notes="Rearing and grooming are not scored in this version (they need a side view or pose mode). "
              "The size of the centre changes centre measures a great deal; it is stored with every result.",
    )


def zero_maze() -> AssayDefinition:
    """Elevated zero maze, 5 minutes from the trial start."""
    return AssayDefinition(
        id="zero_maze",
        name="Elevated zero maze",
        version=1,
        arena_kind="zero_maze",
        duration_s=300.0,
        zone_rule=ZoneRule(point="body_centre", entry_depth_cm=2.0, min_visit_s=0.0, max_gap_s=0.5),
        motion_rule=MotionRule(),
        measures=[
            MeasureSpec("open_time", "Time in open quarters", "time_in", "s",
                        "Seconds spent in either open quarter of the ring during the window.", ("open",),
                        citation=SHEPHERD_1994),
            MeasureSpec("closed_time", "Time in closed quarters", "time_in", "s",
                        "Seconds spent in either closed quarter during the window.", ("closed",),
                        citation=SHEPHERD_1994),
            MeasureSpec("open_time_pct", "Open time (% of test)", "formula", "%",
                        "100 x time in open quarters / length of the analysis window. The zero maze has no "
                        "centre, so the whole test is the denominator.",
                        expression="100 * open_time / window_duration", citation=SHEPHERD_1994),
            MeasureSpec("open_entries", "Open-quarter entries", "entries", "count",
                        "Number of entries into an open quarter. An entry is counted when the body centre "
                        "(tail excluded) has moved at least 2 cm past the boundary, a stand-in for all four "
                        "paws. The quarter the animal is placed in is not an entry.", ("open",),
                        citation=SHEPHERD_1994),
            MeasureSpec("closed_entries", "Closed-quarter entries", "entries", "count",
                        "Number of entries into a closed quarter, counted as for open quarters.", ("closed",)),
            MeasureSpec("latency_open", "Latency to first open-quarter entry", "latency", "s",
                        "Seconds from the start of the window to the first entry into an open quarter. Empty "
                        "if the animal never entered one (or started there and never left).", ("open",)),
            MeasureSpec("distance_total", "Distance travelled", "distance", "cm", _DISTANCE_DEF),
            MeasureSpec("distance_open", "Distance in open quarters", "distance", "cm",
                        "Path length, as for distance travelled, while in an open quarter.", ("open",)),
            MeasureSpec("mean_speed", "Mean speed", "speed", "cm/s", _SPEED_DEF),
            MeasureSpec("unknown_time", "Time not accounted for", "time_unknown", "s", _UNKNOWN_DEF),
        ],
        notes="Head dips and stretch-attend postures are not scored in this version.",
    )


def light_dark_box() -> AssayDefinition:
    """Light/dark box, 5 minutes from the trial start (Bourin & Hascoet 2003)."""
    hidden = ("If the dark compartment is covered, the animal cannot be seen there; time out of sight is "
              "counted as time in the dark only when the animal disappeared and reappeared within 3 cm of "
              "the dark compartment (or the video ended while it was out of sight). Other time out of sight "
              "is reported as not accounted for.")
    return AssayDefinition(
        id="light_dark_box",
        name="Light/dark box",
        version=1,
        arena_kind="light_dark",
        duration_s=300.0,
        zone_rule=ZoneRule(point="body_centre", entry_depth_cm=2.0, min_visit_s=0.0, max_gap_s=0.5,
                           hidden_zone="dark", hidden_door_cm=3.0),
        motion_rule=MotionRule(),
        measures=[
            MeasureSpec("light_time", "Time in the light", "time_in", "s",
                        "Seconds spent in the light compartment during the window.", ("light",),
                        citation=BOURIN_2003),
            MeasureSpec("dark_time", "Time in the dark", "time_in", "s",
                        "Seconds spent in the dark compartment during the window. " + hidden, ("dark",),
                        citation=BOURIN_2003),
            MeasureSpec("light_time_pct", "Time in the light (% of test)", "formula", "%",
                        "100 x time in the light / length of the analysis window.",
                        expression="100 * light_time / window_duration", citation=BOURIN_2003),
            MeasureSpec("dark_entries", "Entries into the dark", "entries", "count",
                        "Number of entries into the dark compartment: the body centre 2 cm past the doorway, "
                        "or out of sight beside it as described for time in the dark.", ("dark",)),
            MeasureSpec("light_entries", "Entries into the light", "entries", "count",
                        "Number of entries into the light compartment, counted the same way. The compartment "
                        "the animal is placed in is not an entry.", ("light",)),
            MeasureSpec("transitions", "Transitions", "formula", "count",
                        "Entries into the dark plus entries into the light: every crossing between the two "
                        "compartments.", expression="dark_entries + light_entries", citation=BOURIN_2003),
            MeasureSpec("latency_dark", "Latency to first dark entry", "latency", "s",
                        "Seconds from the start of the window to the first entry into the dark. Empty if the "
                        "animal never went into the dark (or started there and never left).", ("dark",),
                        citation=BOURIN_2003),
            MeasureSpec("distance_light", "Distance in the light", "distance", "cm",
                        "Path length, as for distance travelled, while in the light compartment. Distance in "
                        "a covered dark compartment cannot be measured.", ("light",)),
            MeasureSpec("unknown_time", "Time not accounted for", "time_unknown", "s", _UNKNOWN_DEF),
        ],
        notes="Animals are usually placed in the light compartment. With a covered dark compartment the "
              "time in the dark rests on where the animal vanished and reappeared, not on a position.",
    )


VORHEES_2006 = ("Vorhees CV, Williams MT (2006). Morris water maze: procedures for assessing spatial and "
                "related forms of learning and memory. Nat Protoc 1:848-858. doi:10.1038/nprot.2006.116")
MAEI_2009 = ("Maei HR, Zaslavsky K, Teixeira CM, Frankland PW (2009). What is the most sensitive measure of "
             "water maze probe test performance? Front Integr Neurosci 3:4. doi:10.3389/neuro.07.004.2009")
GALLAGHER_1993 = ("Gallagher M, Burwell R, Burchinal M (1993). Severity of spatial learning impairment in aging: "
                  "development of a learning index for performance in the Morris water maze. Behav Neurosci "
                  "107:618-626. doi:10.1037/0735-7044.107.4.618")
COOKE_2020 = ("Cooke MB, O'Leary TP, Harris P, Ma R, Brown RE, Snyder JS (2020). Pathfinder: open source "
              "software for analyzing spatial navigation search strategies. F1000Research 8:1521. "
              "doi:10.12688/f1000research.20352.2")


def water_maze() -> AssayDefinition:
    """Morris water maze, one trial per video (acquisition or probe): 60 s from when the mouse is
    in the water (the usual cap for mice, Vorhees & Williams 2006; set the window to 30 s for a
    short probe). The arena is :func:`vole.arena.water_maze`: quadrants centred on the platform,
    and layers for the platform, a zone around it and the band along the wall."""
    where = ("The body centre counts, with no entry depth: a 10 cm platform is crossed in a fraction of "
             "a second.")
    q = "a quarter of the pool centred on the platform (Maei et al. 2009)"
    return AssayDefinition(
        id="water_maze",
        name="Water maze",
        version=1,
        arena_kind="water_maze",
        duration_s=60.0,
        zone_rule=ZoneRule(point="body_centre", entry_depth_cm=0.0, min_visit_s=0.0, max_gap_s=0.5),
        motion_rule=MotionRule(),
        measures=[
            MeasureSpec("escape_latency", "Escape latency", "latency", "s",
                        "Seconds from the start of the window until the body centre first reached the platform's "
                        "area. A mouse that never reached it is given the length of the window (the trial's cap), "
                        "as is usual; the platform crossings (0) show which mice those are. In a probe trial "
                        "this is the latency to the first crossing of where the platform was. " + where,
                        ("platform",), options=("capped",), citation=VORHEES_2006),
            MeasureSpec("path_to_platform", "Path length to the platform", "path_to_entry", "cm",
                        "Distance swum from the start of the window until the platform was first reached (the "
                        "whole window if it never was). " + _DISTANCE_DEF, ("platform",), citation=VORHEES_2006),
            MeasureSpec("distance_total", "Distance swum", "distance", "cm", _DISTANCE_DEF, citation=VORHEES_2006),
            MeasureSpec("mean_speed", "Mean swim speed", "speed", "cm/s", _SPEED_DEF, citation=VORHEES_2006),
            MeasureSpec("mean_distance_platform", "Mean distance to the platform", "mean_distance", "cm",
                        "Average distance from the body centre to the platform's centre over the window "
                        "(time-weighted; Gallagher's proximity measure, the most sensitive probe measure in "
                        "Maei et al. 2009).", ("platform",), citation=MAEI_2009),
            MeasureSpec("cumulative_distance_platform", "Cumulative distance to the platform",
                        "cumulative_distance", "cm x s",
                        "Distance to the platform's centre added up over the window, each second counting once "
                        "(Gallagher's cumulative search error, without subtracting the ideal path).",
                        ("platform",), citation=GALLAGHER_1993),
            MeasureSpec("target_time", "Time in the target quadrant", "time_in", "s",
                        "Seconds in the target quadrant, " + q + ".", ("target",), citation=VORHEES_2006),
            MeasureSpec("target_pct", "Time in the target quadrant, % of the window", "formula", "%",
                        "Time in the target quadrant as a share of the window (25% is chance).",
                        expression="100 * target_time / window_duration", citation=VORHEES_2006),
            MeasureSpec("opposite_time", "Time in the opposite quadrant", "time_in", "s",
                        "Seconds in the quadrant opposite the target.", ("opposite",)),
            MeasureSpec("adjacent_time", "Time in the two adjacent quadrants", "time_in", "s",
                        "Seconds in the two quadrants beside the target, together.", ("adjacent",)),
            MeasureSpec("platform_crossings", "Platform crossings", "entries", "count",
                        "How often the body centre came into the platform's area from outside it during the "
                        "window. " + where, ("platform",), citation=VORHEES_2006),
            MeasureSpec("near_platform_time", "Time near the platform", "time_in", "s",
                        "Seconds with the body centre within the set distance of the platform's centre "
                        "(20 cm by default, the largest of Maei et al.'s zones).", ("near_platform",),
                        citation=MAEI_2009),
            MeasureSpec("wall_time", "Time along the wall", "time_in", "s",
                        "Seconds with the body centre within the set distance of the pool's edge (15 cm by "
                        "default, Pathfinder's), where a mouse that has not learned swims round the wall.",
                        ("wall_band",), citation=COOKE_2020),
            MeasureSpec("wall_pct", "Time along the wall, % of the window", "formula", "%",
                        "Time along the wall as a share of the window.",
                        expression="100 * wall_time / window_duration", citation=COOKE_2020),
            MeasureSpec("unknown_time", "Time not accounted for", "time_unknown", "s", _UNKNOWN_DEF),
        ],
        notes="One trial per video. Acquisition and probe use the same measures; in a probe the platform "
              "zone is where the platform was.",
    )


PITTS_2018 = ("Pitts MW (2018). Barnes maze procedure for spatial learning and memory in mice. Bio-protocol "
              "8:e2744. doi:10.21769/BioProtoc.2744")
_BARNES_POINT = ("The body centre counts (the nose is not tracked yet), so 'reached' is when the body centre "
                 "came within the set distance (5 cm by default) of the target hole's centre; a mouse poking "
                 "its nose into the hole is usually that close.")


_HOLE_NOSE = (" The nose comes from a pose model or imported points when there are any, else from the outline "
              "of the body.")


def barnes_maze() -> AssayDefinition:
    """Barnes maze, one trial per video: 3 minutes from when the mouse is let out of the start
    chamber (Pitts 2018; set 1 minute for the probe trial). Path measures; hole checks
    (errors, primary hole distance) come from nose visits once the holes are laid out (version 2); the
    search strategy is not classified yet. The arena is :func:`vole.arena.barnes_maze`."""
    return AssayDefinition(
        id="barnes_maze",
        name="Barnes maze",
        version=2,  # 2: errors and primary hole distance from nose visits to the holes
        arena_kind="barnes_maze",
        duration_s=180.0,
        zone_rule=ZoneRule(point="body_centre", entry_depth_cm=0.0, min_visit_s=0.0, max_gap_s=0.5,
                           hidden_zone="target_hole", hidden_door_cm=3.0),
        motion_rule=MotionRule(),
        measures=[
            MeasureSpec("primary_latency", "Primary latency (to reach the target hole)", "latency", "s",
                        "Seconds from the start of the window until the animal first reached the target hole "
                        "(Pitts 2018: the latency to locate the escape tunnel). A mouse that never reached it is "
                        "given the length of the window, the trial's cap. " + _BARNES_POINT,
                        ("target_hole",), options=("capped",), citation=PITTS_2018),
            MeasureSpec("total_latency", "Total latency (to enter the tunnel)", "escape_latency", "s",
                        "Seconds from the start of the window until the animal went out of sight at the target "
                        "hole (within 3 cm of its zone) and stayed out of sight for at least 5 s or until the "
                        "video ended: entering the escape tunnel (Pitts 2018: total latency). A mouse that "
                        "never entered is given the length of the window.", ("target_hole",),
                        options=("capped",), citation=PITTS_2018),
            MeasureSpec("primary_path", "Path length to the target hole", "path_to_entry", "cm",
                        "Distance walked from the start of the window until the target hole was first reached "
                        "(the whole window if it never was). " + _DISTANCE_DEF, ("target_hole",),
                        citation=PITTS_2018),
            MeasureSpec("distance_total", "Distance travelled", "distance", "cm", _DISTANCE_DEF, citation=PITTS_2018),
            MeasureSpec("mean_speed", "Mean speed", "speed", "cm/s", _SPEED_DEF, citation=PITTS_2018),
            MeasureSpec("mean_distance_target", "Mean distance to the target hole", "mean_distance", "cm",
                        "Average distance from the body centre to the target hole's centre over the window "
                        "while the animal was seen (time-weighted).", ("target_hole",)),
            MeasureSpec("target_hole_visits", "Visits to the target hole", "entries", "count",
                        "How often the body centre came within the set distance of the target hole from further "
                        "away. In a probe trial, the nearest the body centre gives to target hole checks. "
                        + _BARNES_POINT, ("target_hole",)),
            MeasureSpec("target_hole_time", "Time at the target hole", "time_in", "s",
                        "Seconds with the body centre within the set distance of the target hole, including "
                        "time out of sight in the tunnel.", ("target_hole",)),
            MeasureSpec("target_time", "Time in the target quadrant", "time_in", "s",
                        "Seconds in the quarter of the table centred on the target hole (probe trial).",
                        ("target",)),
            MeasureSpec("target_pct", "Time in the target quadrant, % of the window", "formula", "%",
                        "Time in the target quadrant as a share of the window (25% is chance).",
                        expression="100 * target_time / window_duration"),
            MeasureSpec("opposite_time", "Time in the opposite quadrant", "time_in", "s",
                        "Seconds in the quadrant opposite the target.", ("opposite",)),
            MeasureSpec("primary_errors", "Primary errors (holes checked before the target)", "primary_errors",
                        "count", "Nose visits to holes other than the target before the nose first reached the "
                        "target hole (Pitts 2018); all of the window's if it never did. A visit is the nose within "
                        "1 cm of a hole for at least 0.2 s; each visit counts, also to the same hole again. Empty "
                        "unless the table's holes are laid out on the Arena step." + _HOLE_NOSE,
                        ("all_holes",), citation=PITTS_2018),
            MeasureSpec("wrong_hole_visits", "Holes checked, other than the target", "wrong_hole_visits", "count",
                        "All nose visits to holes other than the target in the window, counted the same way."
                        + _HOLE_NOSE, ("all_holes",), citation=PITTS_2018),
            MeasureSpec("primary_hole_distance", "Primary hole distance", "primary_hole_distance", "holes",
                        "How many holes away from the target the first hole the nose checked was: 0 if it was the "
                        "target, at most half the number of holes (Pitts 2018). Empty if no hole was checked."
                        + _HOLE_NOSE, ("all_holes",), citation=PITTS_2018),
            MeasureSpec("unknown_time", "Time not accounted for", "time_unknown", "s",
                        _UNKNOWN_DEF + " Time in the escape tunnel is counted here as well (after the first "
                                       "0.5 s out of sight, which stays in the last quadrant), since the animal is in no "
                                       "quadrant then."),
        ],
        exploration_rule=ExplorationRule(distance_cm=1.0, max_inside_cm=10.0, min_bout_s=0.2, max_gap_s=0.1),
        notes="One trial per video. Errors (holes checked) need the holes laid out and the nose; the search "
              "strategy (spatial, serial, random) is not classified yet. Acquisition trials "
              "are capped at 3 minutes and the probe at 1 minute in Pitts (2018): set the window in the "
              "Assay step.",
    )


DISA_2021 = ("d'Isa R, Comi G, Leocani L (2021). Apparatus design and behavioural testing protocol for the "
             "evaluation of spatial working memory in mice through the spontaneous alternation T-maze. Sci Rep "
             "11:21177. doi:10.1038/s41598-021-00402-7")
DEACON_2006 = "Deacon RMJ, Rawlins JNP (2006). T-maze alternation in the rodent. Nat Protoc 1:7-12. doi:10.1038/nprot.2006.2"
T_MAZE_SHARE = 0.95
_T_ENTRY = ("An arm is entered when 95% of the body outline is in it: d'Isa et al. (2021) count a choice when all "
            "four paws and the whole tail are in the arm; the tail is not part of the outline Vole measures.")


def t_maze_alternation() -> AssayDefinition:
    """T-maze, spontaneous alternation. One trial per video (a sample or a choice run): the goal arm
    chosen and the latency to choose, 3 minutes from the trial start at most (d'Isa et al. 2021's
    limit for a choice run). Alternation over trials (each choice against the previous trial's) is
    worked out across one animal's videos (``vole.measures.trials``). For continuous alternation in
    one video, the order of goal-arm entries and the alternation within it are given too."""
    goals = ("arm_l", "arm_r")
    return AssayDefinition(
        id="t_maze_alternation",
        name="T-maze, spontaneous alternation",
        version=3,  # 3: positions without an outline judged by a stand-in body
        arena_kind="t_maze",
        duration_s=180.0,
        zone_rule=ZoneRule(point="body_share", body_share=T_MAZE_SHARE, min_visit_s=0.0, max_gap_s=0.5),
        motion_rule=MotionRule(),
        measures=[
            MeasureSpec("choice", "Arm chosen", "first_entry", "",
                        "The first goal arm entered: L or R, the animal's left or right as it comes up the start "
                        "arm (whatever way the maze is turned in the picture); empty if it entered neither. " + _T_ENTRY, goals, citation=DISA_2021),
            MeasureSpec("choice_latency", "Latency to choose", "latency", "s",
                        "Seconds from the start of the window to the first entry into a goal arm. Empty if "
                        "there was none (d'Isa et al. 2021 count such a trial as invalid).", goals,
                        citation=DISA_2021),
            MeasureSpec("left_time", "Time in the left arm", "time_in", "s",
                        "Seconds in the left goal arm (the animal's left coming up the start arm).", ("arm_l",)),
            MeasureSpec("right_time", "Time in the right arm", "time_in", "s",
                        "Seconds in the right goal arm.", ("arm_r",)),
            MeasureSpec("start_time", "Time in the start arm", "time_in", "s",
                        "Seconds in the start arm (stem).", ("start",)),
            MeasureSpec("centre_time", "Time at the junction", "time_in", "s",
                        "Seconds in the choice square where the arms meet.", ("centre",)),
            MeasureSpec("centre_time_on", "Time with the body centre on the junction", "time_on", "s",
                        'Seconds with the body centre on the choice square, frame by frame, with no entry rule: an animal half out of an arm and half on the junction counts here, not in the arm. The convention of software that counts only frames where the animal was found (short gaps are not bridged, unlike the zone times). An alternative convention, not checked against a person; compare it only with results made the same way.', ("centre",)),
            MeasureSpec("goal_entries", "Goal-arm entries", "sequence_length", "count",
                        "Entries into the two goal arms during the window. Going back to the junction and into "
                        "the same arm counts again. " + _T_ENTRY, goals),
            MeasureSpec("goal_sequence", "Order of goal-arm entries", "sequence", "",
                        "The goal arms in the order entered (L, R). For a protocol with several choices in one "
                        "video (continuous alternation).", goals),
            MeasureSpec("goal_alternations", "Alternations within the video", "alternations", "count",
                        "Pairs of consecutive goal-arm entries into different arms (continuous alternation).",
                        goals, citation=DEACON_2006),
            MeasureSpec("goal_alternation_pct", "Alternation within the video", "alternation_pct", "%",
                        "100 x alternations / (goal-arm entries - 1). Only for continuous alternation in one "
                        "video; for one trial per video see the trials table.", goals, citation=DEACON_2006),
            MeasureSpec("distance", "Distance travelled", "distance", "cm", _DISTANCE_DEF),
            MeasureSpec("unknown_time", "Time not accounted for", "time_unknown", "s", _UNKNOWN_DEF),
        ],
        notes="Usually one trial per video. Alternation across trials (sample run, then choice runs) is in "
              "t_maze_trials.csv: each animal's videos in file-name order (T2 before T10), a choice counted as "
              "an alternation when it differs from the previous trial's. Two scores: over the runs that could "
              "be compared, and only for sessions where every run has a choice (d'Isa et al. 2021, where a run "
              "over the time limit invalidates the session: alternations / 6 x 100 over six choice runs; 50% "
              "is chance). Their time limits, 60 s for the sample run and 180 s for a choice run, are applied in "
              "that table: a run over its limit has no choice. This video's own measures cover the length set.",
    )


CUNNINGHAM_2006 = ("Cunningham CL, Gremel CM, Groblewski PA (2006). Drug-induced conditioned place preference "
                   "and aversion in mice. Nat Protoc 1:1662-1670. doi:10.1038/nprot.2006.279")
_PAIRED_EMPTY = (" Empty until the drug-paired side of this animal is given on the Arena step (it is usually "
                 "counterbalanced, so it can differ between animals).")
_CPP_SIDE = ("Left and right are as seen in the picture. ")


def place_preference() -> AssayDefinition:
    """Conditioned place preference test session, 15 minutes from the trial start: time in each
    compartment, and once the drug-paired side of an animal is given, time on the paired and
    unpaired sides and their difference. Preference over a pre-test (post minus pre) needs two
    videos of the same animal and is left to the group table."""
    return AssayDefinition(
        id="place_preference",
        name="Conditioned place preference",
        version=1,
        arena_kind="place_preference",
        duration_s=900.0,
        zone_rule=ZoneRule(point="body_centre", entry_depth_cm=2.0, min_visit_s=0.0, max_gap_s=0.5),
        motion_rule=MotionRule(),
        measures=[
            MeasureSpec("paired_time", "Time on the drug-paired side", "time_in", "s",
                        "Seconds in the compartment paired with the drug during the window." + _PAIRED_EMPTY,
                        ("paired",), citation=CUNNINGHAM_2006),
            MeasureSpec("unpaired_time", "Time on the unpaired side", "time_in", "s",
                        "Seconds in the other side compartment (paired with saline or nothing) during the "
                        "window." + _PAIRED_EMPTY, ("unpaired",), citation=CUNNINGHAM_2006),
            MeasureSpec("paired_minus_unpaired", "Paired minus unpaired", "formula", "s",
                        "Time on the drug-paired side minus time on the unpaired side, in seconds: above zero "
                        "is a preference, below zero an aversion. Another common score, the test minus a "
                        "pre-test, needs two videos of the animal: subtract this video's 'Time on the "
                        "drug-paired side' from the pre-test's.",
                        expression="paired_time - unpaired_time", citation=CUNNINGHAM_2006),
            MeasureSpec("paired_pct", "Paired side (% of time on the two sides)", "formula", "%",
                        "100 x time on the drug-paired side / (time on the paired side + time on the unpaired "
                        "side). Time in the centre is left out, so 50% is no preference.",
                        expression="100 * paired_time / (paired_time + unpaired_time)"),
            MeasureSpec("left_time", "Time in the left compartment", "time_in", "s",
                        _CPP_SIDE + "Seconds in the left compartment during the window.", ("left",)),
            MeasureSpec("right_time", "Time in the right compartment", "time_in", "s",
                        _CPP_SIDE + "Seconds in the right compartment during the window.", ("right",)),
            MeasureSpec("centre_time", "Time in the centre", "time_in", "s",
                        "Seconds in the centre compartment between the two sides. Empty for a box with two "
                        "compartments and no centre.", ("neutral",)),
            MeasureSpec("left_entries", "Entries into the left compartment", "entries", "count",
                        "Number of entries into the left compartment: the body centre 2 cm past the doorway. "
                        "The compartment the animal is placed in is not an entry.", ("left",)),
            MeasureSpec("right_entries", "Entries into the right compartment", "entries", "count",
                        "Number of entries into the right compartment, counted the same way.", ("right",)),
            MeasureSpec("paired_entries", "Entries into the drug-paired side", "entries", "count",
                        "Number of entries into the drug-paired compartment, counted the same way."
                        + _PAIRED_EMPTY, ("paired",)),
            MeasureSpec("latency_paired", "Latency to the drug-paired side", "latency", "s",
                        "Seconds from the start of the window to the first entry into the drug-paired side. "
                        "Empty if the animal never went in (or started there and never left)." + _PAIRED_EMPTY,
                        ("paired",)),
            MeasureSpec("distance", "Distance travelled", "distance", "cm", _DISTANCE_DEF),
            MeasureSpec("unknown_time", "Time not accounted for", "time_unknown", "s", _UNKNOWN_DEF),
        ],
        notes="Test session of a place-conditioning study (drug-free, all compartments open). Cunningham et al. "
              "(2006) use 30-minute tests; 15 minutes is common too: set the length in the Assay step. Time in "
              "a doorway counts in the compartment last entered.",
    )


LUEPTOW_2017 = ("Lueptow LM (2017). Novel object recognition test for the investigation of learning and memory in "
                "mice. J Vis Exp 126:55718, doi:10.3791/55718")
LEGER_2013 = ("Leger M et al. (2013). Object recognition test in mice. Nat Protoc 8:2531, "
              "doi:10.1038/nprot.2013.155")
BEHAVIORDEPOT = ("Gabriel CJ et al. (2022). BehaviorDEPOT is a simple, flexible tool for automated behavioral "
                 "detection based on markerless pose tracking. eLife 11:e74314 (rule reimplemented from the paper)")
KAIDANOVICH_2011 = ("Kaidanovich-Beilin O et al. (2011). Assessment of social interaction behaviors. J Vis Exp "
                    "48:2473, doi:10.3791/2473")
FILE_WARDILL_1975 = ("File SE, Wardill AG (1975). Validity of head-dipping as a measure of exploration in a "
                     "modified hole-board. Psychopharmacologia 44:53")

_EXPLORE_DEF = (
    "Seconds in the window when the animal explored the object: the nose within 2 cm of the object's "
    "outline (and not more than 2 cm inside it), the head pointing at it (the line from between the ears "
    "through the nose, carried on, meets the object), and neither the body centre nor the tail base on the "
    "object (sitting or climbing on it is not exploring).")
_ROLE_EMPTY = " Empty until this animal's {roles} objects are given on the Arena step."
_POSE_NOTE = (
    "Exploration needs the nose and the head's direction. With a pose model (or imported DeepLabCut or "
    "SLEAP points) they come from the model; without one, from the outline of the body, which passed its "
    "bar on one public open-field set but has not been compared with a person's scoring of exploration. "
    "Look at the nose on the Review step before relying on these numbers.")


_NOSE_UNKNOWN_DEF = ("Seconds in the window in which the nose was not found, whether or not the body was. What the nose did "
                     "then is not known and counts as nothing, so a large value means the nose times are too short.")


def _object_test(test_id: str, name: str, a: str, b: str, cite: str) -> AssayDefinition:
    empty = _ROLE_EMPTY.format(roles=f"{a} and {b}")
    return AssayDefinition(
        id=test_id,
        name=name,
        version=2,  # 2: time without a nose position added; seconds from the timestamps
        arena_kind="object_box",
        duration_s=600.0,
        zone_rule=ZoneRule(point="body_centre", entry_depth_cm=2.0, min_visit_s=0.0, max_gap_s=0.5),
        motion_rule=MotionRule(),
        exploration_rule=ExplorationRule(distance_cm=2.0),
        measures=[
            MeasureSpec(f"explore_{a}", f"Exploration of the {a} object", "explore_time", "s",
                        _EXPLORE_DEF + empty, (a,), citation=LUEPTOW_2017),
            MeasureSpec(f"explore_{b}", f"Exploration of the {b} object", "explore_time", "s",
                        _EXPLORE_DEF + empty, (b,), citation=LUEPTOW_2017),
            MeasureSpec("explore_total", "Exploration of both objects", "explore_time", "s",
                        "Seconds exploring either object, by the same rule.", ("object_1", "object_2"),
                        citation=LUEPTOW_2017, warn_below=20.0,
                        warn_text="Lueptow (2017) excludes animals that explore the objects for less than 20 s."),
            MeasureSpec("discrimination_index", "Discrimination index", "formula", "ratio",
                        f"({a} - {b}) / ({a} + {b}) exploration time, from -1 to +1; above 0 means more time "
                        f"at the {a} object.",
                        expression=f"(explore_{a} - explore_{b}) / (explore_{a} + explore_{b})", citation=cite),
            MeasureSpec("recognition_index", "Recognition index (%)", "formula", "%",
                        f"100 x {a} / ({a} + {b}) exploration time; 50% is no preference.",
                        expression=f"100 * explore_{a} / (explore_{a} + explore_{b})", citation=cite),
            MeasureSpec("explore_difference", f"{a.capitalize()} minus {b}", "formula", "s",
                        f"Exploration of the {a} object minus the {b} one, in seconds (d1).",
                        expression=f"explore_{a} - explore_{b}", citation=LUEPTOW_2017),
            MeasureSpec(f"bouts_{a}", f"Visits to the {a} object", "explore_bouts", "count",
                        "Number of separate stretches of exploring it that begin in the window." + empty, (a,)),
            MeasureSpec(f"bouts_{b}", f"Visits to the {b} object", "explore_bouts", "count",
                        "Number of separate stretches of exploring it that begin in the window." + empty, (b,)),
            MeasureSpec(f"latency_{a}", f"Latency to explore the {a} object", "explore_latency", "s",
                        "Seconds from the start of the window to the first exploration of it; empty if never."
                        + empty, (a,)),
            MeasureSpec("explore_object_1", "Exploration of object 1", "explore_time", "s",
                        "As above, for the object drawn first, whatever its role (for training sessions, "
                        "where both objects are the same).", ("object_1",), citation=LUEPTOW_2017),
            MeasureSpec("explore_object_2", "Exploration of object 2", "explore_time", "s",
                        "As above, for the object drawn second.", ("object_2",), citation=LUEPTOW_2017),
            MeasureSpec("distance", "Distance travelled", "distance", "cm", _DISTANCE_DEF),
            MeasureSpec("unknown_time", "Time not accounted for", "time_unknown", "s", _UNKNOWN_DEF),
            MeasureSpec("nose_unknown_time", "Time without a nose position", "nose_unknown", "s", _NOSE_UNKNOWN_DEF),
        ],
        notes=_POSE_NOTE + " The per-frame rule follows " + BEHAVIORDEPOT + ". Lueptow (2017) scores 10 minutes; "
              "some labs score until 20 s of exploration is reached: set the length in the Assay step.",
    )


def novel_object() -> AssayDefinition:
    """Novel object recognition, test session, 10 minutes from the trial start."""
    return _object_test("novel_object", "Novel object recognition", "novel", "familiar", LUEPTOW_2017)


def object_location() -> AssayDefinition:
    """Object location, test session: exploration of the moved and unmoved objects."""
    return _object_test("object_location", "Object location", "moved", "unmoved", LEGER_2013)


def _three_chamber(test_id: str, name: str, a_label: str, b_label: str, notes: str) -> AssayDefinition:
    empty = " Empty until this animal's stranger side is given on the Arena step."
    sniff = ("Seconds in the window with the nose within 3 cm of the {w} cup's outline (Kaidanovich-Beilin "
             "et al. 2011 give a contact zone of 3-5 cm; the head's direction is not tested).")
    return AssayDefinition(
        id=test_id,
        name=name,
        version=2,  # 2: time without a nose position added; seconds from the timestamps
        arena_kind="three_chamber",
        duration_s=600.0,
        zone_rule=ZoneRule(point="body_centre", entry_depth_cm=2.0, min_visit_s=0.0, max_gap_s=0.5),
        motion_rule=MotionRule(),
        exploration_rule=ExplorationRule(distance_cm=3.0, max_inside_cm=3.0),
        measures=[
            MeasureSpec("chamber_a_time", f"Time in the {a_label} chamber", "time_in", "s",
                        f"Seconds in the chamber with the {a_label} cup." + empty, ("stranger_chamber",),
                        citation=KAIDANOVICH_2011),
            MeasureSpec("chamber_b_time", f"Time in the {b_label} chamber", "time_in", "s",
                        f"Seconds in the chamber with the {b_label} cup." + empty, ("empty_chamber",),
                        citation=KAIDANOVICH_2011),
            MeasureSpec("centre_time", "Time in the centre chamber", "time_in", "s",
                        "Seconds in the middle chamber.", ("centre",)),
            MeasureSpec("sniff_a", f"Sniffing the {a_label} cup", "explore_time", "s",
                        sniff.format(w=a_label) + empty, ("stranger",), options=(NOSE_ONLY,),
                        citation=KAIDANOVICH_2011),
            MeasureSpec("sniff_b", f"Sniffing the {b_label} cup", "explore_time", "s",
                        sniff.format(w=b_label) + empty, ("empty",), options=(NOSE_ONLY,),
                        citation=KAIDANOVICH_2011),
            MeasureSpec("sniff_index", "Preference index (sniffing)", "formula", "ratio",
                        f"({a_label} - {b_label}) / ({a_label} + {b_label}) sniffing time, from -1 to +1. An index "
                        "used by software vendors; the primary protocols compare the raw times.",
                        expression="(sniff_a - sniff_b) / (sniff_a + sniff_b)"),
            MeasureSpec("chamber_index", "Preference index (chamber time)", "formula", "ratio",
                        f"({a_label} - {b_label}) / ({a_label} + {b_label}) chamber time, from -1 to +1 (vendor "
                        "index).", expression="(chamber_a_time - chamber_b_time) / (chamber_a_time + chamber_b_time)"),
            MeasureSpec("entries_a", f"Entries into the {a_label} chamber", "entries", "count",
                        "Number of entries: the body centre 2 cm past the doorway." + empty, ("stranger_chamber",)),
            MeasureSpec("entries_b", f"Entries into the {b_label} chamber", "entries", "count",
                        "Number of entries, counted the same way." + empty, ("empty_chamber",)),
            MeasureSpec("distance", "Distance travelled", "distance", "cm", _DISTANCE_DEF),
            MeasureSpec("unknown_time", "Time not accounted for", "time_unknown", "s", _UNKNOWN_DEF),
            MeasureSpec("nose_unknown_time", "Time without a nose position", "nose_unknown", "s", _NOSE_UNKNOWN_DEF),
        ],
        notes=notes + " Chamber entry by the body centre approximates 'head and four paws' (Kaidanovich-Beilin "
              "et al. 2011). " + _POSE_NOTE,
    )


def three_chamber_sociability() -> AssayDefinition:
    return _three_chamber("three_chamber_sociability", "Three-chamber: sociability", "stranger", "empty",
                          "Sociability phase (10 min): a stranger mouse under one cup, the other cup empty.")


def three_chamber_novelty() -> AssayDefinition:
    return _three_chamber("three_chamber_novelty", "Three-chamber: social novelty", "new mouse", "familiar mouse",
                          "Social-novelty phase (10 min): give the side of the new stranger as the stranger side; "
                          "the other cup holds the now familiar mouse.")


def hole_board() -> AssayDefinition:
    """Hole-board: head dips (the nose over a hole) and their duration, 5 minutes."""
    return AssayDefinition(
        id="hole_board",
        name="Hole-board",
        version=2,  # 2: time without a nose position added; seconds from the timestamps
        arena_kind="hole_board",
        duration_s=300.0,
        zone_rule=ZoneRule(point="body_centre", entry_depth_cm=2.0, min_visit_s=0.0, max_gap_s=0.5),
        motion_rule=MotionRule(),
        exploration_rule=ExplorationRule(distance_cm=0.0, max_inside_cm=10.0, min_bout_s=0.2, max_gap_s=0.1),
        measures=[
            MeasureSpec("head_dips", "Head dips", "explore_bouts", "count",
                        "Number of times the nose went over a hole for at least 0.2 s (gaps up to 0.1 s joined). "
                        "From above, a nose over a hole is taken as a head dip; a camera cannot see the head go "
                        "down, so check a few against the video.", ("all_holes",), options=(NOSE_ONLY,),
                        citation=FILE_WARDILL_1975),
            MeasureSpec("head_dip_time", "Head-dip time", "explore_time", "s",
                        "Seconds with the nose over a hole, counted the same way.", ("all_holes",),
                        options=(NOSE_ONLY,), citation=FILE_WARDILL_1975),
            MeasureSpec("head_dip_latency", "Latency to the first head dip", "explore_latency", "s",
                        "Seconds from the start of the window to the first head dip; empty if none.",
                        ("all_holes",), options=(NOSE_ONLY,)),
            MeasureSpec("distance", "Distance travelled", "distance", "cm", _DISTANCE_DEF),
            MeasureSpec("centre_time", "Time in the centre", "time_in", "s",
                        "Seconds in the middle half of the floor.", ("centre",)),
            MeasureSpec("unknown_time", "Time not accounted for", "time_unknown", "s", _UNKNOWN_DEF),
            MeasureSpec("nose_unknown_time", "Time without a nose position", "nose_unknown", "s", _NOSE_UNKNOWN_DEF),
        ],
        notes=_POSE_NOTE,
    )


BUILT_IN = {"elevated_plus_maze": elevated_plus_maze, "y_maze_alternation": y_maze_alternation,
            "tail_suspension": tail_suspension, "forced_swim": forced_swim, "open_field": open_field, "zero_maze": zero_maze,
            "light_dark_box": light_dark_box, "water_maze": water_maze,
            "place_preference": place_preference, "barnes_maze": barnes_maze,
            "t_maze_alternation": t_maze_alternation, "freezing": freezing,
            "novel_object": novel_object, "object_location": object_location,
            "three_chamber_sociability": three_chamber_sociability,
            "three_chamber_novelty": three_chamber_novelty, "hole_board": hole_board}


_NAMES_NOTE = ("Needs the animals' names to be right: after any contact still listed for review the names may "
               "have been exchanged, so check those contacts first.")


def social_interaction() -> AssayDefinition:
    """Two to four animals sharing an open field, 10 minutes from the trial start (File & Seth 2003 review
    the test; 10 minutes is a common length). Measures that need the animals' names are kept apart from
    those that do not."""
    rule = SocialRule()
    contact = (f"Bodies in contact: the two body outlines (tail left out) at most {rule.contact_cm:g} cm apart, "
               "or overlapping.")
    nose = f"a nose within {rule.nose_cm:g} cm of"
    return AssayDefinition(
        id="social_interaction",
        name="Social interaction",
        version=2,  # 2: time without a nose position added; seconds from the timestamps
        arena_kind="open_field",
        duration_s=600.0,
        zone_rule=ZoneRule(point="body_centre", entry_depth_cm=2.0, min_visit_s=0.0, max_gap_s=0.5),
        motion_rule=MotionRule(),
        social_rule=rule,
        measures=[
            # the group: the same whichever animal is called what
            MeasureSpec("contact_time", "Time in contact (any two animals)", "contact_time", "s",
                        "Seconds during which at least two animals' bodies were in contact. " + contact
                        + " Does not need the names.", citation=FILE_SETH_2003),
            MeasureSpec("contact_time_pct", "Time in contact (% of test)", "formula", "%",
                        "100 x time in contact / length of the analysis window. Does not need the names.",
                        expression="100 * contact_time / window_duration"),
            MeasureSpec("contact_bouts", "Contacts (any two animals)", "contact_bouts", "count",
                        f"Number of separate periods of contact, each at least {rule.min_bout_s:g} s long. " + contact
                        + " Does not need the names."),
            MeasureSpec("mean_distance_between", "Mean distance between animals", "mean_distance_between", "cm",
                        "Distance between body centres, averaged over the time both were seen (with three or "
                        "four animals, the mean over every pair). Does not need the names."),
            MeasureSpec("apart_time", "Time apart", "apart_time", "s",
                        "Seconds during which every animal was seen and no two were in contact. Does not need "
                        "the names."),
            # this animal: needs the names
            MeasureSpec("contact_time_own", "Time in contact with another (this animal)", "contact_time_own", "s",
                        "Seconds during which this animal's body was in contact with another's. " + contact
                        + " " + _NAMES_NOTE),
            MeasureSpec("nose_nose_time", "Nose to nose (this animal)", "nose_nose_time", "s",
                        f"Seconds with this animal's nose within {rule.nose_cm:g} cm of another's nose. "
                        + _NAMES_NOTE, citation=DEEPOF_2023),
            MeasureSpec("nose_tail_time", "Nose to the other's tail base (this animal)", "nose_tail_time", "s",
                        f"Seconds with {nose} another animal's tail base: sniffing the anogenital region. "
                        + _NAMES_NOTE, citation=MARS_2021),
            MeasureSpec("nose_body_time", "Nose to the other's body (this animal)", "nose_body_time", "s",
                        f"Seconds with {nose} another animal's body outline, not near its nose or tail base. "
                        + _NAMES_NOTE, citation=DEEPOF_2023),
            MeasureSpec("nose_doubtful_time", "Nose on the other animal: left out (this animal)", "nose_doubtful_time",
                        "s", "Seconds with this animal's nose point inside another animal's outline and not its own, "
                        "while they are close. A nose cannot be inside another mouse, so the point is wrong there "
                        "(usually a pose point that jumped to the other mouse while they touch); the nose measures "
                        "above leave these moments out. A large value means the nose measures cover less of the "
                        "contact than they seem to. " + _NAMES_NOTE),
            MeasureSpec("approaches", "Approaches made (this animal)", "approaches", "count",
                        f"Contacts this animal brought about: the body centres were at least "
                        f"{rule.approach_from_cm:g} cm apart at most {rule.approach_within_s:g} s before the contact, "
                        "and this animal moved at least twice as far towards the other as the other moved towards "
                        "it. " + _NAMES_NOTE),
            MeasureSpec("approached", "Approached by another (this animal)", "approached", "count",
                        "Contacts another animal brought about, by the same rule. " + _NAMES_NOTE),
            MeasureSpec("distance_total", "Distance travelled (this animal)", "distance", "cm", _DISTANCE_DEF,
                        citation=SEIBENHENER_2015),
            MeasureSpec("mean_speed", "Mean speed (this animal)", "speed", "cm/s", _SPEED_DEF),
            MeasureSpec("unknown_time", "Time not accounted for (this animal)", "time_unknown", "s", _UNKNOWN_DEF),
            MeasureSpec("nose_unknown_time", "Time without a nose position (this animal)", "nose_unknown", "s",
                        _NOSE_UNKNOWN_DEF),
        ],
        notes="The nose and tail base come from the body outline unless a pose model is used; with animals "
              "touching, the outline of each is a share of the joined shape, so sniffing measures are less "
              "certain than contact time. Contact time, contacts, distance between animals and time apart do "
              "not depend on which animal is called what.",
    )


BUILT_IN["social_interaction"] = social_interaction
