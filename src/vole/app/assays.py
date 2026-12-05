"""The tests the application offers, and the words and choices that differ between them. No Qt."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class AssayChoice:
    id: str  # an id of vole.measures.BUILT_IN
    kind: str  # the arena template it needs: "plus_maze", "y_maze", "compartments", "open_field", ...
    title: str  # what the user sees, e.g. "Elevated plus maze"
    summary: str  # one line on what it is and what is measured
    share: float  # the share of the body that must be in an arm under the share-of-body rule
    zone_words: dict[str, str]  # label of a zone (group) -> words, e.g. "open" -> "open arms"
    shift_measures: tuple[str, ...]  # measures shown under "if the maze were a few pixels off"
    place: str = "the arm"  # what an entry goes into, in the words of the entry rule
    rule_measures: tuple[str, ...] = ()  # the measures compared under each entry rule (Results)
    # tests with one animal per compartment (immobility): how the start of each animal's test is said
    placed: str = "hung"  # "from the moment each mouse is <placed>", "... was <placed>"
    still: str = "immobile"  # what the still state is called
    arena_words: str = ""  # the Arena step's first line, if not the template's
    defaults_words: str = ""  # where the immobility defaults come from (Assay step)


PLUS_MAZE = AssayChoice(
    id="elevated_plus_maze", kind="plus_maze", title="Elevated plus maze",
    summary="Four arms raised above the floor: two open, two closed by walls, joined by a centre square. "
            "Time and entries in the open arms are the main measures.",
    share=0.8,
    zone_words={"open": "open arms", "closed": "closed arms", "centre": "centre"},
    shift_measures=("open_time", "closed_time", "centre_time", "open_entries", "closed_entries"),
    rule_measures=("open_entries", "closed_entries", "open_time"),
)
Y_MAZE = AssayChoice(
    id="y_maze_alternation", kind="y_maze", title="Y-maze, spontaneous alternation",
    summary="Three arms joined in the middle. The order in which the animal enters the arms gives the "
            "number of arm entries and the share of alternations (three different arms in a row).",
    share=0.85,  # ANY-maze's Y-maze example
    zone_words={"arm_a": "arm A", "arm_b": "arm B", "arm_c": "arm C", "centre": "centre"},
    shift_measures=("arm_entries", "alternation_pct", "same_arm_returns", "arm_a_time", "arm_b_time",
                    "arm_c_time", "centre_time"),
    rule_measures=("arm_entries", "alternation_pct", "arm_sequence"),
)
TAIL_SUSPENSION = AssayChoice(
    id="tail_suspension", kind="compartments", title="Tail suspension",
    summary="Mice hung by the tail, filmed from the side, one per compartment (several in one video). "
            "Time immobile, latency to the first immobility and the longest immobile stretch, per mouse.",
    share=0.0,  # not used: no zone entries
    zone_words={},
    shift_measures=(),
    defaults_words="The threshold (0.30) was chosen on another laboratory's videos against a person (16 mice) and "
                   "held on our own three videos. Another camera, lighting or frame rate may need another "
                   "threshold: check it against your own scoring.",
)
FORCED_SWIM = AssayChoice(
    id="forced_swim", kind="compartments", title="Forced swim",
    summary="Mice in cylinders of water, filmed from above, one per compartment (several in one video). "
            "Time floating, latency to the first floating and the longest floating stretch, per mouse.",
    share=0.0,  # not used: no zone entries
    zone_words={},
    shift_measures=(),
    placed="put in the water",
    still="floating",
    arena_words="Fit the compartments to your video, one around each cylinder, seen from above. No real "
                "length is needed: movement is measured in shares of the mouse's own size.",
    defaults_words="The threshold (0.225) was chosen on 10 forced-swim videos of another laboratory, filmed from "
                   "above, against four people's scoring of floating. Another camera, cylinder, water level or "
                   "frame rate may need another threshold: score two mice on the Validate step and the software "
                   "suggests one.",
)
FREEZING = AssayChoice(
    id="freezing", kind="compartments", title="Freezing (fear conditioning)",
    summary="Mice in conditioning chambers, one per compartment (several in one video). Time freezing, as a "
            "share of the test and of each minute, per mouse.",
    share=0.0,  # not used: no zone entries
    zone_words={},
    shift_measures=(),
    placed="put in the chamber",
    still="freezing",
    arena_words="Fit the compartments to your video, one around each chamber's floor. No real length is "
                "needed: movement is measured in shares of the mouse's own size.",
    defaults_words="The threshold (0.9) was checked on only two videos of another laboratory, each scored by "
                   "one person; there Vole agreed with the person on 85-88% of seconds. Look at the stillness "
                   "trace on the Review step, and score a few minutes yourself on the Validate step, before "
                   "relying on the numbers.",
)
OPEN_FIELD = AssayChoice(
    id="open_field", kind="open_field", title="Open field",
    summary="A square box filmed from above. Distance travelled, and time and entries in the centre "
            "against time near the walls.",
    share=0.8,
    zone_words={"centre": "centre", "wall": "near the walls"},
    shift_measures=("centre_time", "centre_entries", "wall_time", "distance_centre"),
    place="the centre",
    rule_measures=("centre_entries", "centre_time", "latency_centre"),
)
ZERO_MAZE = AssayChoice(
    id="zero_maze", kind="zero_maze", title="Elevated zero maze",
    summary="A raised ring in four quarters, two open and two closed by walls, with no centre. Time "
            "and entries in the open quarters are the main measures.",
    share=0.8,
    zone_words={"open": "open quarters", "closed": "closed quarters"},
    shift_measures=("open_time", "closed_time", "open_entries", "closed_entries"),
    place="the quarter",
    rule_measures=("open_entries", "closed_entries", "open_time"),
)
LIGHT_DARK = AssayChoice(
    id="light_dark_box", kind="light_dark", title="Light/dark box",
    summary="A box in two compartments, one lit and open, one dark and often covered, joined by a door. "
            "Time in each, the number of crossings and the latency to the first dark entry.",
    share=0.8,
    zone_words={"light": "light compartment", "dark": "dark compartment"},
    shift_measures=("light_time", "dark_time", "transitions", "latency_dark"),
    place="the compartment",
    rule_measures=("dark_entries", "transitions", "light_time"),
)
WATER_MAZE = AssayChoice(
    id="water_maze", kind="water_maze", title="Water maze",
    summary="A round pool with a hidden platform, one trial per video. Escape latency, path length, time "
            "in the target quadrant, platform crossings and the mean distance to the platform.",
    share=0.8,
    zone_words={"target": "target quadrant", "adjacent": "adjacent quadrants", "opposite": "opposite quadrant"},
    shift_measures=("target_time", "opposite_time", "adjacent_time", "platform_crossings", "escape_latency",
                    "mean_distance_platform"),
    place="the quadrant or platform",  # the entry rule decides platform crossings and escape too
    rule_measures=("platform_crossings", "escape_latency", "target_time"),
)
PLACE_PREFERENCE = AssayChoice(
    id="place_preference", kind="place_preference", title="Conditioned place preference",
    summary="The test session of place conditioning: a box of two or three compartments, one side paired "
            "with a drug. Time on the paired and unpaired sides and their difference, per animal.",
    share=0.8,
    zone_words={"left": "left compartment", "right": "right compartment", "centre": "centre"},
    shift_measures=("left_time", "right_time", "centre_time", "left_entries", "right_entries"),
    place="the compartment",
    rule_measures=("left_entries", "right_entries", "left_time"),
)
BARNES = AssayChoice(
    id="barnes_maze", kind="barnes_maze", title="Barnes maze",
    summary="A round table with holes around its edge, one leading to an escape tunnel; one trial per video. "
            "Latency and path length to the target hole, time in the target quadrant. Holes checked need the "
            "nose and are not counted yet.",
    share=0.8,
    zone_words={"target": "target quadrant", "adjacent": "adjacent quadrants", "opposite": "opposite quadrant"},
    shift_measures=("primary_latency", "primary_path", "target_time", "opposite_time", "mean_distance_target"),
    place="the quadrant or target hole",
    rule_measures=("target_hole_visits", "primary_latency", "target_time"),
)
T_MAZE = AssayChoice(
    id="t_maze_alternation", kind="t_maze", title="T-maze, spontaneous alternation",
    summary="A start arm and two goal arms; usually one trial per video. The arm chosen and the latency to "
            "choose per video, and alternation over each animal's trials (name the animal in the Videos step).",
    share=0.95,  # the whole body in the arm (d'Isa et al. 2021: four paws and the tail)
    zone_words={"left": "left arm", "right": "right arm", "start": "start arm", "centre": "junction"},
    shift_measures=("left_time", "right_time", "centre_time", "start_time", "choice_latency"),
    rule_measures=("goal_entries", "choice_latency", "goal_sequence"),
)
SOCIAL = AssayChoice(
    id="social_interaction", kind="open_field", title="Social interaction (2 to 4 animals together)",
    summary="Two to four animals sharing an open field, filmed from above. Time in contact and the distance "
            "between them, which do not depend on which animal is which; and per animal, sniffing the other's "
            "nose or tail base and approaches, which do. Contacts after which the names may have been "
            "exchanged are listed for you to check.",
    share=0.8,
    zone_words={"centre": "centre", "wall": "near the walls"},
    shift_measures=(),
    place="the centre",
    rule_measures=(),
    arena_words="Fit the four corners of the floor and enter the real length of a side. Animals that look alike "
                "are the hardest to keep apart; marking them (a tail mark, a shaved patch, different coats) helps "
                "the software keep their names.",
)
SOCIAL_CHECKED = (
    "How far this has been checked: on real videos with a person's names on them. Three look-alike black mice "
    "for 7 minutes (UDMT): no mouse ended any of the 117 contacts under another's name without that contact "
    "being listed for you; where Vole learned what each mouse looks like on a graphics card none were left for "
    "you, on the processor 6 of 117. Five short clips from another laboratory (DAMM: a black and a white mouse "
    "together, three white mice): no unlisted name change either; names right 73-94% of the time before you "
    "check. On drawn videos of two to four mice the same, but more than half the contacts were listed for "
    "look-alike mice that climb over each other and for three or four mice. Marking the animals makes this much "
    "easier. Sniffing and approaches have not been compared with a person's scoring; measures marked as needing "
    "the names are only as right as the names."
)
# the social test's group measures: the same whichever animal is called what (vole.measures.social_interaction)
SOCIAL_GROUP_MEASURES = ("contact_time", "contact_time_pct", "contact_bouts", "mean_distance_between", "apart_time")
SOCIAL_GROUP_WORDS = "Do not depend on which animal is which"
SOCIAL_NAMED_WORDS = "Depend on the names being right"
SOCIAL_NAMES_HINT = (
    "Type the animals' names on the Videos step, separated by commas, one per animal (for example: Rex, Tom). "
    "Marked animals (a tail mark, a shaved patch, different coats) are told apart more surely."
)
SOCIAL_VALIDATE = (
    "The two-minute check by hand follows one animal, so it is not offered when several animals share the "
    "arena; a check by hand of several animals is not available yet. What matters most here is that each "
    "animal keeps its own name: check the contacts listed on the Review step, then continue."
)
SOCIAL_PREVIEW = (
    "With several animals in the arena, this preview outlines every animal it sees, but animals touching "
    "each other are outlined as one and the close-up follows one animal. The full run separates them and "
    "follows all {n} animals."
)
# what the software decided about a contact, in plain words (Session.contacts: "decided_by")
CONTACT_DECIDED = {
    "identity": "names from what each animal looks like (learned from this video)",
    "appearance": "names kept: the animals look different",
    "motion": "names kept: clear from their movement",
    "tracking": "names kept: they never came close to being confused",
}
CONTACT_LISTED = "not sure: please check"
CONTACT_ANSWERS = {"right": "you said: names right", "exchanged": "you said: names exchanged"}


CUSTOM = AssayChoice(
    id="custom", kind="custom", title="Your own test",
    summary="Build a test of your own: name its zones, pick its measures from a list and combine them with "
            "formulas, then draw the zones on the Arena step. Save it to a file to use again or share.",
    share=0.8,
    zone_words={},
    shift_measures=(),
    place="the zone",
)
NOVEL_OBJECT = AssayChoice(
    id="novel_object", kind="object_box",
    arena_words="Fit the box to the floor of your video, put the two objects in place, say which object is "
                "the novel one in each video, and enter the real length of a side.", title="Novel object recognition",
    summary="An open box with two objects, one of them new to the animal. Time exploring each object with "
            "the nose, and the discrimination and recognition indices. Needs the nose: a pose model is best.",
    share=0.8,
    zone_words={"centre": "centre", "wall": "area near the walls"},
    shift_measures=("explore_novel", "explore_familiar", "discrimination_index"),
    place="the centre",
    rule_measures=(),
)
OBJECT_LOCATION = AssayChoice(
    id="object_location", kind="object_box",
    arena_words="Fit the box to the floor of your video, put the two objects in place, say which object is "
                "the moved one in each video, and enter the real length of a side.", title="Object location",
    summary="An open box with two objects, one moved to a new place. Time exploring each object with the "
            "nose, and the discrimination index. Needs the nose: a pose model is best.",
    share=0.8,
    zone_words={"centre": "centre", "wall": "area near the walls"},
    shift_measures=("explore_moved", "explore_unmoved", "discrimination_index"),
    place="the centre",
    rule_measures=(),
)
THREE_CHAMBER_SOCIABILITY = AssayChoice(
    id="three_chamber_sociability", kind="three_chamber", title="Three-chamber: sociability",
    summary="A box in three chambers; a stranger mouse under a wire cup on one side, an empty cup on the "
            "other. Time in each chamber and time sniffing each cup.",
    share=0.8,
    zone_words={"left": "left chamber", "centre": "centre chamber", "right": "right chamber"},
    shift_measures=("chamber_a_time", "chamber_b_time", "sniff_a", "sniff_b"),
    place="the chamber",
    rule_measures=("entries_a", "entries_b", "chamber_a_time"),
)
THREE_CHAMBER_NOVELTY = AssayChoice(
    id="three_chamber_novelty", kind="three_chamber", title="Three-chamber: social novelty",
    summary="The same box after sociability: the now familiar mouse on one side, a new stranger on the other. "
            "Time in each chamber and time sniffing each cup.",
    share=0.8,
    zone_words={"left": "left chamber", "centre": "centre chamber", "right": "right chamber"},
    shift_measures=("chamber_a_time", "chamber_b_time", "sniff_a", "sniff_b"),
    place="the chamber",
    rule_measures=("entries_a", "entries_b", "chamber_a_time"),
)
HOLE_BOARD = AssayChoice(
    id="hole_board", kind="hole_board", title="Hole-board",
    summary="A floor with evenly spaced holes. The number and length of head dips (the nose over a hole), "
            "distance and time in the centre. Needs the nose: a pose model is best.",
    share=0.8,
    zone_words={"centre": "centre", "wall": "area near the walls"},
    shift_measures=("head_dips", "head_dip_time", "centre_time"),
    place="the centre",
    rule_measures=(),
)
ASSAYS: dict[str, AssayChoice] = {a.id: a for a in (PLUS_MAZE, Y_MAZE, TAIL_SUSPENSION, FORCED_SWIM, FREEZING,
                                                    OPEN_FIELD,
                                                    ZERO_MAZE, LIGHT_DARK, WATER_MAZE, PLACE_PREFERENCE, BARNES,
                                                    T_MAZE, NOVEL_OBJECT, OBJECT_LOCATION,
                                                    THREE_CHAMBER_SOCIABILITY, THREE_CHAMBER_NOVELTY, HOLE_BOARD,
                                                    SOCIAL, CUSTOM)}


def custom_choice(test) -> AssayChoice:  # noqa: ANN001 - vole.measures.builder.BuiltTest
    """The test choice for a test built in the builder: its name, its zones' words, the measures shown
    when the outline is moved a few pixels and under each entry rule."""
    from dataclasses import replace

    from vole.measures.builder import FLOOR_ZONE

    d = test.definition()
    zoned = [m for m in d.measures if m.zones and m.kind not in ("sequence", "first_entry", "start_zone")
             and not m.id.endswith("__time")]
    words = {z: z.replace("_", " ") for z in test.zones}
    words[FLOOR_ZONE] = "elsewhere on the floor"
    return replace(CUSTOM, title=d.name, zone_words=words,
                   shift_measures=tuple(m.id for m in zoned[:6]))
T_TRIALS = (
    "Each video is taken as one trial. Alternation over trials is in t_maze_trials.csv when you export: each "
    "animal's videos in file-name order (name them so, e.g. T0, T1 ... T10), the first as the sample run, and "
    "each later choice counted as an alternation when it differs from the trial before. A trial without a "
    "choice, or not analysed, breaks the chain, and so does a choice made after the time limit (60 s for the "
    "sample run, 180 s for a choice run, as d'Isa et al. 2021); the second score is given only when every "
    "trial has a choice. "
    "Left and right are the animal's, coming up the start arm. Name the animal in the Videos step so that its "
    "trials are put together."
)

NOT_CHECKED_ON_VIDEO = (
    "This test has not yet been tried on a real recording by Vole's makers: its zones and measures "
    "were tested only on worked examples and drawn videos. Do the two-minute check and look at the "
    "path picture before relying on the numbers."
)
OF_CHECKED_ON_VIDEO = (
    "How far this has been checked: on 20 real open-field videos of another laboratory (Sturman et al. 2020) "
    "Vole's body centre was a median 0.5 cm from the DeepLabCut tracking published with them, and centre "
    "time differed by 3.8 s on average. That is a comparison with another program, not with a person's "
    "scoring, and nobody has checked it on your videos: do the two-minute check and look at the path picture."
)
LD_CHECKED_ON_VIDEO = (
    "How far this has been checked: on one real video of four light/dark boxes (OpenBehavior), the "
    "compartment Vole placed the mouse in agreed with a blind labelling on 147 of 149 moments; that "
    "labelling was made by an AI model, not a person, and nobody has checked it on your videos: do the "
    "two-minute check and look at the path picture."
)
PAIRED_SIDE_WORDS = {"left": "left", "right": "right", "": "not given"}
CPP_PAIRED_MISSING = (
    "The drug-paired side is not given for this video, so the paired and unpaired measures are empty. "
    "Give it in the Arena step (it is said per video, because it is usually counterbalanced)."
)
# the per-video choice of a test is not given (Session.set_paired_side), by test
CHOICE_MISSING = {
    "place_preference": CPP_PAIRED_MISSING,
    "novel_object": "Which object is novel is not given for this video, so the novel-object measures (novel and "
                    "familiar exploration, the indices) are empty until you say which object is novel, on the "
                    "Arena step. Exploration of object 1 and object 2 is measured all the same.",
    "object_location": "Which object was moved is not given for this video, so the moved-object measures (moved and "
                       "unmoved exploration, the index) are empty until you say which object was moved, on the "
                       "Arena step. Exploration of object 1 and object 2 is measured all the same.",
    "three_chamber_sociability": "The stranger's side is not given for this video, so the stranger and empty "
                                 "measures are empty until you say which side holds the stranger, on the Arena step.",
    "three_chamber_novelty": "The new mouse's side is not given for this video, so the new-mouse and familiar-mouse "
                             "measures are empty until you say which side holds the new stranger, on the Arena step.",
}
# the group table's column for the per-video choice, by test, and its values in words
CHOICE_COLUMN = {"place_preference": "Drug-paired side", "novel_object": "Novel object",
                 "object_location": "Moved object", "three_chamber_sociability": "Stranger side",
                 "three_chamber_novelty": "Stranger side"}
CHOICE_VALUE_WORDS = {"left": "left", "right": "right", "object_1": "object 1", "object_2": "object 2"}
NOSE_FROM_OUTLINE = (
    "Exploration needs the nose. Unless a pose model was run or DeepLabCut or SLEAP points were imported, the "
    "nose here comes from the outline of the body, which has not been compared with a person's scoring of "
    "exploration: compare a few minutes with your own scoring before relying on these numbers."
)
LD_HIDDEN = (
    "If the dark compartment is covered, the animal cannot be seen there. Time out of sight counts "
    "as time in the dark only when the animal vanished and reappeared within 3 cm of the dark "
    "compartment (or the video ended while it was out of sight); other time out of sight is "
    "reported as not accounted for."
)

TST_CHECKED = (
    "Immobility is the time each mouse moves less than the threshold once its swing as a whole is taken out "
    "(0.30 body sizes per second, from the motion inside the mouse, averaged over 1 s, stretches of at least "
    "1 s), so a passive swing counts as immobile, as people score it. Against one person on 16 mice of another "
    "laboratory (iMOSS), with the threshold chosen on the other videos, the time immobile per mouse was within "
    "8 s on average (largest 27 s) and 97% of seconds agreed; two people scoring the same videos elsewhere "
    "agreed on 92-94% of seconds. On three of our own videos it agreed with a blind labelling of 4-second "
    "moments (an AI model, not a person) on 92% of them. Each mouse's window starts when it is let go: where "
    "a hand or a shelf held it at first, the start was within 1 s of a sensor's on 14 of those 16 mice. "
    "Another set-up (camera, lighting, frame rate) may need another threshold: score two mice on the Validate "
    "step and the software suggests one."
)
FST_CHECKED = (
    "Floating is the time each mouse moves less than the threshold once its drift as a whole is taken out "
    "(0.225 body sizes per second, from the motion inside the mouse, averaged over 1 s, stretches of at least "
    "1 s). On 10 videos of one laboratory (Sturman et al. 2020, filmed from above), four people each scored "
    "floating. Judged on each video with the threshold chosen on the other nine, the software's floating time "
    "was within 10 s of the people's mean on average (largest 20 s; each person was 29 s from the other three) "
    "and it agreed with the majority of the people on 93.8% of seconds, each person with the other three on "
    "89.2%. That was one set-up (camera, cylinder, water, frame rate); another may need another threshold: "
    "score two mice on the Validate step and the software suggests one."
)


FREEZING_CHECKED = (
    "Freezing is the time each mouse's outline changes by less than the threshold (0.9 of its own area "
    "per second, comparing frames 0.2 s apart, averaged over 1 s, stretches of at least 1 s; Video Freeze "
    "also asks for 1 s). Checked on two fear-conditioning videos of another laboratory (BehaviorDEPOT's, "
    "Gabriel et al. 2022), each scored frame by frame by one person: with the threshold chosen on the other "
    "video, Vole agreed with the person on 88% and 85% of seconds, and found 10 s more and 9 s less freezing "
    "than the person's 27 s and 45 s. Short freezes were often joined or missed (17 and 11 stretches against "
    "the person's 20 and 27). Two videos and one person: nobody has checked it on your set-up. "
    "Breathing, and the grid's shadow moving with the mouse, can count as movement at a low threshold; "
    "a mouse grooming slowly can count as freezing at a high one."
)


def checked_words(assay: AssayChoice) -> str:
    """What is known about how well the immobility rule of a compartment test works."""
    if assay.id == FREEZING.id:
        return FREEZING_CHECKED
    return FST_CHECKED if assay.id == FORCED_SWIM.id else TST_CHECKED


DEFAULT_ASSAY = PLUS_MAZE.id

Y_ARM_LABELS = ["arm_a", "arm_b", "arm_c"]  # the zone names of a Y-maze's arms (vole.arena.y_maze)

_ARM_LETTER = re.compile(r"\b([Aa]rm) ([abc])\b")


def arm_letters(text: str) -> str:
    """Arm letters in upper case: ``vole.scoring``'s sentences start a zone's words with
    ``str.capitalize``, which turns "arm B" into "Arm b"."""
    return _ARM_LETTER.sub(lambda m: f"{m.group(1)} {m.group(2).upper()}", text)


_SEQUENCE = re.compile(r"\b[ABC]{6,}\b")


def grouped(sequence: str, n: int = 5) -> str:
    """An order of arm entries in groups of ``n`` letters ("ACBAC ABACA CB"), for display only,
    so that a long one wraps on screen and is easy to count; exports keep it as one word."""
    return " ".join(sequence[i:i + n] for i in range(0, len(sequence), n))


def group_sequences(text: str) -> str:
    """Every order of arm entries in a sentence shown in groups (:func:`grouped`)."""
    return _SEQUENCE.sub(lambda m: grouped(m.group(0)), text)


def first_upper(text: str) -> str:
    """The first letter in upper case and the rest as it is (unlike ``str.capitalize``)."""
    return text[:1].upper() + text[1:]


Y_NOT_VALIDATED = (
    "Arm entries and alternation depend strongly on the entry rule (see the table of entry rules "
    "below). The default, 85% of the body in the arm, follows ANY-maze's published Y-maze "
    "convention and was the closest of the rules tried to a close-up check of every arm entry on "
    "three videos (13 differences in 100 entries), but that check was made by an AI model, not a "
    "person, and counted returns into the same arm more often, which lowers the percentage. Score "
    "at least one video yourself (Your own scoring, below) and compare the order of arm entries "
    "before relying on these numbers."
)

Y_CONVENTIONS = (
    "Alternation is reported four ways, because published protocols differ: the usual one "
    "(alternations ÷ (arm entries − 2)); per entry (alternations ÷ arm entries); without same-arm "
    "returns (going back into the arm just left is not an entry); and with the start arm counted as "
    "the first entry. A video with fewer than 8 arm entries is flagged, not left out."
)
