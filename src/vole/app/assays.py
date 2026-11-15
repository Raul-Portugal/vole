"""The tests the application offers, and the words and choices that differ between them. No Qt."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class AssayChoice:
    id: str  # an id of vole.measures.BUILT_IN
    kind: str  # the arena template it needs: "plus_maze" or "y_maze"
    title: str  # what the user sees, e.g. "Elevated plus maze"
    summary: str  # one line on what it is and what is measured
    share: float  # the share of the body that must be in an arm under the share-of-body rule
    zone_words: dict[str, str]  # label of a zone (group) -> words, e.g. "open" -> "open arms"
    shift_measures: tuple[str, ...]  # measures shown under "if the maze were a few pixels off"


PLUS_MAZE = AssayChoice(
    id="elevated_plus_maze", kind="plus_maze", title="Elevated plus maze",
    summary="Four arms raised above the floor: two open, two closed by walls, joined by a centre square. "
            "Time and entries in the open arms are the main measures.",
    share=0.8,
    zone_words={"open": "open arms", "closed": "closed arms", "centre": "centre"},
    shift_measures=("open_time", "closed_time", "centre_time", "open_entries", "closed_entries"),
)
Y_MAZE = AssayChoice(
    id="y_maze_alternation", kind="y_maze", title="Y-maze, spontaneous alternation",
    summary="Three arms joined in the middle. The order in which the animal enters the arms gives the "
            "number of arm entries and the share of alternations (three different arms in a row).",
    share=0.85,  # ANY-maze's Y-maze example
    zone_words={"arm_a": "arm A", "arm_b": "arm B", "arm_c": "arm C", "centre": "centre"},
    shift_measures=("arm_entries", "alternation_pct", "same_arm_returns", "arm_a_time", "arm_b_time",
                    "arm_c_time", "centre_time"),
)
TAIL_SUSPENSION = AssayChoice(
    id="tail_suspension", kind="compartments", title="Tail suspension",
    summary="Mice hung by the tail, filmed from the side, one per compartment (several in one video). "
            "Time immobile, latency to the first immobility and the longest immobile stretch, per mouse.",
    share=0.0,  # not used: no zone entries
    zone_words={},
    shift_measures=(),
)
ASSAYS: dict[str, AssayChoice] = {a.id: a for a in (PLUS_MAZE, Y_MAZE, TAIL_SUSPENSION)}

TST_CHECKED = (
    "Immobility is the time each mouse's outline changes by less than the threshold (3.5 of its "
    "own area per second, averaged over 1 s, stretches of at least 1 s). On the three videos it was "
    "set on, it agreed with a blind labelling of 4-second moments on 85-90% of them; that labelling "
    "was made by an AI model, not a person, and another set-up (camera, lighting, frame rate) may "
    "need another threshold. A mouse swinging after a struggle can count as moving."
)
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
