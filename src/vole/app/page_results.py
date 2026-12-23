"""Step 7: the measures, pictures, the effect of the entry rule, and export."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QGuiApplication, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QBoxLayout,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .arena_fit import REAL_SIZE_FIELD
from .assays import (
    ASSAYS,
    CHOICE_MISSING,
    LD_CHECKED_ON_VIDEO,
    LD_HIDDEN,
    NOSE_FROM_OUTLINE,
    NOT_CHECKED_ON_VIDEO,
    OF_CHECKED_ON_VIDEO,
    PLUS_MAZE,
    SOCIAL_CHECKED,
    SOCIAL_GROUP_MEASURES,
    SOCIAL_GROUP_WORDS,
    SOCIAL_NAMED_WORDS,
    T_TRIALS,
    Y_NOT_VALIDATED,
    arm_letters,
    checked_words,
    first_upper,
    group_sequences,
    grouped,
)
from .page_arena import VideoChooser
from .page_review import not_found_warning, window_quality
from .page_social import social_paths_picture
from .page_tst import plain_warnings
from .session import SIDE_CHOICES, Session
from .threads import run_in_thread, to_qimage
from .widgets import Page, card, label

SCORE_NAMES = {"open": "open arms", "closed": "closed arms", "centre": "centre"}  # a plus maze
DECIMALS = {"count": 0, "s": 1, "%": 1, "cm": 1, "cm/s": 2}
HAND_MEASURES_FILE = "scored_by_hand_measures.csv"
AGREEMENT_FILE = "hand_scoring_agreement.json"
PICTURE_FRAME = 30  # the frame the pictures are drawn on (as in eval/tools/epm_real.py)
SHIFT_PX = 3.0  # how far the maze outline is moved to see how much the numbers rest on it
SHIFT_MEASURES = PLUS_MAZE.shift_measures  # a plus maze; a Y-maze has its own (vole.app.assays)
NO_ENTRIES = "none"  # an order of arm entries with no entry in it

# the effect of the entry rule: which measures are shown, under which headings, in which units
RULE_MEASURES = {a.kind: a.rule_measures for a in ASSAYS.values() if a.rule_measures}
RULE_HEADERS = {"plus_maze": ["Entry rule", "Open-arm entries", "Closed-arm entries", "Open-arm time (s)"],
                "y_maze": ["Entry rule", "Arm entries", "Alternation (%)", "Order of arm entries"],
                "open_field": ["Entry rule", "Centre entries", "Centre time (s)", "Latency to the centre (s)"],
                "zero_maze": ["Entry rule", "Open-quarter entries", "Closed-quarter entries", "Open time (s)"],
                "light_dark": ["Entry rule", "Dark entries", "Transitions", "Time in the light (s)"],
                "water_maze": ["Entry rule", "Platform crossings", "Escape latency (s)", "Target quadrant time (s)"],
                "place_preference": ["Entry rule", "Left entries", "Right entries", "Time on the left (s)"],
                "barnes_maze": ["Entry rule", "Target hole visits", "Primary latency (s)", "Target quadrant time (s)"],
                "t_maze": ["Entry rule", "Goal-arm entries", "Latency to choose (s)", "Order of goal-arm entries"],
                "three_chamber": ["Entry rule", "Stranger-side entries", "Other-side entries",
                                  "Time on the stranger side (s)"]}
RULE_UNITS = {"plus_maze": ("count", "count", "s"), "y_maze": ("count", "%", ""),
              "open_field": ("count", "s", "s"), "zero_maze": ("count", "count", "s"),
              "light_dark": ("count", "count", "s"), "water_maze": ("count", "s", "s"),
              "place_preference": ("count", "count", "s"), "barnes_maze": ("count", "s", "s"),
              "t_maze": ("count", "s", ""), "three_chamber": ("count", "count", "s")}
NOSE_KINDS = ("object_box", "three_chamber", "hole_board")  # tests explored with the nose
_ASSAY_OF_KIND = {a.kind: a for a in reversed(ASSAYS.values())}  # the first test of each kind
RULE_KINDS = ("entries", "time_in", "latency")  # what a built test shows under each entry rule


def rule_spec(kind: str, definition) -> tuple[tuple[str, ...], list[str], tuple[str, ...]]:  # noqa: ANN001
    """The three measures compared under the entry rules, the table's headers and units. A test
    built in the builder: its first measures about zones, entries first, then times, then
    latencies (the time not accounted for fills a gap)."""
    if kind != "custom":
        kind = kind if kind in RULE_MEASURES else "plus_maze"
        return RULE_MEASURES[kind], RULE_HEADERS[kind], RULE_UNITS[kind]
    picked = [m for k in RULE_KINDS for m in definition.measures
              if m.kind == k and m.zones and not m.id.endswith("__time")][:3]
    while len(picked) < 3:
        picked.append(next(m for m in definition.measures if m.id == "unknown_time"))
    headers = ["Entry rule", *(f"{m.label} ({m.unit})" if m.unit else m.label for m in picked)]
    return tuple(m.id for m in picked), headers, tuple(m.unit for m in picked)
PATH_WORDS = {
    "plus_maze": "Left: the path of the body centre during the analysis window, coloured by zone (orange open, "
                 "blue closed, purple centre). Right: where the animal spent its time; brighter means longer.",
    "y_maze": "Left: the path of the body centre during the analysis window, coloured by zone (arm A orange, "
              "arm B blue, arm C green, centre purple). Right: where the animal spent its time; brighter "
              "means longer.",
    "open_field": "Left: the path of the body centre during the analysis window, coloured by zone (purple "
                  "centre, blue near the walls). Right: where the animal spent its time; brighter means longer.",
    "zero_maze": "Left: the path of the body centre during the analysis window, coloured by zone (orange open "
                 "quarters, blue closed). Right: where the animal spent its time; brighter means longer.",
    "light_dark": "Left: the path of the body centre during the analysis window, coloured by zone (orange "
                  "light, blue dark; a covered dark compartment shows no path). Right: where the animal "
                  "spent its time; brighter means longer.",
    "water_maze": "Left: the path of the body centre during the analysis window, coloured by quadrant (green "
                  "target, blue adjacent, orange opposite); the solid red circle is the platform, the dashed red "
                  "one the zone around it, the dashed purple one the inner edge of the band along the wall. "
                  "Right: where the animal spent its time; brighter means longer.",
    "t_maze": "Left: the path of the body centre during the analysis window, coloured by arm (orange left, "
              "blue right, grey start arm, purple junction). Right: where the animal spent its time; brighter "
              "means longer.",
    "barnes_maze": "Left: the path of the body centre during the analysis window, coloured by quadrant (green "
                   "target, blue adjacent, orange opposite); the red circle is the zone around the target hole. "
                   "Right: where the animal spent its time; brighter means longer.",
    "place_preference": "Left: the path of the body centre during the analysis window, coloured by compartment "
                        "(orange left, purple centre, blue right). Right: where the animal spent its time; "
                        "brighter means longer.",
    "object_box": "Left: the path of the body centre during the analysis window, coloured by zone (purple "
                  "centre, blue near the walls); the grey circles are the two objects. Exploration is measured "
                  "with the nose, which this path does not show. Right: where the animal spent its time; brighter "
                  "means longer.",
    "three_chamber": "Left: the path of the body centre during the analysis window, coloured by chamber (orange "
                     "left, purple centre, blue right); the grey circles are the cups. Sniffing is measured with "
                     "the nose, which this path does not show. Right: where the animal spent its time; brighter "
                     "means longer.",
    "hole_board": "Left: the path of the body centre during the analysis window, coloured by zone (purple centre, "
                  "blue near the walls); the grey circles are the holes. Head dips are measured with the nose, "
                  "which this path does not show. Right: where the animal spent its time; brighter means longer.",
    "custom": "Left: the path of the body centre during the analysis window, coloured by zone. Right: where "
              "the animal spent its time; brighter means longer.",
    "compartments": "",
}


SOCIAL_COLOUR_WORDS = ("orange", "light blue", "yellow", "green")  # theme.ANIMAL_COLOURS in words
TILE_WIDTH = 160  # the path picture on a gallery tile
TILE_HEIGHT = 110
TILE_SPACING = 12
GROUP_TABLE_FILE = "group_table.csv"
VIDEOS_DIR = "videos"  # a folder per video inside the results folder
BEHAVIOURS_DIR = "behaviours"
README_FILE = "READ ME.txt"
DEFINITIONS_FILE = "measure_definitions.csv"
T_TRIALS_FILE = "t_maze_trials.csv"
STATUS_WORDS = {"waiting": "Not analysed yet.", "running": "Being analysed…", "cancelled": "Stopped before it finished."}


def tile_lines(card, several_animals: bool = False) -> list[str]:  # noqa: ANN001
    """The words on one gallery tile (a ``GalleryCard``): what happened to the video, in plain words."""
    if card.status == "done":
        lines = []
        if card.found_share is not None and several_animals:
            share = 100 * card.found_share  # the least-found animal's; "at least 100%" read oddly (2026-12-03)
            lines.append("Every mouse found throughout its window" if share >= 99.95 else
                         f"Every mouse found in at least {share:.1f}% of its window" if share >= 99.5 else
                         f"Every mouse found in at least {share:.0f}% of its window")
        elif card.found_share is not None:
            lines.append(f"Position found in {100 * card.found_share:.0f}% of the test")
        if card.doubtful_share is not None:
            lines.append(f"{100 * card.doubtful_share:.0f}% marked for a look")
        return lines or ["Analysed."]
    if card.status == "error":
        return [card.message or "It could not be analysed."]
    return [STATUS_WORDS.get(card.status, card.status)]


class GalleryTile(QFrame):
    """One video in the gallery; a click selects it."""

    clicked = Signal(str)

    def __init__(self, card, picture: QPixmap | None, several_animals: bool = False) -> None:  # noqa: ANN001
        super().__init__()
        self.key = card.key
        self.setObjectName("card")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedWidth(TILE_WIDTH + 24)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(4)
        self.picture = QLabel()
        self.picture.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.picture.setFixedSize(TILE_WIDTH, TILE_HEIGHT)
        if picture is not None:
            self.picture.setPixmap(picture)
        elif card.status == "done":
            self.picture.setText("Drawing…")
        lay.addWidget(self.picture)
        name = label("", "sectionTitle", wrap=False)
        name.setText(name.fontMetrics().elidedText(card.name, Qt.TextElideMode.ElideMiddle, TILE_WIDTH))
        name.setToolTip(card.name)
        lay.addWidget(name)
        who = " · ".join(x for x in (card.animal, card.group) if x)
        if who:
            lay.addWidget(label(who, "muted"))
        for line in tile_lines(card, several_animals):
            lay.addWidget(label(line, "warning" if card.status == "error" else ""))
        lay.addStretch(1)

    def mousePressEvent(self, event) -> None:  # noqa: ANN001
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self.key)
        super().mousePressEvent(event)


def format_value(value: float | None, unit: str) -> str:
    """A measure for display: rounded to suit its unit; missing values are an empty string."""
    if value is None:
        return ""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return ""
    if not math.isfinite(v):
        return ""
    return f"{v:,.{DECIMALS.get(unit, 2)}f}"


def rule_comparison(tracks, arena, definition, start_s: float | None,  # noqa: ANN001
                    share: float | None = None) -> list[tuple[str, dict[str, float | str]]]:
    """The main measures under three entry rules, same tracks: for a plus maze open- and
    closed-arm entries and open-arm time; for a Y-maze arm entries, alternation and the order of
    arm entries (text). ``share`` is the share of the body the third rule asks for (default 80%
    for a plus maze, 85% for a Y-maze)."""
    from vole.measures import ZoneRule, compute_assay

    kind = arena.kind if arena.kind in RULE_MEASURES or arena.kind == "custom" else "plus_maze"
    ids, _, _ = rule_spec(kind, definition)
    place = _ASSAY_OF_KIND[kind].place
    if share is None:
        share = _ASSAY_OF_KIND[kind].share
    depth = definition.zone_rule.entry_depth_cm if definition.zone_rule.point != "body_share" else 2.0
    depth = depth or 2.0
    rules = [
        ("Body centre crosses the line", ZoneRule(entry_depth_cm=0.0)),
        (f"Body centre at least {depth:g} cm into {place}", ZoneRule(entry_depth_cm=depth)),
        (f"At least {100 * share:.0f}% of the body in {place}", ZoneRule(point="body_share", body_share=share)),
    ]
    out = []
    base = definition.zone_rule
    for name, rule in rules:
        # keep what the assay's own rule says beyond the entry (a covered dark compartment)
        rule = replace(rule, hidden_zone=base.hidden_zone, hidden_door_cm=base.hidden_door_cm,
                       max_gap_s=base.max_gap_s)
        r = compute_assay(tracks, arena, replace(definition, zone_rule=rule), start_s=start_s)
        out.append((name, {k: r.value(k) for k in ids}))
    return out


def chosen_rule_row(entry_rule: str, entry_depth_cm: float) -> int:
    """Which row of :func:`rule_comparison` is the user's own rule: the share of the body (row 2),
    the body centre crossing the line (row 0: a depth of 0, the water maze's default) or the body
    centre some way in (row 1)."""
    if entry_rule == "share":
        return 2
    return 0 if not entry_depth_cm else 1


def scale_source(fit) -> str:  # noqa: ANN001
    """Where the scale came from, in words: "from 50 cm arms", "from a 40 cm side"."""
    size = getattr(fit, REAL_SIZE_FIELD.get(fit.kind, ""), None)
    if not size:
        return "no real size given"
    return {"open_field": f"from a {size:g} cm side", "light_dark": f"from a {size:g} cm long box",
            "object_box": f"from a {size:g} cm side", "hole_board": f"from a {size:g} cm side",
            "three_chamber": f"from a {size:g} cm long box",
            "place_preference": f"from a {size:g} cm long box",
            "zero_maze": f"from a {size:g} cm outer diameter",
            "water_maze": f"from a {size:g} cm pool", "barnes_maze": f"from a {size:g} cm table",
            "custom": f"from a {size:g} cm scale line"}.get(fit.kind, f"from {size:g} cm arms")


def has_rule_table(kind: str) -> bool:
    """Whether the test has measures compared under the three entry rules (an object box and a
    hole-board are measured with the nose, not by entries)."""
    return kind in RULE_MEASURES or kind == "custom"


def nose_from_model(tracks) -> bool:  # noqa: ANN001
    """Whether the nose of these tracks comes from a pose model or imported points, not the body outline."""
    attrs = getattr(tracks, "attrs", {}) or {}
    return "pose_model" in attrs or str(attrs.get("tracker", "")).startswith("import:")


def choice_missing(assay_id: str) -> str:
    """What is empty when the per-video choice of a test (drug-paired side, novel object ...) is not given."""
    return CHOICE_MISSING.get(assay_id, "The choice for this video is not given (Arena step), so some measures "
                                        "are empty.")


def outline_sensitivity(tracks, arena, definition, start_s: float | None,  # noqa: ANN001
                        measures: tuple[str, ...]) -> dict[str, dict[str, float]]:
    """``vole.measures.sensitivity.shift_sensitivity`` with the arena moved ``SHIFT_PX`` pixels."""
    from vole.measures.sensitivity import shift_sensitivity

    return shift_sensitivity(tracks, arena, definition, start_s=start_s, shift_px=SHIFT_PX, measures=measures)


def measure_text(result, m) -> str:  # noqa: ANN001
    """One measure of a result for display: a text measure (an order of arm entries) as its
    text, a number rounded to suit its unit."""
    if m.id in result.texts:
        return grouped(result.texts[m.id]) or NO_ENTRIES
    return format_value(result.values.get(m.id), m.unit)


def make_pictures(video: Path, index, arena, tracks, result) -> tuple[np.ndarray, np.ndarray]:  # noqa: ANN001
    """The path picture and the heat map (BGR) for one analysed video."""
    from vole.plots import result_heatmap_picture, result_path_picture
    from vole.video import VideoReader

    with VideoReader(video, index=index) as reader:
        frame = reader.read(min(PICTURE_FRAME, reader.n_frames - 1), "bgr")
    return (result_path_picture(frame, arena, tracks, result),
            result_heatmap_picture(frame, arena, tracks, result))


def social_picture(video: Path, index, arena, analysis) -> np.ndarray:  # noqa: ANN001
    """Animals sharing an arena: every animal's path over the analysis window, in its own colour (BGR)."""
    from vole.video import VideoReader

    with VideoReader(video, index=index) as reader:
        frame = reader.read(min(PICTURE_FRAME, reader.n_frames - 1), "bgr")
    return social_paths_picture(frame, arena, analysis.tracks, analysis.result.window_s)


def compartments_picture(frame: np.ndarray, arena) -> np.ndarray:  # noqa: ANN001
    """A frame of a tail-suspension video with the compartments drawn and numbered (BGR)."""
    img = frame.copy()
    for k, poly in enumerate(arena.zones.values(), start=1):
        cv2.polylines(img, [np.round(poly).astype(np.int32)], True, (0, 159, 230), 2, cv2.LINE_AA)
        x, y = poly.min(axis=0)
        cv2.putText(img, str(k), (int(x) + 8, int(y) + 34), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(img, str(k), (int(x) + 8, int(y) + 34), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2,
                    cv2.LINE_AA)
    return img


def tile_picture(video: Path, index, arena, analysis) -> np.ndarray:  # noqa: ANN001
    """The picture on a gallery tile (BGR): the path of a maze video; for tail suspension a frame
    from when every mouse has been hung, with the compartments."""
    if analysis.animal_results and arena.kind != "compartments":  # animals sharing an arena
        return social_picture(video, index, arena, analysis)
    if arena.kind != "compartments":
        return make_pictures(video, index, arena, analysis.tracks, analysis.result)[0]
    from vole.video import VideoReader

    starts = [float(r.window_s[0]) for _, r in analysis.results_by_animal]
    when = min(max(starts) + 10.0, float(index.time_s[-1]))
    with VideoReader(video, index=index) as reader:
        frame = reader.read(index.frame_at_time(when), "bgr")
    return compartments_picture(frame, arena)


def entry_lag_sentence(rule_words: str) -> str:
    """Why the software's zone changes come after the moment a person sees the animal cross."""
    return ("The software counts the animal as in a new part of the maze only once "
            f"{rule_words}, while a person presses the key as soon as the animal visibly crosses; "
            "its changes therefore come a little later than yours, and agreement close to crossings "
            "is lower by design.")


AGREEMENT_EXPLAINED = (
    "Intraclass correlation: 1 means the software and the person give the same value for every video; "
    "values near 0 mean they do not agree. Limits of agreement: the range within which 95% of the "
    "differences between the software and the person (software minus person) are expected to fall.")
AGREEMENT_HEADERS = ["Zone and quantity", "Videos", "Mean by hand", "Mean by software",
                     "Intraclass correlation\n(absolute agreement)", "Mean difference",
                     "95% limits of agreement"]
DASH = "–"


def _finite(v) -> float | None:  # noqa: ANN001
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _signed(v, digits: int = 1) -> str:  # noqa: ANN001
    f = _finite(v)
    return DASH if f is None else f"{f:+.{digits}f}"


def agreement_rows(agreement: dict, names: dict[str, str] | None = None) -> list[list[str]]:
    """The agreement across videos as table rows (text), one per zone and quantity. A value that
    is not defined (for example an intraclass correlation when nothing varies) is a dash."""
    names = names or SCORE_NAMES
    rows = []
    for lab, v in agreement["labels"].items():
        for what, key, unit in (("time", "seconds", " (s)"), ("entries", "entries", "")):
            q = v[key]
            hand = [x for x in map(_finite, q.get("manual", [])) if x is not None]
            soft = [x for x in map(_finite, q.get("automatic", [])) if x is not None]
            icc = _finite(q.get("icc_a1"))
            lo, hi = _finite(q.get("lower")), _finite(q.get("upper"))
            rows.append([
                f"{first_upper(names.get(lab, lab))}, {what}{unit}",
                str(int(agreement["n_videos"])),
                f"{sum(hand) / len(hand):.1f}" if hand else DASH,
                f"{sum(soft) / len(soft):.1f}" if soft else DASH,
                f"{icc:.2f}" if icc is not None else DASH,
                _signed(q.get("bias")),
                f"{lo:+.1f} to {hi:+.1f}" if lo is not None and hi is not None else DASH])
    return rows


def json_safe(value):  # noqa: ANN001, ANN201
    """The same structure with NaN and infinity as None (JSON has no NaN) and numpy numbers as plain ones."""
    if isinstance(value, dict):
        return {str(k): json_safe(x) for k, x in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(x) for x in value]
    if isinstance(value, (bool, str)) or value is None:
        return value
    if hasattr(value, "tolist"):
        return json_safe(value.tolist())
    if isinstance(value, (int, float)):
        return value if math.isfinite(value) else None
    return value


def track_comparison_words(tc: dict) -> str:
    """One line on how far the user's own marks are from the tracker's body centre."""
    n, m = int(tc.get("n_marks", 0)), int(tc.get("n_compared", 0))
    miss = int(tc.get("n_tracker_missing", 0))
    if m == 0:
        return (f"You marked the animal on {n} frame{'s' if n != 1 else ''}, but the tracker found no animal "
                "on any of them, so there is nothing to compare.")
    scale = _finite(tc.get("px_per_cm"))

    def dist(px) -> str:  # noqa: ANN001
        f = _finite(px)
        if f is None:
            return DASH
        return f"{f / scale:.2f} cm" if scale and scale > 0 else f"{f:.1f} pixels"

    text = (f"On the {m} frame{'s' if m != 1 else ''} you marked by hand where the tracker also found the "
            f"animal, the tracker's body centre was typically {dist(tc.get('median_px'))} from your mark "
            f"(95% of frames within {dist(tc.get('p95_px'))}, the largest {dist(tc.get('max_px'))}).")
    if miss:
        text += f" On {miss} of your marked frame{'s' if miss != 1 else ''} the tracker found no animal."
    return text


def crop_to_arena(img: np.ndarray, arena, margin: int = 16) -> np.ndarray:  # noqa: ANN001
    pts = np.concatenate(list(arena.zones.values()))
    h, w = img.shape[:2]
    x0, y0 = np.floor(pts.min(axis=0)).astype(int) - margin
    x1, y1 = np.ceil(pts.max(axis=0)).astype(int) + margin
    return img[max(y0, 0):min(y1, h), max(x0, 0):min(x1, w)]


def corrections_words(r) -> str:  # noqa: ANN001
    """One line on what the user corrected by hand in a video."""
    n = len(r.corrections)
    if not n:
        return "Nothing was corrected by hand."
    q = (r.analysis.record.get("quality") or {}) if r.analysis is not None else {}
    corrected, filled = int(q.get("corrected_frames") or 0), int(q.get("interpolated_frames") or 0)
    if corrected or filled:
        return (f"{corrected} frame{'s were' if corrected != 1 else ' was'} corrected by hand and {filled} "
                f"filled in between corrections, in the analysis window.")
    return (f"{n} correction{'s were' if n != 1 else ' was'} made by hand; none of them sets a position "
            "inside the analysis window.")


def full_methods_text(session: Session) -> str:
    """The methods paragraph from the run records, then a sentence for each behaviour found."""
    from vole.methods import methods_text

    hand = session.mouse_score_agreement() if session.has_compartments else session.score_agreement()
    text = methods_text([r.analysis.record for _, r in session.done_results()], hand)
    if session.behaviours_problem() is None and session.behaviours.results:
        extra = " ".join(session.behaviour_methods())
        if extra:
            text = f"{text}\n\n{extra}" if text else extra
    return text


def export_all(session: Session, out_dir: Path) -> list[Path]:
    """Write the measure tables and the methods text for all videos, and per video the frame
    table, run record, the two pictures and, where they exist, the corrections, the corrected
    tracks, the check of the tracking and the scoring by hand (as JSON and CSV, with the hand zone in
    the frame table and the measures from all hand scorings in scored_by_hand_measures.csv), and, when any video was scored by
    hand, the agreement across videos (hand_scoring_agreement.json). Runs off the window's thread."""
    import json

    from vole.export import (
        write_frames_csv,
        write_hand_measures_csv,
        write_hand_scoring_csv,
        write_long_csv,
        write_run_record,
        write_wide_csv,
    )
    from vole.scoring import hand_measures, zone_group_layer
    from vole.tracks import save_tracks

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    arena = session.arena()
    done = session.done_results()
    per_animal = arena.kind == "compartments" or session.is_social  # several animals in each video
    if per_animal:  # a result per animal, named "video animal"
        results = {f"{v.name} {name}": res for v, r in done for name, res in r.analysis.results_by_animal}
    else:
        results = {v.name: r.analysis.result for v, r in done}
    written = [write_long_csv(out_dir / "measures_long.csv", results),
               write_wide_csv(out_dir / "measures_wide.csv", results)]
    agreement = session.mouse_score_agreement() if arena.kind == "compartments" else session.score_agreement()
    if agreement is not None:
        target = out_dir / AGREEMENT_FILE
        target.write_text(json.dumps(json_safe(agreement), indent=1), encoding="utf-8")
        written.append(target)
    written.append(session.write_group_table(out_dir / GROUP_TABLE_FILE))
    if session.arena_kind == "t_maze":
        from vole.export import write_trials_csv

        written.append(write_trials_csv(out_dir / T_TRIALS_FILE, session.trial_rows()))
    methods = out_dir / "methods.txt"
    methods.write_text(full_methods_text(session) + "\n", encoding="utf-8")
    hand_rows: list[dict] = []
    written.append(methods)
    written.append(write_definitions(out_dir / DEFINITIONS_FILE, next(iter(results.values()), None)))
    behaviour_files = session.write_behaviour_files_in(out_dir / BEHAVIOURS_DIR)
    written.extend(behaviour_files)  # behaviours.csv, behaviour_bouts.csv, patterns (if any)
    for v, r in done:
        a = r.analysis
        stem = v.stem
        vdir = out_dir / VIDEOS_DIR / stem  # everything about one video in its own folder
        vdir.mkdir(parents=True, exist_ok=True)
        arena = session.arena(v.key) or arena  # its own fit, if the maze moved in this video
        if per_animal:  # one row per frame per animal
            from vole.export import write_immobility_frames_csv

            written.append(write_immobility_frames_csv(vdir / f"{stem}_frames.csv", a.tracks,
                                                       a.results_by_animal))
        else:
            written.append(write_frames_csv(vdir / f"{stem}_frames.csv", a.tracks, arena, a.result,
                                            manual=r.manual_score))
        written.append(write_run_record(vdir / f"{stem}_run.json", a.record))
        # the measures as they are now (corrections, a paired side given after the run)
        per_video = ({f"{v.name} {name}": res for name, res in a.results_by_animal} if per_animal
                     else {v.name: a.result})
        written.append(write_long_csv(vdir / f"{stem}_measures_long.csv", per_video))
        written.append(write_wide_csv(vdir / f"{stem}_measures_wide.csv", per_video))
        if a.corrections:
            written.append(save_tracks(a.tracks, vdir / f"{stem}_tracks_corrected.h5"))
            written.append(write_run_record(
                vdir / f"{stem}_corrections.json",
                {"format": "vole-corrections", "format_version": 1, "video": a.record["video"],
                 "corrections": [c.to_dict() for c in a.corrections]}))
        if r.validation is not None:
            written.append(write_run_record(vdir / f"{stem}_check.json", r.validation))
        if r.manual_score is not None:
            layer = r.manual_score
            target = vdir / f"{stem}_scored_by_hand.json"
            target.write_text(json.dumps(json_safe({
                "source": layer.source,
                "intervals": [{"start_s": float(s0), "stop_s": float(s1), "label": lab}
                              for s0, s1, lab in zip(layer.start_s, layer.stop_s, layer.label, strict=True)],
                "compared_with_software": r.score_comparison}), indent=1), encoding="utf-8")
            written.append(target)
            written.append(write_hand_scoring_csv(vdir / f"{stem}_scored_by_hand.csv", layer))
            labels = [b.label for b in session.scoring_scheme().behaviours]
            hand_rows += [{"video": v.name, **row} for row in hand_measures(
                layer, zone_group_layer(a.result, arena), labels, tuple(a.result.window_s))]
        if r.explore_score is not None:
            _explore_hand_files(session, v, r, vdir, written)
        for k, layer in sorted(r.mouse_scores.items()):  # compartment tests: each mouse still or moving by hand
            hand_rows += _mouse_hand_rows(session, v, r, k, layer, vdir, written)
        if r.manual_tracks is not None:
            written.append(save_tracks(r.manual_tracks, vdir / f"{stem}_tracked_by_hand.h5"))
            if r.track_comparison is not None:
                written.append(write_run_record(vdir / f"{stem}_tracked_by_hand.json", r.track_comparison))
        if arena.kind == "compartments":
            continue  # no path or heat map: the mice hang in place
        if session.is_social:  # every animal's path in one picture
            pictures = (("paths", social_picture(v.path, v.index, arena, a)),)
        else:
            path_img, heat_img = make_pictures(v.path, v.index, arena, a.tracks, a.result)
            pictures = (("path", path_img), ("heatmap", heat_img))
        for suffix, img in pictures:
            target = vdir / f"{stem}_{suffix}.png"
            ok, buf = cv2.imencode(".png", img)
            if not ok:
                raise OSError(f"the picture {target.name} could not be encoded")
            target.write_bytes(buf.tobytes())
            written.append(target)
    if hand_rows:
        written.append(write_hand_measures_csv(out_dir / HAND_MEASURES_FILE, hand_rows))
    written.append(write_readme(out_dir, written, session))
    return written


def write_definitions(path: Path, result) -> Path:  # noqa: ANN001 - AssayResult | None
    """Every measure's column title, plain definition and source, one row each."""
    import csv

    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["measure", "column in the tables", "unit", "definition", "source"])
        if result is not None:
            for m in result.definition.measures:
                w.writerow([m.label, f"{m.label} ({m.unit})" if m.unit else m.label, m.unit, m.definition,
                            m.citation])
    return path


README_LINES = (
    ("group_table.csv", "Start here: one row per animal with its group, every measure, then the mean, SD and n "
                        "of each group. Opens in Excel."),
    ("measures_wide.csv", "One row per video (or animal), one column per measure."),
    ("measures_long.csv", "One row per video and measure, with its definition: the shape statistics programs "
                          "such as R and SPSS like."),
    (DEFINITIONS_FILE, "What each measure means and where its definition comes from."),
    ("methods.txt", "A methods paragraph written from the settings used; check it before using it."),
    (AGREEMENT_FILE, "How your scoring by hand agrees with the software across videos."),
    ("scored_by_hand_measures.csv", "The measures from your scoring by hand, beside the software's."),
    (T_TRIALS_FILE, "T-maze: one row per animal over its trial videos."),
    (VIDEOS_DIR + "/", "A folder per video: the frame-by-frame table (_frames.csv), the path and heat map "
                       "pictures, the run record (_run.json: every setting, to repeat the analysis), and where "
                       "they exist the check of the tracking, your corrections and your scoring by hand."),
    (BEHAVIOURS_DIR + "/", "Behaviours found in the Behaviours window: time and bouts per video, every bout, "
                           "and the patterns found without labels."),
    ("vole_files/", "Vole's own working files (the analysis queue, tracks, caches). Leave them: they let Vole "
                    "reuse finished analyses and open this work again."),
    ("vole_session.json", "Your saved work: open it from the Videos step to carry on."),
)


def write_readme(out_dir: Path, written: list[Path], session: Session) -> Path:
    """A plain-text guide to the results folder: what each file there is."""
    import datetime

    present = {p.name for p in written} | {p.name for p in Path(out_dir).iterdir()}
    lines = ["Results of Vole, rodent behaviour analysis", "",
             f"Test: {session.assay.title}. Videos: {len(session.done_results())}. "
             f"Exported {datetime.datetime.now():%Y-%m-%d %H:%M}.", "",
             "What is in this folder:", ""]
    for name, words in README_LINES:
        if name.rstrip("/") in present:
            lines += [f"  {name}", f"      {words}", ""]
    target = Path(out_dir) / README_FILE
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


def _explore_hand_files(session: Session, v, r, out_dir: Path, written: list) -> None:  # noqa: ANN001
    """Write the hand scoring of exploration (one row per stretch, and as JSON beside the software's
    comparison over the stretch scored)."""
    import json

    from vole.export import write_hand_scoring_csv

    layer, stem = r.explore_score, v.stem
    target = out_dir / f"{stem}_exploration_by_hand.json"
    target.write_text(json.dumps(json_safe({
        "source": layer.source,
        "intervals": [{"start_s": float(s0), "stop_s": float(s1), "label": lab}
                      for s0, s1, lab in zip(layer.start_s, layer.stop_s, layer.label, strict=True)],
        "compared_with_software": session.exploration_comparison(v.key)}), indent=1), encoding="utf-8")
    written.append(target)
    written.append(write_hand_scoring_csv(out_dir / f"{stem}_exploration_by_hand.csv", layer))


def _mouse_hand_rows(session: Session, v, r, k: int, layer, out_dir: Path, written: list) -> list[dict]:  # noqa: ANN001
    """Write one mouse's hand scoring (still or moving) and return its measures beside the software's
    over the stretch scored: seconds still and moving, and how often each began."""
    import json

    from vole.export import write_hand_scoring_csv
    from vole.scoring import IMMOBILE, MOBILE, hand_measures, immobility_layer

    by_animal = r.analysis.results_by_animal
    if k >= len(by_animal):
        return []
    name, res = by_animal[k]
    imm = session.immobility_of(v.key, k)
    if imm is None:
        return []
    tracks = r.analysis.tracks
    stem = f"{v.stem}_{safe_name(name)}"
    written.append(write_hand_scoring_csv(out_dir / f"{stem}_scored_by_hand.csv", layer))
    target = out_dir / f"{stem}_scored_by_hand.json"
    target.write_text(json.dumps(json_safe({
        "mouse": name, "source": layer.source,
        "intervals": [{"start_s": float(s0), "stop_s": float(s1), "label": lab}
                      for s0, s1, lab in zip(layer.start_s, layer.stop_s, layer.label, strict=True)],
        "compared_with_software": r.mouse_comparisons.get(k)}), indent=1), encoding="utf-8")
    written.append(target)
    automatic = immobility_layer(tracks.time_s, imm.known, imm.immobile, tuple(res.window_s))
    return [{"video": f"{v.name} {name}", **row}
            for row in hand_measures(layer, automatic, [IMMOBILE, MOBILE], tuple(res.window_s))]


def safe_name(text: str) -> str:
    """A mouse's name made safe for a file name."""
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in str(text)) or "mouse"


class ResultsPage(Page):
    def __init__(self, session: Session) -> None:
        super().__init__("Results", "The measures for each video. Point at a measure to see exactly how it "
                                    "is defined. Export saves everything for Excel, Prism or R.")
        self.session = session
        self.key: str | None = None
        self._pictures: dict[str, tuple] = {}
        self._comparisons_running: set[str] = set()
        self._sensitivity: dict[str, dict] = {}  # per video: how the numbers move with the maze outline
        self._sensitivity_running: set[str] = set()

        top = QHBoxLayout()
        top.addWidget(label("Video", "sectionTitle", wrap=False))
        self.chooser = VideoChooser()
        self.chooser.combo.currentIndexChanged.connect(lambda _: self._show())
        top.addWidget(self.chooser, 1)
        top.addSpacing(20)
        self.export_button = QPushButton("Export results")
        self.export_button.setObjectName("primary")
        self.export_button.clicked.connect(self.export)
        self.open_button = QPushButton("Open folder")
        self.open_button.clicked.connect(self.open_folder)
        self.behaviours_button = QPushButton("Find behaviours…")
        self.behaviours_button.setToolTip("Head dips, grooming, rearing or behaviours you teach, on every video")
        self.behaviours_button.clicked.connect(self.open_behaviours)
        top.addWidget(self.behaviours_button)
        top.addWidget(self.open_button)
        top.addWidget(self.export_button)
        self.body_layout.addLayout(top)
        self.behaviours_words = label("", "muted")  # why behaviours cannot be found for this study
        self.behaviours_words.setVisible(False)
        self.body_layout.addWidget(self.behaviours_words)
        self.behaviours_window = None

        gallery, gl = card()
        head = QHBoxLayout()
        head.addWidget(label("All videos, the ones to look at first on the left", "sectionTitle"), 1)
        self.group_button = QPushButton("Save the group table…")
        self.group_button.setToolTip("One table with a row per animal, and the mean of each group")
        self.group_button.clicked.connect(self.save_group_table)
        head.addWidget(self.group_button)
        gl.addLayout(head)
        self.tiles = QWidget()
        self.tiles_layout = QGridLayout(self.tiles)
        self.tiles_layout.setContentsMargins(0, 0, 0, 0)
        self.tiles_layout.setSpacing(TILE_SPACING)
        self.tiles_layout.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        gl.addWidget(self.tiles)
        gl.addWidget(label("Click a video to see its numbers below.", "muted"))
        self.gallery_card = gallery
        self.tile_widgets: list[GalleryTile] = []
        self._tile_pictures: dict[str, QPixmap] = {}
        self._tile_running: set[str] = set()
        self.body_layout.addWidget(gallery)

        self.contacts_warning = label("", "warning")  # animals sharing an arena: contacts still to check
        f = self.contacts_warning.font()
        f.setBold(True)
        self.contacts_warning.setFont(f)
        self.contacts_warning.setVisible(False)
        self.body_layout.addWidget(self.contacts_warning)
        self.warning = label("", "warning")
        self.warning.setVisible(False)
        self.body_layout.addWidget(self.warning)

        row = QBoxLayout(QBoxLayout.Direction.LeftToRight)
        self.measures_row = row
        row.setSpacing(14)
        measures, ml = card()
        ml.addWidget(label("Measures", "sectionTitle"))
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Measure", "Value", "Unit"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setShowGrid(False)
        self.table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        head = self.table.horizontalHeader()
        head.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        head.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        head.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        head.setSectionResizeMode(1, QHeaderView.ResizeMode.Interactive)  # sized in _show: long text wraps
        self.table.setWordWrap(True)
        self.table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.table.itemSelectionChanged.connect(self._explain)
        self._table_mice = 0  # 0: the usual three columns; else one column per mouse (tail suspension)
        self._row_tips: list[tuple[str, str]] | None = None  # the social test: each row's title and definition
        ml.addWidget(self.table)
        self.explain = label("Select a measure to see its definition.", "muted")
        self.explain.setMinimumHeight(60)
        ml.addWidget(self.explain)
        ml.addStretch(1)
        row.addWidget(measures, 5)

        pics, pl = card()
        self.pictures_title = label("Path and time spent", "sectionTitle")
        pl.addWidget(self.pictures_title)
        pr = QHBoxLayout()
        self.path_pic = QLabel()
        self.heat_pic = QLabel()
        for pic in (self.path_pic, self.heat_pic):
            pic.setAlignment(Qt.AlignmentFlag.AlignCenter)
            pic.setMinimumSize(260, 200)
            pr.addWidget(pic, 1)
        pl.addLayout(pr)
        self.path_words = label(PATH_WORDS["plus_maze"], "muted")
        pl.addWidget(self.path_words)
        pl.addSpacing(8)
        pl.addWidget(label("Settings behind these numbers", "sectionTitle"))
        self.notes = label("", "muted")
        pl.addWidget(self.notes)
        pl.addStretch(1)
        row.addWidget(pics, 6)
        self.body_layout.addLayout(row)

        checked, cl = card()
        self.checked_title = label("Was the tracking checked?", "sectionTitle")
        cl.addWidget(self.checked_title)
        self.check_words = label("", "")
        cl.addWidget(self.check_words)
        self.check_warnings = QWidget()
        self.check_warnings_layout = QVBoxLayout(self.check_warnings)
        self.check_warnings_layout.setContentsMargins(0, 0, 0, 0)
        self.check_warnings_layout.setSpacing(8)
        cl.addWidget(self.check_warnings)
        self.corrections_line = label("", "muted")
        cl.addWidget(self.corrections_line)
        self.score_line = label("", "")
        cl.addWidget(self.score_line)
        self.score_lag = label("", "muted")
        cl.addWidget(self.score_lag)
        self.track_line = label("", "")
        cl.addWidget(self.track_line)
        self.body_layout.addWidget(checked)
        self.body_layout.addWidget(self._agreement_card())

        rules, rl = card()
        rl.addWidget(label("How the entry rule changes these numbers", "sectionTitle"))
        rl.addWidget(label("The same tracking, scored three ways. The rule you chose is marked.", "muted"))
        self.rules_table = QTableWidget(3, 4)
        self.rules_table.setHorizontalHeaderLabels(RULE_HEADERS["plus_maze"])
        self.rules_table.setWordWrap(True)
        self.rules_table.verticalHeader().setVisible(False)
        self.rules_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.rules_table.setShowGrid(False)
        self.rules_table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.rules_table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        rh = self.rules_table.horizontalHeader()
        rh.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for c in (1, 2, 3):
            rh.setSectionResizeMode(c, QHeaderView.ResizeMode.ResizeToContents)
        rl.addWidget(self.rules_table)
        self.rules_card = rules
        self.body_layout.addWidget(rules)

        self.shift_card = self._shift_card()
        self.body_layout.addWidget(self.shift_card)
        self.body_layout.addWidget(self._methods_card())
        self.body_layout.addStretch(1)

        self.status = label("", "muted")
        self.bar.addWidget(self.status, 1)
        session.changed.connect(self._session_changed)

    def _agreement_card(self) -> QWidget:
        box, al = card()
        al.addWidget(label("Agreement with scoring by hand", "sectionTitle"))
        self.agreement_words = label("", "")
        al.addWidget(self.agreement_words)
        self.agreement_table = QTableWidget(0, len(AGREEMENT_HEADERS))
        self.agreement_table.setHorizontalHeaderLabels(AGREEMENT_HEADERS)
        self.agreement_table.verticalHeader().setVisible(False)
        self.agreement_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.agreement_table.setShowGrid(False)
        self.agreement_table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.agreement_table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.agreement_table.setWordWrap(True)
        ah = self.agreement_table.horizontalHeader()
        ah.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for c in range(1, len(AGREEMENT_HEADERS)):
            ah.setSectionResizeMode(c, QHeaderView.ResizeMode.ResizeToContents)
        ah.setMaximumSectionSize(200)
        al.addWidget(self.agreement_table)
        self.agreement_explained = label(AGREEMENT_EXPLAINED, "muted")
        al.addWidget(self.agreement_explained)
        self.agreement_lag = label("", "muted")
        al.addWidget(self.agreement_lag)
        self.agreement_card = box
        box.setVisible(False)
        return box

    def _show_agreement(self) -> None:
        from vole.scoring import MIN_VIDEOS_FOR_AGREEMENT, agreement_across_words

        agreement = self.session.score_agreement()
        self.agreement_card.setVisible(agreement is not None)
        if agreement is None:
            return
        names = self.session.zone_words()
        self.agreement_words.setText(arm_letters(agreement_across_words(agreement, names)))
        enough = int(agreement["n_videos"]) >= MIN_VIDEOS_FOR_AGREEMENT
        rows = agreement_rows(agreement, names) if enough else []
        self.agreement_table.setRowCount(len(rows))
        for i, row in enumerate(rows):
            for c, text in enumerate(row):
                item = QTableWidgetItem(text)
                if c:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.agreement_table.setItem(i, c, item)
        self.agreement_table.setVisible(enough)
        self.agreement_explained.setVisible(enough)
        if enough:
            self._fit_table(self.agreement_table)
        self.agreement_lag.setText(entry_lag_sentence(self.session.entry_rule_words()))

    def _shift_card(self) -> QWidget:
        box, sl = card()
        sl.addWidget(label("How much the numbers depend on where the outline was drawn", "sectionTitle"))
        self.shift_table = QTableWidget(len(SHIFT_MEASURES), 3)
        self.shift_table.setHorizontalHeaderLabels(
            ["Measure", "As drawn", f"If the outline were {SHIFT_PX:g} pixels off (smallest – largest)"])
        self.shift_table.verticalHeader().setVisible(False)
        self.shift_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.shift_table.setShowGrid(False)
        self.shift_table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.shift_table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        sh = self.shift_table.horizontalHeader()
        sh.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for c in (1, 2):
            sh.setSectionResizeMode(c, QHeaderView.ResizeMode.ResizeToContents)
        sl.addWidget(self.shift_table)
        sl.addWidget(label(f"Nobody places an outline to the pixel. The same tracking was scored again "
                           f"with the outline moved {SHIFT_PX:g} pixels left, right, up and down: the range "
                           "shows how much of each number rests on where the outline was drawn.", "muted"))
        return box

    def _methods_card(self) -> QWidget:
        box, ml = card()
        head = QHBoxLayout()
        head.addWidget(label("Methods text", "sectionTitle"), 1)
        self.copy_button = QPushButton("Copy")
        self.copy_button.setToolTip("Copy the methods text to paste it into your manuscript")
        self.copy_button.clicked.connect(self.copy_methods)
        head.addWidget(self.copy_button)
        ml.addLayout(head)
        self.methods = QPlainTextEdit()
        self.methods.setReadOnly(True)
        self.methods.setMinimumHeight(150)
        self.methods.setMaximumHeight(210)
        ml.addWidget(self.methods)
        ml.addWidget(label("Check and edit this before using it. Export also saves it as methods.txt.", "muted"))
        return box

    def copy_methods(self) -> None:
        QGuiApplication.clipboard().setText(self.methods.toPlainText())
        self.status.setText("The methods text is copied; paste it where you need it.")

    # ------------------------------------------------------------------ showing
    def _show_behaviours_button(self) -> None:
        problem = self.session.behaviours_problem()
        self.behaviours_button.setVisible(problem is None)
        self.behaviours_words.setText(problem or "")
        self.behaviours_words.setVisible(problem is not None and bool(self.session.done_results()))

    def open_behaviours(self) -> None:
        """The Behaviours window (one, kept while the page lives)."""
        if self.session.behaviours_problem() is not None:
            return
        from .behaviours_window import BehavioursWindow

        if self.behaviours_window is None:
            self.behaviours_window = BehavioursWindow(self.session, self)
        self.behaviours_window.refresh()
        self.behaviours_window.show()
        self.behaviours_window.raise_()
        self.behaviours_window.activateWindow()

    def refresh(self) -> None:
        self._show_behaviours_button()
        self.chooser.set_items([(v.key, v.name) for v, _ in self.session.done_results()])
        self._show_gallery()
        self._show()
        folder = self.session.out_dir
        self.status.setText(f"Results folder: {folder}" if folder else "")

    def _session_changed(self, what: str) -> None:
        if what == "subjects" and self.isVisible():
            self._show_gallery()
        elif what in ("measures", "results", "assay", "fit"):
            self._pictures.clear()
            self._tile_pictures.clear()
            self._sensitivity.clear()
            if self.isVisible():
                self._show_gallery()
                self._show()
        elif what in ("validation", "manual") and self.isVisible():
            self._show()  # the tracks are the same: only the words about the check change
        elif what == "behaviours" and self.isVisible():
            self._show_methods()

    def _show(self) -> None:
        key = self.chooser.key()
        self.key = key
        r = self.session.results.get(key) if key else None
        entry = self.session.video(key) if key else None
        tst = self.session.has_compartments
        social = self.session.is_social
        self._set_layout_for(tst, social)
        self._row_tips = None
        self.table.clearSpans()
        self.contacts_warning.setVisible(False)
        if tst or social:
            self.agreement_card.setVisible(False)
        else:
            self._show_agreement()
        if r is None or r.analysis is None or entry is None:
            self.table.setRowCount(0)
            self.methods.setPlainText("")
            return
        if tst:
            self._show_tst(r)
            return
        if social:
            self._show_social(key, entry, r)
            return
        result = r.analysis.result
        measures = result.definition.measures
        self.table.setRowCount(len(measures))
        for i, m in enumerate(measures):
            tip = m.definition + (f"\n\nSource: {m.citation}" if m.citation else "")
            for c, text in enumerate((m.label, measure_text(result, m), m.unit)):
                item = QTableWidgetItem(text)
                item.setToolTip(tip)
                if c == 1:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.table.setItem(i, c, item)
        # the value column fits its numbers; a long order of arm entries wraps inside it
        self.table.setColumnWidth(1, min(max(self.table.sizeHintForColumn(1), 60), 170))
        self.table.resizeRowsToContents()
        height = self.table.horizontalHeader().height() + sum(
            self.table.rowHeight(i) for i in range(self.table.rowCount())) + 4
        self.table.setFixedHeight(height)

        warnings = list(result.warnings)
        if "arm_sequence" in result.texts:  # a Y-maze
            warnings.append(Y_NOT_VALIDATED)
        imported = r.analysis is not None and str(r.analysis.tracks.attrs.get("tracker", "")).startswith("import:")
        if imported:
            src = r.analysis.tracks.attrs.get("tracker", "")[len("import:"):]
            warnings.append(f"The positions come from {src} ({r.analysis.tracks.attrs.get('import_file', 'a file')}), "
                            "not from Vole's tracking, so how well Vole's tracking was checked does not apply: "
                            f"how good these numbers are depends on the {src} model. Look at the path picture.")
        elif self.session.arena_kind in ("zero_maze", "water_maze", "place_preference", "barnes_maze", "t_maze",
                                         *NOSE_KINDS):
            warnings.append(NOT_CHECKED_ON_VIDEO)
        elif self.session.arena_kind == "open_field":
            warnings.append(OF_CHECKED_ON_VIDEO)
        elif self.session.arena_kind == "light_dark":
            warnings.append(LD_CHECKED_ON_VIDEO)
        if self.session.arena_kind == "t_maze":
            warnings.append(T_TRIALS)
        barnes_holes = self.session.arena_kind == "barnes_maze" and bool(
            getattr(self.session.fit, "holes", 0))
        if self.session.arena_kind in NOSE_KINDS or barnes_holes:
            from vole.measures.engine import nose_source_warning

            tracks = r.analysis.tracks
            if not nose_from_model(tracks):
                if not any("nose comes from the outline" in w for w in warnings):
                    warnings.append(NOSE_FROM_OUTLINE)
            elif "pose_model" in tracks.attrs:
                msg = nose_source_warning(tracks)
                if msg and msg not in warnings:
                    warnings.append(msg)
        if self.session.arena_kind in SIDE_CHOICES and entry is not None and not entry.paired_side:
            warnings.insert(0, choice_missing(self.session.assay.id))
        if self.session.arena_kind == "light_dark":
            warnings.append(LD_HIDDEN)
        missing, _ = window_quality(r)
        w = not_found_warning(missing)
        if w:
            warnings.insert(0, w)
        self.warning.setText("\n".join(warnings))
        self.warning.setVisible(bool(warnings))
        w0, w1 = result.window_s
        s = self.session
        self.notes.setText(
            f"Analysis window: {w0:.2f} s to {w1:.2f} s of the video ({s.duration_words()}).\n"
            f"An entry counts when {s.entry_rule_words()}.\n"
            f"Scale: {s.px_per_cm(self.key) or 0.0:.2f} pixels per cm, {s.scale_words() or scale_source(s.fit_for(self.key))}.\n"
            f"{result.definition.notes}")
        self.path_words.setText(PATH_WORDS[s.arena_kind])
        self._show_pictures(key, entry, r)
        self.rules_card.setVisible(has_rule_table(s.arena_kind))
        if has_rule_table(s.arena_kind):
            self._show_rules(key, r)
        self._show_check(r)
        self._show_shift(key, r)
        self._show_methods()

    # ------------------------------------------------------------------ tail suspension
    def _set_layout_for(self, tst: bool, social: bool = False) -> None:
        """Show the cards that suit the chosen test: mazes have pictures, entry rules and the
        effect of the arena's place; tail suspension has none of these; animals sharing an arena
        have one picture of every animal's path."""
        several = tst or social
        self.pictures_title.setText("Paths" if social else "Path and time spent")
        for w in (self.path_pic, self.path_words, self.pictures_title):
            w.setVisible(not tst)
        self.heat_pic.setVisible(not several)
        self.rules_card.setVisible(not several)
        self.shift_card.setVisible(not several)
        self.checked_title.setText("Was the immobility setting checked?" if tst else
                                   "Were the names checked?" if social else "Was the tracking checked?")
        # one column per animal needs the width: the settings go below the table, not beside it
        row = self.measures_row
        row.setDirection(QBoxLayout.Direction.TopToBottom if several else QBoxLayout.Direction.LeftToRight)
        row.setStretch(0, 0 if several else 5)
        row.setStretch(1, 0 if several else 6)
        if social:
            for w in (self.score_line, self.score_lag, self.track_line):
                w.setVisible(False)
            self.check_warnings.setVisible(False)
            self.corrections_line.setVisible(True)
        elif tst:
            for w in (self.corrections_line, self.score_line, self.score_lag, self.track_line):
                w.setVisible(False)
            self.check_warnings.setVisible(False)
        else:
            self.corrections_line.setVisible(True)
            self._table_columns([])

    def _table_columns(self, names: list[str]) -> None:
        """The measures table: Measure, Value, Unit for one animal; Measure, one column per mouse,
        Unit for tail suspension."""
        if self._table_mice == len(names) and (self.table.columnCount() == (3 if not names else 2 + len(names))):
            return
        self._table_mice = len(names)
        head = self.table.horizontalHeader()
        if not names:
            self.table.setColumnCount(3)
            self.table.setHorizontalHeaderLabels(["Measure", "Value", "Unit"])
            head.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
            head.setSectionResizeMode(1, QHeaderView.ResizeMode.Interactive)
            head.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
            return
        n = len(names)
        self.table.setColumnCount(n + 2)
        self.table.setHorizontalHeaderLabels(["Measure", *names, "Unit"])
        head.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for c in range(1, n + 1):
            head.setSectionResizeMode(c, QHeaderView.ResizeMode.ResizeToContents)
        head.setSectionResizeMode(n + 1, QHeaderView.ResizeMode.ResizeToContents)

    def _tst_extra_rows(self, r) -> list[tuple[str, list[str], str, str]]:  # noqa: ANN001
        """Rows below the measures: each mouse's window and the share of it with the mouse found."""
        animals = r.analysis.record.get("animals") or []
        windows, found = [], []
        for k, (_, res) in enumerate(r.analysis.results_by_animal):
            windows.append(f"{res.window_s[0]:.1f}–{res.window_s[1]:.1f}")
            share = (animals[k]["quality"].get("found_share") if k < len(animals) else None)
            found.append(f"{100 * share:.1f}" if share is not None else "")
        return [("Window measured", windows, "s of video",
                 "From the moment the mouse had been in view for 5 s without a break, for the length of the "
                 "test (or to the end of the video if that comes first). Each mouse has its own start."),
                ("Mouse found in the window", found, "% of the window",
                 "The share of the window, by time, in which the mouse was found. The rest could not be "
                 "scored.")]

    def _show_tst(self, r) -> None:  # noqa: ANN001
        by_animal = r.analysis.results_by_animal
        names = [n for n, _ in by_animal]
        self._table_columns(names)
        measures = by_animal[0][1].definition.measures
        extra = self._tst_extra_rows(r)
        self.table.setRowCount(len(measures) + len(extra))
        right = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        for i, m in enumerate(measures):
            tip = m.definition + (f"\n\nSource: {m.citation}" if m.citation else "")
            cells = [m.label, *(measure_text(res, m) for _, res in by_animal), m.unit]
            for c, text in enumerate(cells):
                item = QTableWidgetItem(text)
                item.setToolTip(tip)
                if 0 < c <= len(names):
                    item.setTextAlignment(right)
                self.table.setItem(i, c, item)
        for j, (title, values, unit, tip) in enumerate(extra):
            for c, text in enumerate([title, *values, unit]):
                item = QTableWidgetItem(text)
                item.setToolTip(tip)
                if 0 < c <= len(names):
                    item.setTextAlignment(right)
                self.table.setItem(len(measures) + j, c, item)
        self._fit_table(self.table)

        warnings = []
        animals = r.analysis.record.get("animals") or []
        for k, (name, res) in enumerate(by_animal):
            warnings += [f"{name}: {w}" for w in plain_warnings(res)]
            share = animals[k]["quality"].get("found_share") if k < len(animals) else None
            if share is not None and share < 1 - 0.05:
                warnings.append(f"{name}: the mouse was not found in {100 * (1 - share):.1f}% of its window. "
                                "Do not use these results until you have looked at the tracking (Review step).")
        self.warning.setText("\n".join(warnings))
        self.warning.setVisible(bool(warnings))
        s = self.session
        rule = s.immobility_rule
        self.notes.setText(
            f"Each mouse is measured for {s.duration_words(s.assay.placed).replace('is ', 'was ')} (it had "
            "been in view for 5 s without a break), or to the end of the video if that comes first.\n"
            f"{s.assay.still.capitalize()}: less than {rule.threshold:g} of the body changes per second, averaged over "
            f"{rule.smooth_s:g} s; stretches shorter than {rule.min_bout_s:g} s count as movement.")
        self.check_words.setText(checked_words(s.assay))
        self._show_methods()

    # ------------------------------------------------------------------ animals sharing an arena
    def _show_social(self, key: str, entry, r) -> None:  # noqa: ANN001
        """One column per animal: the measures that do not depend on which animal is which, shown once,
        apart from those that do; the contacts still to check above everything."""
        by_animal = r.analysis.results_by_animal
        names = [n for n, _ in by_animal]
        n = len(names)
        self._table_columns(names)
        measures = by_animal[0][1].definition.measures
        group = [m for m in measures if m.id in SOCIAL_GROUP_MEASURES]
        named = [m for m in measures if m.id not in SOCIAL_GROUP_MEASURES]
        animals = r.analysis.record.get("animals") or []
        found = []
        for k in range(n):
            share = (animals[k].get("quality") or {}).get("found_share") if k < len(animals) else None
            found.append(f"{100 * share:.1f}" if share is not None else "")
        right = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        centre = Qt.AlignmentFlag.AlignCenter
        rows: list = [("head", SOCIAL_GROUP_WORDS), *(("group", m) for m in group),
                      ("head", SOCIAL_NAMED_WORDS), *(("named", m) for m in named), ("found", None)]
        self.table.clearSpans()
        self.table.setRowCount(len(rows))
        tips: list[tuple[str, str]] = []
        for i, (kind, what) in enumerate(rows):
            if kind == "head":
                item = QTableWidgetItem(what)
                f = item.font()
                f.setBold(True)
                item.setFont(f)
                item.setFlags(Qt.ItemFlag.ItemIsEnabled)
                item.setBackground(self.palette().alternateBase())
                self.table.setItem(i, 0, item)
                for c in range(1, n + 2):
                    self.table.setItem(i, c, QTableWidgetItem(""))
                self.table.setSpan(i, 0, 1, n + 2)
                tips.append((what, "The measures below " + what[0].lower() + what[1:] + "."))
                continue
            if kind == "found":
                title, unit = "Animal found in the window", "% of the window"
                tip = ("The share of the analysis window, by time, in which the animal was found. The rest "
                       "could not be scored.")
                cells = [title, *found, unit]
            else:
                m = what
                title, unit = m.label, m.unit
                tip = m.definition + (f"\n\nSource: {m.citation}" if m.citation else "")
                if kind == "group":  # the same for every animal: shown once, across the animals' columns
                    cells = [m.label, measure_text(by_animal[0][1], m), *[""] * (n - 1), m.unit]
                else:
                    cells = [m.label, *(measure_text(res, m) for _, res in by_animal), m.unit]
            for c, text in enumerate(cells):
                item = QTableWidgetItem(text)
                item.setToolTip(tip)
                if 0 < c <= n:
                    item.setTextAlignment(centre if kind == "group" else right)
                self.table.setItem(i, c, item)
            if kind == "group" and n > 1:
                self.table.setSpan(i, 1, 1, n)
            tips.append((title, tip if kind == "found" else what.definition + (
                f"<br><span style='color:gray'>Source: {what.citation}</span>" if what.citation else "")))
        self._row_tips = tips
        head = self.table.horizontalHeader()
        for c in range(1, n + 1):  # room for the numbers under each name, and for the group values across them
            head.setSectionResizeMode(c, QHeaderView.ResizeMode.Fixed)
            self.table.setColumnWidth(c, max(96, self.table.sizeHintForColumn(c) + 16))
        self._table_mice = -1  # these widths are the social test's: the next test sets its own columns
        self._fit_table(self.table)

        s = self.session
        left = s.contacts_to_check(key)
        listed = sum(1 for c in s.contacts(key) if c["listed"])
        if left:
            self.contacts_warning.setText(
                f"{left} contact{'s' if left != 1 else ''} after which the animals' names may have been exchanged "
                f"{'are' if left != 1 else 'is'} still to check on the Review step. Until then, the measures that "
                "depend on the names may belong to the wrong animal.")
        self.contacts_warning.setVisible(bool(left))
        warnings: list[str] = []
        for _, res in by_animal:  # the contacts are said above; the same words for every animal once
            for w in res.warnings:
                if "still to be checked on the Review step" in w or w in warnings:
                    continue
                warnings.append(w)
        for k, name in enumerate(names):
            share = (animals[k].get("quality") or {}).get("found_share") if k < len(animals) else None
            if share is not None and share < 1 - 0.05:
                warnings.append(f"{name} was not found in {100 * (1 - share):.1f}% of the analysis window. Do not "
                                "use these results until you have looked at the tracking (Review step).")
        self.warning.setText("\n".join(warnings))
        self.warning.setVisible(bool(warnings))
        w0, w1 = by_animal[0][1].window_s
        self.notes.setText(
            f"Analysis window: {w0:.2f} s to {w1:.2f} s of the video ({s.duration_words()}).\n"
            f"Animals in the arena: {n} ({', '.join(names)}).\n"
            f"Scale: {s.px_per_cm(self.key) or 0.0:.2f} pixels per cm, {s.scale_words() or scale_source(s.fit_for(self.key))}.\n"
            f"{by_animal[0][1].definition.notes}")
        self.pictures_title.setText("Paths")
        self.path_words.setText("The path of each animal's body centre during the analysis window, in its own "
                                "colour: " + ", ".join(f"{nm} {SOCIAL_COLOUR_WORDS[k % len(SOCIAL_COLOUR_WORDS)]}"
                                                       for k, nm in enumerate(names)) + ".")
        self._show_pictures(key, entry, r)
        self.check_words.setText(SOCIAL_CHECKED)
        answered = listed - left
        self.corrections_line.setText(
            "No contact needed checking." if not listed else
            f"You have checked {answered} of the {listed} listed contact{'s' if listed != 1 else ''} on the "
            "Review step.")
        self._show_methods()

    # ------------------------------------------------------------------ gallery
    def _show_gallery(self) -> None:
        """One tile per video, worst first; pictures of the finished ones are drawn in the background."""
        cards = self.session.gallery()
        self.gallery_card.setVisible(bool(cards))
        for w in self.tile_widgets:
            self.tiles_layout.removeWidget(w)
            w.hide()
            w.deleteLater()
        self.tile_widgets = []
        for c in cards:
            tile = GalleryTile(c, self._tile_pictures.get(c.key),
                               self.session.has_compartments or self.session.is_social)
            tile.clicked.connect(self.select_video)
            self.tile_widgets.append(tile)
        self._place_tiles()
        self._draw_tile_pictures([c.key for c in cards if c.status == "done" and c.key not in self._tile_pictures])

    def _place_tiles(self) -> None:
        width = max(self.tiles.width(), self.body.width() - 100, TILE_WIDTH)
        columns = max(1, (width + TILE_SPACING) // (TILE_WIDTH + 24 + TILE_SPACING))
        for i, tile in enumerate(self.tile_widgets):
            self.tiles_layout.addWidget(tile, i // columns, i % columns)
            tile.show()
        self._tile_columns = columns

    def resizeEvent(self, event) -> None:  # noqa: ANN001
        super().resizeEvent(event)
        if self.tile_widgets:
            width = max(self.body.width() - 100, TILE_WIDTH)
            if max(1, (width + TILE_SPACING) // (TILE_WIDTH + 24 + TILE_SPACING)) != getattr(self, "_tile_columns", 0):
                self._place_tiles()

    def select_video(self, key: str) -> None:
        """Show this video in the rest of the page (a video that did not finish has no numbers to show)."""
        i = self.chooser.combo.findData(key)
        if i >= 0:
            self.chooser.combo.setCurrentIndex(i)

    def _draw_tile_pictures(self, keys: list[str]) -> None:
        keys = [k for k in keys if k not in self._tile_running]
        if not keys:
            return
        self._tile_running.update(keys)
        arena = self.session.arena()
        arenas = {k: self.session.arena(k) for k in keys}
        jobs = []
        for k in keys:
            entry, r = self.session.video(k), self.session.results.get(k)
            if entry is not None and r is not None and r.analysis is not None:
                jobs.append((k, entry.path, entry.index, r.analysis))

        def work():
            out = {}
            for k, path, index, analysis in jobs:
                try:
                    if k in self._pictures and arena.kind != "compartments":  # drawn for the page: reuse
                        image = self._pictures[k][0]
                        out[k] = (analysis, image.copy())
                        continue
                    own = arenas.get(k) or arena  # its own fit, if the maze moved in this video
                    path_img = tile_picture(path, index, own, analysis)
                    out[k] = (analysis, to_qimage(cv2.cvtColor(crop_to_arena(path_img, own), cv2.COLOR_BGR2RGB)))
                except Exception:  # noqa: BLE001 - a tile without a picture is still a tile
                    continue
            return out

        def done(images) -> None:  # noqa: ANN001
            self._tile_running.difference_update(keys)
            for k, (analysis, image) in images.items():
                r = self.session.results.get(k)
                if r is None or r.analysis is not analysis:
                    continue  # the measures changed while drawing
                self._tile_pictures[k] = QPixmap.fromImage(image).scaled(
                    TILE_WIDTH, TILE_HEIGHT, Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation)
            for tile in self.tile_widgets:
                pix = self._tile_pictures.get(tile.key)
                if pix is not None:
                    tile.picture.setPixmap(pix)

        def failed(e: BaseException, _tb: str) -> None:
            self._tile_running.difference_update(keys)

        run_in_thread(work, done, failed)

    def save_group_table(self) -> None:
        out = self.session.out_dir or self.session.default_out_dir()
        start = str(Path(out) / GROUP_TABLE_FILE) if out is not None else GROUP_TABLE_FILE
        path, _ = QFileDialog.getSaveFileName(self, "Save the group table", start, "Table (*.csv)")
        if path:
            self.write_group_table(Path(path))

    def write_group_table(self, path: Path) -> None:
        try:
            written = self.session.write_group_table(path)
        except OSError as e:
            self.status.setText(f"The group table could not be saved: {e}. Choose another folder, and check "
                                "that the file is not open in another program.")
            return
        self.status.setText(f"Group table saved as {written}")

    def _explain(self) -> None:
        rows = {i.row() for i in self.table.selectedIndexes()}
        r = self.session.results.get(self.key) if self.key else None
        if not rows or r is None or r.analysis is None:
            return
        if self._row_tips is not None:  # animals sharing an arena: rows in two parts, and headings
            title, tip = self._row_tips[min(min(rows), len(self._row_tips) - 1)]
            self.explain.setTextFormat(Qt.TextFormat.RichText)
            self.explain.setText(f"<b>{title}</b>: {tip}")
            return
        measures = r.analysis.result.definition.measures
        if min(rows) >= len(measures):  # tail suspension: the rows for the window and the share found
            title, _, _, tip = self._tst_extra_rows(r)[min(rows) - len(measures)]
            self.explain.setTextFormat(Qt.TextFormat.RichText)
            self.explain.setText(f"<b>{title}</b>: {tip}")
            return
        m = measures[min(rows)]
        cite = f"<br><span style='color:gray'>Source: {m.citation}</span>" if m.citation else ""
        self.explain.setTextFormat(Qt.TextFormat.RichText)
        self.explain.setText(f"<b>{m.label}</b>: {m.definition}{cite}")

    def _show_pictures(self, key: str, entry, r) -> None:  # noqa: ANN001
        if key in self._pictures:
            self._set_pictures(*self._pictures[key])
            return
        self.path_pic.setText("Drawing…")
        self.heat_pic.setText("")
        arena = self.session.arena(key)
        analysis = r.analysis

        def work():
            if analysis.animal_results:  # animals sharing an arena: every path in one picture
                path_img = social_picture(entry.path, entry.index, arena, analysis)
                heat_img = path_img
            else:
                path_img, heat_img = make_pictures(entry.path, entry.index, arena, analysis.tracks, analysis.result)
            return tuple(to_qimage(cv2.cvtColor(crop_to_arena(i, arena), cv2.COLOR_BGR2RGB))
                         for i in (path_img, heat_img))

        def done(images) -> None:  # noqa: ANN001
            if r.analysis is not analysis:  # the measures changed while drawing: draw again
                if self.key == key and self.isVisible():
                    self._show_pictures(key, entry, r)
                return
            self._pictures[key] = images
            if self.key == key:
                self._set_pictures(*images)

        run_in_thread(work, done, lambda e, _tb: self.path_pic.setText(f"The pictures could not be drawn: {e}"))

    def _set_pictures(self, path_img, heat_img) -> None:  # noqa: ANN001
        for pic, img in ((self.path_pic, path_img), (self.heat_pic, heat_img)):
            pic.setPixmap(QPixmap.fromImage(img).scaled(
                270, 320, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))

    def _rules_kind(self) -> str:
        kind = self.session.arena_kind
        _, headers, _ = rule_spec(kind, self.session.definition())
        if [self.rules_table.horizontalHeaderItem(c).text() for c in range(4)] != headers:
            self.rules_table.setHorizontalHeaderLabels(headers)
            rh = self.rules_table.horizontalHeader()
            # a Y-maze's last column holds the order of arm entries, which can be long
            rh.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents if kind == "y_maze"
                                    else QHeaderView.ResizeMode.Stretch)
            rh.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch if kind == "y_maze"
                                    else QHeaderView.ResizeMode.ResizeToContents)
        return kind

    def _show_rules(self, key: str, r) -> None:  # noqa: ANN001
        self._rules_kind()
        if r.comparison is not None:
            self._fill_rules(r.comparison)
            return
        for row in range(3):
            for c in range(4):
                self.rules_table.setItem(row, c, QTableWidgetItem("…" if c else "Working it out…"))
        if key in self._comparisons_running:
            return
        self._comparisons_running.add(key)
        arena, definition, start = self.session.arena(key), self.session.definition(), r.analysis.result.window_s[0]
        share = self.session.assay.share
        analysis = r.analysis
        tracks = analysis.tracks

        def done(rows) -> None:  # noqa: ANN001
            self._comparisons_running.discard(key)
            if r.analysis is not analysis:  # the measures changed meanwhile: work it out again
                if self.key == key and self.isVisible():
                    self._show_rules(key, r)
                return
            r.comparison = rows
            if self.key == key:
                self._fill_rules(rows)

        def failed(e: BaseException, _tb: str) -> None:
            self._comparisons_running.discard(key)

        run_in_thread(lambda: rule_comparison(tracks, arena, definition, start, share), done, failed)

    def _fill_rules(self, rows) -> None:  # noqa: ANN001
        chosen = chosen_rule_row(self.session.entry_rule, self.session.entry_depth_cm)
        kind = self._rules_kind()
        for i, (name, values) in enumerate(rows):
            cells = [name + ("  (your choice)" if i == chosen else "")]
            ids, _, units = rule_spec(kind, self.session.definition())
            for mid, unit in zip(ids, units, strict=True):
                v = values.get(mid)
                cells.append((grouped(v) or NO_ENTRIES) if isinstance(v, str) else format_value(v, unit))
            for c, text in enumerate(cells):
                item = QTableWidgetItem(text)
                if c and not (kind in ("y_maze", "t_maze") and c == 3):
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                if i == chosen:
                    f = item.font()
                    f.setBold(True)
                    item.setFont(f)
                self.rules_table.setItem(i, c, item)
        self.rules_table.resizeRowsToContents()
        h = self.rules_table.horizontalHeader().height() + sum(self.rules_table.rowHeight(i) for i in range(3)) + 4
        self.rules_table.setFixedHeight(h)

    def _show_check(self, r) -> None:  # noqa: ANN001
        from vole.validation import words

        while self.check_warnings_layout.count():
            item = self.check_warnings_layout.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        if r.validation is None:
            self.check_words.setText("The tracking of this video has not been checked against your own marks "
                                     "(step Validate).")
        else:
            self.check_words.setText(words(r.validation))
            for sentence in r.validation.get("attention") or []:
                self.check_warnings_layout.addWidget(label(sentence, "warning"))
        self.check_warnings.setVisible(self.check_warnings_layout.count() > 0)
        self.corrections_line.setText(corrections_words(r))
        from vole.scoring import comparison_words

        self.score_line.setVisible(r.score_comparison is not None)
        self.score_lag.setVisible(r.score_comparison is not None)
        if r.score_comparison is not None:
            from vole.scoring import sequence_words

            text = "Your own scoring. " + arm_letters(comparison_words(r.score_comparison,
                                                                       self.session.zone_words()))
            if r.sequence_comparison is not None:
                text += " " + group_sequences(sequence_words(r.sequence_comparison))
            self.score_line.setText(text)
            self.score_lag.setText(entry_lag_sentence(self.session.entry_rule_words()))
        tc = r.track_comparison
        self.track_line.setVisible(tc is not None)
        if tc is not None:
            self.track_line.setText("Your own marks of the animal. " + track_comparison_words(tc))

    def _shift_measures(self) -> tuple[str, ...]:
        ids = self.session.assay.shift_measures
        if self.shift_table.rowCount() != len(ids):
            self.shift_table.setRowCount(len(ids))
        return ids

    def _show_shift(self, key: str, r) -> None:  # noqa: ANN001
        ids = self._shift_measures()
        if key in self._sensitivity:
            self._fill_shift(r, self._sensitivity[key])
            return
        for row in range(len(ids)):
            for c in range(3):
                self.shift_table.setItem(row, c, QTableWidgetItem("…" if c else "Working it out…"))
        self._fit_table(self.shift_table)
        if key in self._sensitivity_running:
            return
        self._sensitivity_running.add(key)
        arena, definition = self.session.arena(key), self.session.definition()
        analysis = r.analysis
        start = analysis.result.window_s[0]

        def work():
            return outline_sensitivity(analysis.tracks, arena, definition, start, ids)

        def done(values) -> None:  # noqa: ANN001
            self._sensitivity_running.discard(key)
            if r.analysis is not analysis:  # the measures changed meanwhile: work it out again
                if self.key == key and self.isVisible():
                    self._show_shift(key, r)
                return
            self._sensitivity[key] = values
            if self.key == key:
                self._fill_shift(r, values)

        def failed(e: BaseException, _tb: str) -> None:
            self._sensitivity_running.discard(key)
            if self.key == key:
                self.shift_table.setItem(0, 0, QTableWidgetItem(f"This could not be worked out: {e}"))

        run_in_thread(work, done, failed)

    def _fill_shift(self, r, values: dict) -> None:  # noqa: ANN001
        measures = {m.id: m for m in r.analysis.result.definition.measures}
        for i, mid in enumerate(self._shift_measures()):
            m = measures.get(mid)
            v = values.get(mid, {})
            unit = m.unit if m is not None else ""
            name = m.label if m is not None else mid
            shown_unit = "" if unit == "count" else f" {unit}"
            low, high = format_value(v.get("min"), unit), format_value(v.get("max"), unit)
            value = format_value(v.get("value"), unit)
            cells = [name, value + shown_unit if value else "",
                     f"{low} – {high}{shown_unit}" if low and high else ""]
            for c, text in enumerate(cells):
                item = QTableWidgetItem(text)
                if c:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.shift_table.setItem(i, c, item)
        self._fit_table(self.shift_table)

    @staticmethod
    def _fit_table(table: QTableWidget) -> None:
        table.resizeRowsToContents()
        table.setFixedHeight(table.horizontalHeader().height() + sum(
            table.rowHeight(i) for i in range(table.rowCount())) + 4)

    def _show_methods(self) -> None:
        self.methods.setPlainText(full_methods_text(self.session))

    # ------------------------------------------------------------------ export
    def export(self) -> None:
        out = self.session.out_dir or self.session.default_out_dir()
        if out is None:
            return
        self.export_button.setEnabled(False)
        self.status.setText("Exporting…")

        def done(paths: list[Path]) -> None:
            self.export_button.setEnabled(True)
            names = [AGREEMENT_FILE, "behaviours.csv", "behaviour_bouts.csv"]
            listed = [n for n in names if any(p.name == n for p in paths)]
            extra = f", including {', '.join(listed)}" if listed else ""
            self.status.setText(f"Saved {len(paths)} files to {out}{extra}")
            self.exported = paths

        def failed(e: BaseException, _tb: str) -> None:
            self.export_button.setEnabled(True)
            self.status.setText(f"Export failed: {e}. Check that the folder is writable and that no file "
                                "is open in another program, then try again.")

        run_in_thread(lambda: export_all(self.session, Path(out)), done, failed)

    def open_folder(self) -> None:
        out = self.session.out_dir
        if out is not None and Path(out).exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(out)))
