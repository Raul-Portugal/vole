"""Everything the user has chosen so far, and the results. One object shared by all steps."""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from PySide6.QtCore import QObject, Signal

from .arena_fit import MazeFit, default_fit
from .assays import ASSAYS, DEFAULT_ASSAY, Y_ARM_LABELS, AssayChoice
from .session_behaviours import BehavioursMixin

if TYPE_CHECKING:
    from vole.arena import Arena
    from vole.batch import CameraCheck
    from vole.corrections import Correction
    from vole.measures import AssayDefinition, Immobility, ImmobilityRule
    from vole.pipeline import Analysis
    from vole.tracks import IntervalLayer, Tracks
    from vole.validation import Answer, CheckFrame
    from vole.video import VideoIndex

STEPS = ("Videos", "Assay", "Arena", "Check tracking", "Run", "Review", "Validate", "Results")
VIDEOS, ASSAY, ARENA, CHECK, RUN, REVIEW, VALIDATE, RESULTS = range(len(STEPS))

CHECK_RANDOM_FRAMES = 20  # frames of the two-minute check picked at random from the window
CHECK_DOUBTFUL_FRAMES = 10  # and up to this many the tracker itself was unsure about

ENTRY_DEPTH = "depth"  # body centre at least N cm into the arm
ENTRY_SHARE = "share"  # at least 80% (plus maze) or 85% (Y-maze) of the body in the arm

VIDEO_SUFFIXES = (".mp4", ".avi", ".mov", ".mkv", ".wmv", ".mpg", ".mpeg", ".m4v", ".mts", ".m2ts")


def format_duration(seconds: float) -> str:
    seconds = max(float(seconds), 0.0)
    m, s = divmod(seconds, 60.0)
    if m >= 60:
        h, m = divmod(m, 60)
        return f"{int(h)} h {int(m):02d} min"
    return f"{int(m)} min {s:.1f} s" if m else f"{s:.1f} s"


def timing_note(missing_fraction: float, n_gaps: int) -> str:
    """Plain words about frames missing from a video file; empty if none are missing."""
    if n_gaps <= 0:
        return ""
    pct = 100.0 * missing_fraction
    amount = f"{pct:.1f}%" if pct >= 0.1 else "less than 0.1%"
    return (f"{amount} of frames are missing from this file; all times use the real timestamps, "
            "so results are not affected.")


FREEZING_WHOLE_VIDEO_BINS_S = 1800.0  # freezing over the whole video: a bin for each of the first 30 minutes


# tests with a choice per video, and the values it takes (Session.set_paired_side)
SIDE_CHOICES: dict[str, tuple[str, ...]] = {
    "place_preference": ("left", "right"),
    "three_chamber": ("left", "right"),
    "object_box": ("object_1", "object_2"),
}


TREATMENT = "Treatment"  # the column older work always had
LINE_SCALE_KINDS = ("plus_maze", "y_maze", "t_maze")  # mazes of arms: a drawn line may set the scale


@dataclass
class VideoEntry:
    path: Path
    index: VideoIndex | None = None
    error: str | None = None
    animal: str = ""  # the user's name for the animal (empty: the video's file name is used)
    group: str = ""  # e.g. "control", "knock-out"
    treatment: str = ""  # the column named "Treatment", when the user has one (older work always had it)
    extra: dict[str, str] = field(default_factory=dict)  # the user's own columns: sex, genotype, dose ...
    # the per-video choice of a test (SIDE_CHOICES): place preference, the side paired with the drug; three-chamber,
    # the stranger's side ("left", "right"); novel object or object location, the novel or moved object
    # ("object_1", "object_2"); "" not given
    paired_side: str = ""
    # points from DeepLabCut or SLEAP for this video instead of the fast tracker: the results file and
    # the import's choices (vole.pose.importers.table_to_tracks: mapping, min_score, frame_offset); "" none
    points_file: str = ""
    points_options: dict = field(default_factory=dict)
    points_sha256: str = ""
    # what the video is called on screen and in every table, and the start of its files' names: the file's own
    # name, unless another video in the list has the same one (``name_videos``)
    label: str = ""
    file_stem: str = ""

    @property
    def key(self) -> str:
        return str(self.path)

    @property
    def name(self) -> str:
        return self.label or self.path.name

    @property
    def stem(self) -> str:
        return (self.file_stem or self.path.stem).rstrip(" .") or "video"

    @property
    def loading(self) -> bool:
        return self.index is None and self.error is None

    @property
    def ok(self) -> bool:
        return self.index is not None

    @property
    def duration_s(self) -> float:
        return self.index.timing().duration_s if self.index is not None else math.nan

    @property
    def note(self) -> str:
        if self.index is None:
            return ""
        t = self.index.timing()
        aspect = getattr(self.index, "pixel_aspect", 1.0)
        shape = ("" if abs(aspect - 1.0) <= 0.005 else
                 f"The pixels of this video are not square (width {aspect:.2f} of height), so distances will be off by up "
                 "to as much; convert it to square pixels first.")
        return " ".join(x for x in (shape, timing_note(t.missing_fraction, t.n_gaps)) if x)


def name_videos(videos: list[VideoEntry]) -> None:
    """Give every video a name and a file stem no other video in the list has. Two files called ``mouse1.mp4``
    in ``day1`` and ``day2`` become ``day1/mouse1.mp4`` and ``day2/mouse1.mp4`` (as many folders as it takes),
    with the stems ``day1_mouse1`` and ``day2_mouse1``. Without this they shared one row and one folder of the
    export. Upper and lower case count as the same, as Windows takes them."""
    def low(text: str) -> str:
        return text.casefold()

    names = Counter(low(v.path.name) for v in videos)
    for v in videos:
        v.label = ""
        if names[low(v.path.name)] > 1:
            twins = [w for w in videos if w is not v and low(w.path.name) == low(v.path.name)]
            parts = v.path.parts
            for n in range(2, len(parts) + 1):
                v.label = "/".join(p.strip("\\/:") for p in parts[-n:])
                if all(low("/".join(w.path.parts[-n:])) != low("/".join(parts[-n:])) for w in twins):
                    break
    stems = Counter(low(v.path.stem) for v in videos)
    taken: set[str] = {low(v.path.stem) for v in videos if stems[low(v.path.stem)] == 1}
    for v in videos:
        v.file_stem = ""
        if stems[low(v.path.stem)] == 1:
            continue
        folders, stem = v.label.split("/")[:-1], v.path.stem
        wanted = "_".join([*folders, stem]) if folders else f"{stem}_{v.path.suffix.lstrip('.').lower()}"
        wanted, k = "".join(c if c not in '<>:"/\\|?*' else "_" for c in wanted), 1
        v.file_stem = wanted
        while low(v.file_stem) in taken:  # the same name in the same folder with another suffix, or a real file
            k += 1
            v.file_stem = f"{wanted}_{k}"
        taken.add(low(v.file_stem))


@dataclass(frozen=True)
class GalleryCard:
    """One video in the results gallery."""

    key: str
    name: str
    animal: str
    group: str
    status: str  # done, error, cancelled, running, waiting
    found_share: float | None  # share of the test with a position
    doubtful_share: float | None  # share of the test the tracker marked for a look
    message: str  # why it failed, if it did


@dataclass
class VideoResult:
    """One video's run: its progress, then its tracks and measures."""

    status: str = "waiting"  # waiting, running, done, error, cancelled
    progress: float = 0.0
    message: str = ""
    paths: dict[str, str] = field(default_factory=dict)
    tracks: Tracks | None = None  # what the tracker found; never changed
    analysis: Analysis | None = None  # measures, and the tracks they came from (corrections applied)
    start_s: float | None = None  # the trial start in use (None: as detected)
    comparison: dict[str, dict[str, float]] | None = None
    corrections: list[Correction] = field(default_factory=list)  # made by the user, in order
    undone: list[Correction] = field(default_factory=list)  # taken back, can be made again
    check_frames: list[CheckFrame] | None = None  # the frames of the two-minute check
    check_window: tuple[float, float] | None = None  # the analysis window they were drawn from
    check_attempt: int = 0  # how often the check was started again (each time: new frames)
    check_seed: int | None = None  # what the frames on show were drawn with
    answers: dict[int, Answer] = field(default_factory=dict)  # the user's answers, by frame number
    validation: dict[str, Any] | None = None  # the summary of the finished check
    manual_score: IntervalLayer | None = None  # the user's own scoring of where the animal is
    explore_score: IntervalLayer | None = None  # the user's own scoring of exploration (nose-based tests)
    score_comparison: dict[str, Any] | None = None  # that scoring against the software's
    manual_tracks: Tracks | None = None  # the animal marked by hand on every Nth frame
    track_comparison: dict[str, Any] | None = None  # those marks against the tracking
    # compartment tests (tail suspension, forced swim, freezing): each mouse scored by hand, still or
    # moving, by its place in the video (0 = first compartment), and that scoring against the software
    mouse_scores: dict[int, IntervalLayer] = field(default_factory=dict)
    mouse_comparisons: dict[int, dict[str, Any]] = field(default_factory=dict)

    @property
    def sequence_comparison(self) -> dict[str, Any] | None:
        """For a Y-maze scored by hand: the order of arm entries by hand against the software's
        (``vole.scoring.compare_sequences``), kept inside ``score_comparison``."""
        return (self.score_comparison or {}).get("sequence")

    @property
    def finished(self) -> bool:
        return self.status in ("error", "cancelled") or (self.status == "done" and self.analysis is not None)

    @property
    def shown_tracks(self) -> Tracks | None:
        """The tracks to draw and export: the tracker's, with the user's corrections applied."""
        return self.analysis.tracks if self.analysis is not None else self.tracks


class Session(BehavioursMixin, QObject):
    """The shared state of the guided flow. Emits ``changed(what)`` after every change."""

    changed = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self._start_empty()
        self.changed.connect(self._keep_comparisons_true)  # before any screen listens: they show what is left

    def reset(self) -> None:
        """Back to an empty session, as if just made: nothing of the work before may reach the next (saved
        work is opened into this)."""
        for name in ("behaviour_checks", "_pattern_names", "discovery", "discovery_comparison", "group_comparison",
                     "_comparison_made", "_discovery_groups_made"):
            self.__dict__.pop(name, None)  # made when first used (session_behaviours.py)
        self._start_empty()
        self.changed.emit("results")
        self.changed.emit("videos")

    def _keep_comparisons_true(self, what: str) -> None:
        if what in ("subjects", "videos", "results", "measures", "corrections", "behaviours"):
            self.drop_old_comparisons()

    def _start_empty(self) -> None:
        self.videos: list[VideoEntry] = []
        self.assay_id: str = DEFAULT_ASSAY
        self.custom_test = None  # vole.measures.builder.BuiltTest: the test built or opened in the builder
        self.duration_min: float = self._default_duration()
        self.entry_rule: str = self._default_entry_rule()
        self.entry_depth_cm: float = 2.0
        self.fit: MazeFit | None = None
        # a video whose camera or maze moved has a fit of its own (key -> fit); the others use ``fit``
        self.video_fits: dict[str, MazeFit] = {}
        # the scale from a line of known length drawn on the picture, instead of the maze's real size
        # (mazes of arms only): {"a": (x, y), "b": (x, y), "cm": length}; None: from the real size
        self.scale_line: dict | None = None
        self.polarity: str = "dark"
        self.animal_length_cm: float = 9.0
        # a trained pose model (.onnx with its .json card) run after the fast tracker on every video
        # whose points are not imported; "" none
        self.pose_model: str = ""
        self.pose_model_sha256: str = ""
        self.labels = None  # vole.pose.labels.LabelStore: frames labelled for training a pose model
        self.check_done: bool = False
        self.out_dir: Path | None = None
        self.results: dict[str, VideoResult] = {}
        # results of saved work that could not be opened (the video or its track file is away): kept as they
        # were saved, and saved again, until the video is analysed again or taken off the list
        self.not_opened: dict[str, dict[str, Any]] = {}
        self.confirmed: set[int] = set()  # steps the user has said they are done with
        from vole.measures import ImmobilityRule

        self.immobility_rule: ImmobilityRule = ImmobilityRule()  # tail suspension: when a mouse is immobile
        self.camera_reference: str | None = None  # the video the maze was fitted on
        self.camera_checks: dict[str, CameraCheck] = {}  # other videos compared with it
        self._shared_animals: int = 2  # animals sharing the arena, for a social test (2 to 4)
        from vole.behaviour.workspace import Workspace

        self.behaviours = Workspace()  # behaviours found by rules or classifiers (session_behaviours.py)
        self.extra_columns: list[str] = []  # columns the user added to the video table, in order
        self.summary_by: str = ""  # the group table's means per Group ("") or per one of those columns

    # ------------------------------------------------------------------ videos
    @property
    def good_videos(self) -> list[VideoEntry]:
        return [v for v in self.videos if v.ok]

    def video(self, key: str) -> VideoEntry | None:
        return next((v for v in self.videos if v.key == key), None)

    def add_video(self, path: Path) -> VideoEntry | None:
        path = Path(path)
        if any(v.path == path for v in self.videos):
            return None
        entry = VideoEntry(path)
        self.videos.append(entry)
        name_videos(self.videos)
        self._reset_from(ARENA, results=False)  # the maze fit should be checked on the new video; what is
        # done was made with the same settings, and keeps its corrections, checks and scoring
        self.changed.emit("videos")
        return entry

    def add_folder(self, folder: Path) -> list[VideoEntry]:
        """Add every video in ``folder`` (not its subfolders), in name order. Returns the videos
        added (those already in the list are skipped)."""
        files = sorted((p for p in Path(folder).iterdir() if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES),
                       key=lambda p: p.name.lower())
        return [e for e in (self.add_video(p) for p in files) if e is not None]

    def set_subject(self, key: str, animal: str | None = None, group: str | None = None,
                    treatment: str | None = None) -> None:
        """Name the animal in a video and its group and treatment. Results are kept."""
        entry = self.video(key)
        if entry is None:
            return
        before = self.animal_names(key)
        if animal is not None:
            entry.animal = animal.strip()
            self._rename_in_corrections(key, before)
        if group is not None:
            entry.group = group.strip()
        if treatment is not None:
            entry.treatment = treatment.strip()
            if entry.treatment and TREATMENT not in self.extra_columns:
                self.extra_columns.append(TREATMENT)
        if (self.has_compartments or self.is_social) and animal is not None and key in self.results:
            self.remeasure(key, emit=False)  # the mice's names are part of their results
        self.changed.emit("subjects")

    def _rename_in_corrections(self, key: str, before: list[str]) -> None:
        """Corrections and hand scoring name the animals; when the user renames them, those follow."""
        r, after = self.results.get(key), self.animal_names(key)
        if r is None or before == after or len(before) != len(after):
            return
        new = dict(zip(before, after, strict=True))
        for some in (r.corrections, r.undone):
            some[:] = [replace(c, individual=new.get(c.individual, c.individual), other=new.get(c.other, c.other))
                       for c in some]

    # ------------------------------------------------------------------ the user's own columns
    def add_column(self, name: str) -> str:
        """Add a column to describe the animals (sex, genotype, dose, day ...). Returns the name used;
        a name already there, or one of the fixed columns, is refused in words."""
        name = " ".join(name.split())
        if not name:
            raise ValueError("type a name for the column")
        taken = {c.lower() for c in self.extra_columns} | {"video", "length", "picture size", "animal", "group",
                                                            "notes", "status"}
        if name.lower() in taken:
            raise ValueError(f"there is already a column called {name}")
        self.extra_columns.append(name)
        self.changed.emit("columns")
        return name

    def remove_column(self, name: str) -> None:
        """Remove one of the user's columns and what was typed in it."""
        if name not in self.extra_columns:
            return
        self.extra_columns.remove(name)
        for v in self.videos:
            if name == TREATMENT:
                v.treatment = ""
            v.extra.pop(name, None)
        if self.summary_by == name:
            self.summary_by = ""
        self.changed.emit("columns")

    def column_value(self, v: VideoEntry, name: str) -> str:
        return v.treatment if name == TREATMENT else v.extra.get(name, "")

    def set_column_value(self, key: str, name: str, value: str) -> None:
        entry = self.video(key)
        if entry is None or name not in self.extra_columns:
            return
        if name == TREATMENT:
            entry.treatment = value.strip()
        elif value.strip():
            entry.extra[name] = value.strip()
        else:
            entry.extra.pop(name, None)
        self.changed.emit("subjects")

    def set_summary_by(self, name: str) -> None:
        """The group table's means: per Group ("") or per one of the user's columns."""
        if name and name not in self.extra_columns:
            raise ValueError(f"no column called {name}")
        self.summary_by = name
        self.changed.emit("subjects")

    def groups(self) -> list[str]:
        """The groups named so far, in order of first use."""
        return list(dict.fromkeys(v.group for v in self.videos if v.group))

    # ------------------------------------------------------------------ camera check
    def set_camera_reference(self, key: str | None) -> None:
        """The video the maze is fitted on; the others are compared with it. Changing it clears
        the comparisons."""
        if key == self.camera_reference:
            return
        self.camera_reference = key
        self.camera_checks = {}
        self.changed.emit("camera")

    def videos_to_compare(self) -> list[VideoEntry]:
        """Good videos other than the reference that have not been compared with it yet."""
        if self.camera_reference is None:
            return []
        return [v for v in self.good_videos if v.key != self.camera_reference and v.key not in self.camera_checks]

    def set_camera_check(self, key: str, check: CameraCheck) -> None:
        if self.video(key) is None or key == self.camera_reference:
            return
        self.camera_checks[key] = check
        self.changed.emit("camera")

    def moved_videos(self) -> list[tuple[VideoEntry, CameraCheck]]:
        """Videos whose camera or maze moved compared with the one the maze was fitted on
        (``CameraCheck.moved``: shifted more than 3 pixels, or not recognisably the same set-up).
        The fit is used as drawn on every video, so these need a look."""
        return [(v, self.camera_checks[v.key]) for v in self.good_videos
                if v.key in self.camera_checks and self.camera_checks[v.key].moved]

    def set_index(self, key: str, index: VideoIndex | None, error: str | None = None) -> None:
        entry = self.video(key)
        if entry is None:
            return
        entry.index, entry.error = index, error
        if index is not None and self.fit is None:
            self.fit = default_fit(self.arena_kind, index.width, index.height)
        self.changed.emit("videos")

    def remove_video(self, key: str) -> None:
        self.videos = [v for v in self.videos if v.key != key]
        name_videos(self.videos)
        self.results.pop(key, None)
        self.not_opened.pop(key, None)
        self.video_fits.pop(key, None)
        self.camera_checks.pop(key, None)
        if key == self.camera_reference:
            self.set_camera_reference(None)
        for k in [k for k in self.behaviours.results if k == key or k.startswith(key + "::")]:
            self.behaviours.results.pop(k)
        self._reset_from(ARENA, results=False)
        self.changed.emit("videos")

    # ------------------------------------------------------------------ assay
    @property
    def assay(self) -> AssayChoice:
        if self.assay_id == "custom" and self.custom_test is not None:
            from .assays import custom_choice

            return custom_choice(self.custom_test)
        return ASSAYS[self.assay_id]

    def _base(self) -> AssayDefinition:
        """The chosen test's own definition: a built-in one, or the one built in the builder (a
        stand-in with one zone until a test is built)."""
        from vole.measures import BUILT_IN

        if self.assay_id == "custom":
            from vole.measures.builder import BuiltTest

            test = self.custom_test or BuiltTest("Your own test", ["zone_1"], [("time_in", {"zones": ("zone_1",)})])
            return test.definition()
        return BUILT_IN[self.assay_id]()

    def set_custom_test(self, test) -> None:  # noqa: ANN001 - vole.measures.builder.BuiltTest
        """Use a test built (or opened) in the builder. Raises ``BuilderError`` with words if it
        cannot be used. Zones already drawn are kept by name; results are reset."""
        definition = test.definition()
        self.custom_test = test
        self.assay_id = "custom"
        self.duration_min = (definition.duration_s or 0.0) / 60.0  # 0: the whole video
        self.immobility_rule = self._default_immobility_rule()
        self.entry_rule = ENTRY_SHARE if test.entry_share else ENTRY_DEPTH
        self.entry_depth_cm = float(test.entry_depth_cm)
        first = next((v.index for v in self.good_videos), None)
        from .arena_fit import CustomFit

        if isinstance(self.fit, CustomFit):
            self.fit = self.fit.for_zones(list(test.zones))
        elif first is not None:
            self.fit = CustomFit.default_for(first.width, first.height, list(test.zones))
        else:
            self.fit = None
        self._reset_from(ARENA, results=True)
        self.changed.emit("assay")
        self.changed.emit("fit")

    @property
    def arena_kind(self) -> str:
        """The arena the chosen test needs (``AssayChoice.kind``), e.g. ``"plus_maze"``."""
        return self.assay.kind

    def _default_duration(self) -> float:
        return float(self._base().duration_s or 0.0) / 60.0  # 0: the whole video

    @property
    def duration_s(self) -> float | None:
        """The analysis window's length in seconds; None for the whole video (a length of 0)."""
        return float(self.duration_min) * 60.0 if self.duration_min and self.duration_min > 0 else None

    def duration_words(self, placed: str = "") -> str:
        """'5 min from the start of the test', or 'the whole video from ...'."""
        start = f"from the moment each mouse is {placed}" if placed else "from the start of the test"
        if self.duration_s is None:
            return f"the whole video {start}"
        return f"{self.duration_min:g} min {start}"

    def _default_immobility_rule(self):  # noqa: ANN202
        """The test's own rule for when an animal is still (forced swim and tail suspension differ)."""
        from vole.measures import ImmobilityRule

        return self._base().immobility_rule or ImmobilityRule()

    def _default_entry_depth(self) -> float:
        rule = self._base().zone_rule
        return float(rule.entry_depth_cm) if rule.point == "body_centre" else 2.0

    def _default_entry_rule(self) -> str:
        return ENTRY_SHARE if self._base().zone_rule.point == "body_share" else ENTRY_DEPTH

    def set_assay_choice(self, assay_id: str) -> None:
        """Choose the test. The maze fit starts again from that maze's default, the length of the
        test goes back to the test's default, and everything from the Arena step on is reset."""
        if assay_id not in ASSAYS:
            raise ValueError(f"unknown assay {assay_id!r}")
        if assay_id == self.assay_id:
            return
        self.assay_id = assay_id
        self.duration_min = self._default_duration()
        self.immobility_rule = self._default_immobility_rule()
        self.entry_rule = self._default_entry_rule()
        self.entry_depth_cm = self._default_entry_depth()
        first = next((v.index for v in self.good_videos), None)
        self.scale_line = None
        self.video_fits = {}
        self.fit = default_fit(self.arena_kind, first.width, first.height) if first is not None else None
        if self.arena_kind == "custom" and first is not None:
            from .arena_fit import CustomFit

            zones = list(self.custom_test.zones) if self.custom_test is not None else ["zone_1"]
            self.fit = CustomFit.default_for(first.width, first.height, zones)
        self._reset_from(ARENA, results=True)
        self.changed.emit("assay")
        self.changed.emit("fit")

    def definition(self) -> AssayDefinition:
        base = self._base()
        if self.assay_id == "freezing":  # a measure for each minute of the window the user set
            from vole.measures import freezing

            base = freezing(duration_s=self.duration_s or FREEZING_WHOLE_VIDEO_BINS_S)  # whole video: 30 minutes in bins
        if base.immobility_rule is not None:  # tail suspension: no zone entries
            return replace(base, duration_s=self.duration_s, immobility_rule=self.immobility_rule)
        if self.entry_rule == ENTRY_SHARE:
            rule = replace(base.zone_rule, point="body_share", body_share=self.assay.share)
        else:
            rule = replace(base.zone_rule, point="body_centre", entry_depth_cm=float(self.entry_depth_cm))
        return replace(base, duration_s=self.duration_s, zone_rule=rule)

    def entry_rule_words(self) -> str:
        place = self.assay.place
        if self.entry_rule == ENTRY_SHARE:
            return f"at least {100 * self.assay.share:.0f}% of the body is in {place}"
        if self.entry_depth_cm <= 0:
            return f"the body centre crosses into {place}"
        return f"the body centre is at least {self.entry_depth_cm:g} cm into {place}"

    def zone_words(self) -> dict[str, str]:
        """Words for the places scored by hand and shown in the results, e.g. ``"open"`` ->
        ``"open arms"`` or ``"arm_a"`` -> ``"arm A"``."""
        return dict(self.assay.zone_words)

    def scoring_scheme(self):  # noqa: ANN201
        """The keys for scoring by hand where the animal is, for the chosen maze."""
        from vole.scoring import scheme_for, zone_scheme

        if self.arena_kind == "custom" and self.custom_test is not None:
            return zone_scheme(self.assay.title, [*self.custom_test.zones, "elsewhere"])
        if self.arena_kind == "three_chamber":
            from vole.scoring import Behaviour, ScoringScheme

            return ScoringScheme(f"{self.assay.title}: which chamber", (
                Behaviour("L", "left", "In the left chamber"), Behaviour("C", "centre", "In the centre chamber"),
                Behaviour("R", "right", "In the right chamber")), exclusive=True)
        # an object box and a hole-board are open fields: centre or near the walls
        return scheme_for("open_field" if self.arena_kind in ("object_box", "hole_board") else self.arena_kind)

    @property
    def has_compartments(self) -> bool:
        """Several animals per video, one per compartment (tail suspension)."""
        return self.arena_kind == "compartments"

    def set_immobility(self, threshold: float, smooth_s: float | None = None, min_bout_s: float | None = None,
                       ) -> None:
        """When a mouse counts as immobile (tail suspension). The measures are computed again;
        the videos are not analysed again."""
        rule = replace(self.immobility_rule, threshold=float(threshold),
                       smooth_s=float(self.immobility_rule.smooth_s if smooth_s is None else smooth_s),
                       min_bout_s=float(self.immobility_rule.min_bout_s if min_bout_s is None else min_bout_s))
        if rule == self.immobility_rule:
            return
        self.immobility_rule = rule
        self.remeasure_all()
        self.changed.emit("assay")

    def compartment_count(self) -> int:
        """Animals per video: one per compartment, the animals sharing the arena of a social test, else one."""
        if self.has_compartments:
            return int(getattr(self.fit, "n", 1))
        return self.shared_animals

    # ------------------------------------------------------------------ animals sharing an arena
    @property
    def is_social(self) -> bool:
        """Several animals share one arena (the social test): contacts to check, names to keep."""
        return self.assay_id == "social_interaction"

    @property
    def shared_animals(self) -> int:
        """How many animals share the arena: 2 to 4 for a social test, otherwise 1."""
        return self._shared_animals if self.is_social else 1

    def set_shared_animals(self, n: int) -> None:
        """Set how many animals share the arena (2 to 4). Results are reset: the videos are tracked again."""
        n = int(n)
        if not 2 <= n <= 4:
            raise ValueError("two to four animals can share the arena")
        if n == self._shared_animals:
            return
        self._shared_animals = n
        self._reset_from(ARENA, results=True)
        self.changed.emit("assay")

    def contacts(self, key: str) -> list[dict]:
        """The contacts of a finished social video, in order of time, each with ``start_s``, ``stop_s``,
        ``frame`` (the first frame after the contact, where its answer is made), ``names`` (the animals
        involved, by the names the user sees there: given names carried through earlier exchanges),
        ``kind``, ``listed`` (the software was not sure of the names after it), ``decided_by`` and
        ``answer``: "" (not looked at), "right" (names checked) or "exchanged" (one or more exchanges),
        with ``exchanges``: the pairs exchanged there."""
        from vole.corrections import EXCHANGE, contact_answers, contact_end_frame, contact_names

        r = self.results.get(key)
        if r is None or r.tracks is None or r.analysis is None:
            return []
        named = self._named(key, r.tracks)
        out = []
        for ev in r.tracks.attrs.get("contacts", []):
            answers = [r.corrections[i] for i in contact_answers(named, ev, r.corrections)]
            pairs = [(c.individual, c.other) for c in answers if c.kind == EXCHANGE]
            answer = "exchanged" if pairs else ("right" if answers else "")
            out.append({"start_s": float(ev["start_s"]), "stop_s": float(ev["stop_s"]),
                        "frame": contact_end_frame(named, ev), "names": contact_names(named, ev, r.corrections),
                        "kind": ev.get("kind", ""), "listed": bool(ev.get("listed")),
                        "decided_by": ev.get("decided_by", ""), "answer": answer, "exchanges": pairs})
        return out

    def contacts_to_check(self, key: str) -> int:
        """Listed contacts of a video nobody has answered yet."""
        return sum(1 for c in self.contacts(key) if c["listed"] and not c["answer"])

    def answer_contact(self, key: str, index: int, answer: str, pair: tuple[str, str] | None = None) -> None:
        """Answer contact ``index`` of a video. "right": the names are as shown (replaces every earlier
        answer to it). "exchanged": two of its animals carry each other's names from the contact's end on;
        with three or four animals ``pair`` names the two, and several exchanges may answer one contact (three
        animals all misnamed need two). Exchanging the same pair again takes that exchange back."""
        from vole.corrections import EXCHANGE, contact_answers, exchange_names, names_checked

        contacts = self.contacts(key)
        if not 0 <= index < len(contacts):
            raise IndexError("no such contact")
        c = contacts[index]
        if answer not in ("right", "exchanged"):
            raise ValueError("a contact is answered 'right' or 'exchanged'")
        a, b = pair if pair is not None else tuple(c["names"][:2])
        if {a, b} - set(c["names"]) or a == b:
            raise ValueError("name two different animals of this contact")
        r = self.results[key]
        ev = r.tracks.attrs["contacts"][index]
        named = self._named(key, r.tracks)
        earlier = contact_answers(named, ev, r.corrections)
        if answer == "right":
            drop = earlier
        else:
            drop = [i for i in earlier if r.corrections[i].kind != EXCHANGE
                    or {r.corrections[i].individual, r.corrections[i].other} == {a, b}]
        same_pair_again = answer == "exchanged" and any(
            r.corrections[i].kind == EXCHANGE and {r.corrections[i].individual, r.corrections[i].other} == {a, b}
            for i in earlier)
        for i in sorted(drop, reverse=True):
            self.remove_correction(key, i)
        if same_pair_again:
            return
        made = exchange_names(c["frame"], a, b) if answer == "exchanged" else names_checked(c["frame"], a, b)
        self.add_correction(key, made)

    def animal_names(self, key: str) -> list[str]:
        """The names of the animals in a video, left to right. For one animal: what the user
        typed, else the file name. For several (one per compartment): what the user typed, as
        names separated by commas, if there are as many as compartments; else a range in the file
        name ("TST_MIR357-360_..." gives MIR357 ... MIR360) if it has the right length; else
        "Mouse 1", "Mouse 2", ..."""
        entry = self.video(key)
        if entry is None:
            return []
        n = self.compartment_count()
        if self.is_social:  # names typed separated by commas, one per animal; else Animal 1, 2, ...
            typed = [a.strip() for a in entry.animal.split(",")] if entry.animal else []
            if len(typed) == n and all(typed) and len(set(typed)) == n:
                return typed
            return [f"Animal {k + 1}" for k in range(n)]
        if not self.has_compartments:
            return [entry.animal or entry.stem]
        typed = [a.strip() for a in entry.animal.split(",")] if entry.animal else []
        if len(typed) == n and all(typed) and len(set(typed)) == n:
            return typed
        found = _name_range(entry.path.stem, n)
        return found if found is not None else [f"Mouse {k + 1}" for k in range(n)]

    def typed_animal(self, key: str, animal: int = 0) -> str:
        """The name the user typed for an animal, "" when none was: only a typed name says that animals in
        two videos are one ("Mouse 1" of two videos are not)."""
        entry = self.video(key)
        if entry is None or not entry.animal.strip():
            return ""
        if not (self.has_compartments or self.is_social):
            return entry.animal.strip()
        typed = [a.strip() for a in entry.animal.split(",")]
        names = self.animal_names(key)
        return typed[animal] if typed == names and animal < len(typed) else ""

    def animal_groups(self, key: str) -> list[str]:
        """The group of each animal in a video: groups separated by commas, one per compartment,
        or one group for all of them. A list of the wrong length gives no group at all (and
        ``label_problems`` says so), never one group named after the whole list."""
        return self._per_animal(key, "group")

    def animal_treatments(self, key: str) -> list[str]:
        return self._per_animal(key, "treatment")

    def _per_animal(self, key: str, what: str) -> list[str]:
        """One value per animal of a video from a field (``animal``, ``group``, ``treatment``) or, as
        ``column:NAME``, one of the user's columns."""
        entry = self.video(key)
        if entry is None:
            return []
        n = self.compartment_count()
        text = (self.column_value(entry, what[7:]) if what.startswith("column:") else getattr(entry, what)).strip()
        parts = [g.strip() for g in text.split(",")] if text else []
        if len(parts) == n:
            return parts
        return [""] * n if len(parts) > 1 else [text] * n

    def label_problems(self, key: str) -> list[str]:
        """Plain words for a group or treatment list that does not match the number of animals."""
        entry = self.video(key)
        if entry is None or not (self.has_compartments or self.is_social):
            return []
        n = self.compartment_count()
        out = []
        fields = [("group", "group", entry.group)] + [(c.lower(), c.lower(), self.column_value(entry, c))
                                                       for c in self.extra_columns]
        for _key, what, text in fields:
            text = text.strip()
            k = len(text.split(",")) if text else 0
            if k > 1 and k != n:
                out.append(f"{k} {what} values typed for {n} mice, so none was given; type one for all "
                           f"or one per mouse, separated by commas" if what != "group" else
                           f"{k} groups typed for {n} mice, so no group was given; type one for all "
                           f"or one per mouse, separated by commas")
        return out

    def immobility_of(self, key: str, animal: int) -> Immobility | None:
        """When one animal of a finished tail-suspension video was immobile (for drawing)."""
        from vole.measures import immobility

        r = self.results.get(key)
        if r is None or r.analysis is None or not self.has_compartments:
            return None
        return immobility(r.analysis.tracks, self.immobility_rule, animal)

    def set_assay(self, duration_min: float, entry_rule: str, depth_cm: float) -> None:
        if (duration_min, entry_rule, depth_cm) == (self.duration_min, self.entry_rule, self.entry_depth_cm):
            return
        self.duration_min, self.entry_rule, self.entry_depth_cm = duration_min, entry_rule, depth_cm
        if self.custom_test is not None and self.assay_id == "custom":  # a saved test file says what was run
            from dataclasses import replace as _replace

            self.custom_test = _replace(self.custom_test, duration_s=self.duration_s, entry_depth_cm=float(depth_cm),
                                        entry_share=self.assay.share if entry_rule == ENTRY_SHARE else None)
        self.remeasure_all()
        self.changed.emit("assay")

    # ------------------------------------------------------------------ arena and tracking
    def fit_for(self, key: str | None) -> MazeFit | None:
        """The fit a video is analysed with: its own when it has one, else the shared fit."""
        if key is not None and key in self.video_fits:
            return self.video_fits[key]
        return self.fit

    def arena(self, key: str | None = None) -> Arena | None:
        """The arena of the fit. With ``key``, that video's own: its own fit if the maze moved in it,
        and a place-preference box knows which side was paired with the drug for the animal in it."""
        fit = self.fit_for(key)
        if fit is None:
            return None
        if fit.kind == "place_preference" and key is not None:
            entry = self.video(key)
            arena = fit.to_arena(paired_side=entry.paired_side if entry is not None else None)
        elif fit.kind in SIDE_CHOICES and key is not None:
            entry = self.video(key)
            arena = fit.to_arena(chosen=entry.paired_side if entry is not None else None)
        else:
            arena = fit.to_arena()
        line = self.line_px_per_cm()
        if line is not None and fit.kind in LINE_SCALE_KINDS:
            arena.px_per_cm = line
            arena.notes = (arena.notes + " " if arena.notes else "") + (
                f"Scale from a line of {self.scale_line['cm']:g} cm drawn on the picture.")
        return arena

    # ------------------------------------------------------------------ the scale from a drawn line
    def line_px_per_cm(self) -> float | None:
        line = self.scale_line
        if not line or not line.get("cm"):
            return None
        (ax, ay), (bx, by) = line["a"], line["b"]
        px = float(np.hypot(bx - ax, by - ay))
        return px / float(line["cm"]) if px > 0 else None

    def set_scale_line(self, line: dict | None) -> None:
        """Take the scale from a line of known length (None: from the maze's real size again). The
        scale sets the tracker's size limits, so everything from the Check step on is done again."""
        if line is not None:
            if self.arena_kind not in LINE_SCALE_KINDS:
                raise ValueError("this test takes its scale from the real size of the apparatus")
            line = {"a": tuple(map(float, line["a"])), "b": tuple(map(float, line["b"])),
                    "cm": float(line.get("cm") or 0.0)}
        if line == self.scale_line:
            return
        self.scale_line = line
        self._reset_from(CHECK, results=True)
        self.changed.emit("fit")

    def px_per_cm(self, key: str | None = None) -> float | None:
        """The scale a video is analysed with."""
        arena = self.arena(key)
        return arena.px_per_cm if arena is not None else None

    def scale_words(self) -> str:
        """Where the scale comes from, for the run record's reader: "from a 30 cm line drawn ...". """
        if self.line_px_per_cm() is not None and self.arena_kind in LINE_SCALE_KINDS:
            return f"from a line of {self.scale_line['cm']:g} cm drawn on the picture"
        return ""

    def set_video_fit(self, key: str, fit: MazeFit | None) -> None:
        """Give one video a fit of its own (None: it uses the shared fit again). Only that video's
        analysis is dropped; the others keep theirs."""
        if self.video(key) is None:
            raise KeyError(key)
        if fit is not None and fit.kind != self.arena_kind:
            raise ValueError(f"a {fit.kind} fit does not suit the chosen test ({self.assay.title})")
        if fit is None:
            self.video_fits.pop(key, None)
        else:
            self.video_fits[key] = fit
        self.results.pop(key, None)
        self.confirmed = {s for s in self.confirmed if s < CHECK}
        self.changed.emit("fit")

    def own_fit_from_shared(self, key: str, shift: tuple[float, float] = (0.0, 0.0)) -> MazeFit | None:
        """A copy of the shared fit for one video, moved by ``shift`` pixels (the camera check's shift:
        the picture moved right and down by it)."""
        import copy

        if self.fit is None:
            return None
        fit = copy.deepcopy(self.fit)
        handles = fit.handles()
        if "centre" in handles and (shift[0] or shift[1]):
            cx, cy = handles["centre"]
            fit.drag("centre", cx + float(shift[0]), cy + float(shift[1]))
        self.set_video_fit(key, fit)
        return fit

    def set_paired_side(self, key: str, side: str) -> None:
        """The side paired with the drug for the animal in one video (``"left"``, ``"right"`` or
        ``""``, not given). Only the measures change; the tracking is kept."""
        allowed = ("", *SIDE_CHOICES.get(self.arena_kind, ("left", "right")))
        if side not in allowed:
            raise ValueError(f"the choice for this test is one of {allowed[1:]} or '' (not given)")
        entry = self.video(key)
        if entry is None or entry.paired_side == side:
            return
        entry.paired_side = side
        r = self.results.get(key)
        if r is not None and r.tracks is not None and self.arena_kind in SIDE_CHOICES:
            self.remeasure(key, emit=False)
            self.changed.emit("measures")
        self.changed.emit("subjects")

    def paired_sides_given(self) -> int:
        return sum(1 for v in self.good_videos if v.paired_side)

    def set_fit(self, fit: MazeFit) -> None:
        if fit.kind != self.arena_kind:
            raise ValueError(f"a {fit.kind} fit does not suit the chosen test ({self.assay.title})")
        self.fit = fit
        self._reset_from(CHECK, results=True)
        self.changed.emit("fit")

    def set_tracking(self, polarity: str, animal_length_cm: float) -> None:
        if (polarity, animal_length_cm) == (self.polarity, self.animal_length_cm):
            return
        self.polarity, self.animal_length_cm = polarity, animal_length_cm
        self._reset_from(CHECK, results=True)
        self.changed.emit("tracking")

    # ------------------------------------------------------------------ pose mode
    def set_pose_model(self, path: str | Path | None) -> dict:
        """Use a trained pose model on every video (``None`` or ``""``: none). Returns the model's card.
        Raises ``ValueError`` in words for a file that is not a Vole pose model. Clears the results:
        every video is analysed again."""
        from vole.pipeline import file_sha256

        card: dict = {}
        if path:
            from vole.pose.run import PoseModel

            try:
                card = PoseModel.load(path, gpu=False).card
            except (OSError, ValueError, KeyError) as exc:
                raise ValueError(f"{Path(path).name} cannot be used as a pose model: {exc}") from exc
            new, sha = str(Path(path).resolve()), file_sha256(path)
        else:
            new, sha = "", ""
        if (new, sha) != (self.pose_model, self.pose_model_sha256):
            self.pose_model, self.pose_model_sha256 = new, sha
            # the model runs after the fast tracker, whose check still holds: from the Run step on
            self._reset_from(RUN, results=True)
            self.changed.emit("tracking")
        return card

    def read_points_file(self, path: str | Path):  # noqa: ANN201 - vole.pose.importers.PoseTable
        """The table in a DeepLabCut or SLEAP results file, to show its point names before choosing.
        Raises ``vole.pose.importers.ImportProblem`` with words for the user."""
        from vole.pose.importers import read_pose_file

        return read_pose_file(path)

    def set_points_file(self, key: str, path: str | Path | None, options: dict | None = None) -> list[str]:
        """Take this video's points from a DeepLabCut or SLEAP results file instead of the fast tracker
        (``None``: track it again). ``options`` are the import's choices (``mapping`` of Vole's body centre,
        nose, tail base to the file's names; ``min_score``; ``frame_offset``). The file is read and placed
        on the video at once, so a wrong choice is refused here, in words (``ImportProblem``). Returns the
        import's notes. Clears this video's result."""
        from vole.pipeline import file_sha256

        entry = self.video(key)
        if entry is None:
            raise KeyError(key)
        notes: list[str] = []
        if path:
            from vole.pose.importers import read_pose_file, table_for_video, table_to_tracks

            if entry.index is None:
                raise ValueError("the video could not be read, so its points cannot be placed on it")
            table = table_for_video(read_pose_file(path), entry.index)
            tr = table_to_tracks(table, entry.index.time_s, **(options or {}))
            notes = list(tr.attrs.get("import_notes", []))
            new = (str(Path(path).resolve()), dict(options or {}), file_sha256(path))
        else:
            new = ("", {}, "")
        if new != (entry.points_file, entry.points_options, entry.points_sha256):
            entry.points_file, entry.points_options, entry.points_sha256 = new
            self.results.pop(key, None)
            self.confirmed = {s for s in self.confirmed if s < CHECK}
            self.changed.emit("tracking")
        return notes

    def set_points_for_videos(self, files: dict[str, str | Path], options: dict | None = None) -> dict[str, str]:
        """:meth:`set_points_file` for several videos at once, each with its own results file and the same
        choices (which point is which, the likelihood cut-off, the frame offset). Returns, per video that could
        not take its file, why in words; the others take theirs."""
        from vole.pose.importers import ImportProblem

        problems: dict[str, str] = {}
        for key, path in files.items():
            try:
                self.set_points_file(key, path, options)
            except (ImportProblem, ValueError, KeyError, OSError) as exc:
                problems[key] = str(exc)
        return problems

    def points_files_in(self, folder: str | Path) -> dict[str, Path]:
        """Each video's DeepLabCut or SLEAP results file in ``folder``, matched by the video's file name."""
        from vole.pose.deeplabcut_run import results_for_videos

        found = results_for_videos(folder, [v.path for v in self.good_videos])
        return {v.key: found[str(v.path)] for v in self.good_videos if str(v.path) in found}

    def suggest_points_offset(self, key: str, path: str | Path | None = None,
                              point: str | None = None) -> tuple[int, dict[int, float]] | None:
        """The frame offset at which this video's imported body centre lies closest to the fast tracker's
        (needs the video analysed by the tracker once; None if it has not been). ``path`` and ``point``:
        a results file and its body-centre point not yet chosen (the import dialog asks before applying,
        because applying clears the tracker's result)."""
        entry, r = self.video(key), self.results.get(key)
        path = path or (entry.points_file if entry is not None else "")
        if entry is None or not path or r is None or r.tracks is None:
            return None
        if str(r.tracks.attrs.get("tracker", "")).startswith("import:"):
            return None
        from vole.pose.importers import (
            guess_standard_points,
            read_pose_file,
            suggest_frame_offset,
            table_for_video,
        )

        table = read_pose_file(path)
        if entry.index is not None:
            table = table_for_video(table, entry.index)
        point = point or (entry.points_options.get("mapping") or {}).get("body_centre") or \
            guess_standard_points(table.points).get("body_centre")
        if point is None:
            return None
        return suggest_frame_offset(table, r.tracks, point=point)

    # ------------------------------------------------------------------ labelling for a pose model
    def labels_path(self) -> Path | None:
        """Where the labelled frames are kept: ``vole_labels.json`` in the results folder."""
        return Path(self.out_dir) / "vole_labels.json" if self.out_dir else None

    def models_dir(self) -> Path | None:
        return Path(self.out_dir) / "pose_models" if self.out_dir else None

    def start_labels(self, skeleton: str | object = "mouse_5") -> None:
        """Begin a label set with a preset skeleton (``vole.pose.labels.PRESETS``) or a ``Skeleton``.
        An existing label set with frames is kept unless its skeleton is the same name."""
        from vole.pose.labels import PRESETS, LabelStore, Skeleton

        sk = PRESETS[skeleton] if isinstance(skeleton, str) else skeleton
        if not isinstance(sk, Skeleton):
            raise TypeError("a skeleton name or a Skeleton")
        if self.labels is not None and self.labels.frames and self.labels.skeleton.points != sk.points:
            raise ValueError("there are labelled frames with other points; save them under another name "
                             "or remove them before changing the points")
        self.labels = LabelStore(sk, list(self.labels.frames) if self.labels is not None else [])
        self._save_labels()
        self.changed.emit("labels")

    def open_labels(self, path: str | Path) -> None:
        """A label set saved by Vole, or DeepLabCut ``CollectedData_*.csv`` files' folder project
        (give one of the CSV files: every ``labeled-data/*/CollectedData_*.csv`` beside it is read)."""
        from vole.pose.labels import LabelStore, from_dlc_labels

        path = Path(path)
        if path.suffix.lower() == ".csv":
            project = path.parent.parent.parent if path.parent.parent.name == "labeled-data" else path.parent
            csvs = sorted(project.glob("labeled-data/*/CollectedData_*.csv")) or [path]
            self.labels = from_dlc_labels(csvs, project)
        else:
            self.labels = LabelStore.load(path)
        self._save_labels()
        self.changed.emit("labels")

    def _save_labels(self) -> None:
        p = self.labels_path()
        if p is not None and self.labels is not None:
            p.parent.mkdir(parents=True, exist_ok=True)
            self.labels.save(p)

    def labelled_frame(self, video: str, frame: int):  # noqa: ANN201 - LabelledFrame | None
        if self.labels is None:
            return None
        return next((f for f in self.labels.frames if f.video == str(video) and f.frame == int(frame)), None)

    def set_frame_label(self, video: str, frame: int, xy) -> None:  # noqa: ANN001 - (points, 2), NaN = not shown
        """Store the points the user placed on one frame (replacing earlier ones). Saved at once."""
        import numpy as np

        from vole.pose.labels import LabelledFrame

        if self.labels is None:
            raise ValueError("choose the points to label first")
        xy = np.asarray(xy, np.float32).reshape(len(self.labels.skeleton.points), 2)
        old = self.labelled_frame(video, frame)
        if old is not None:
            old.xy = xy
        else:
            self.labels.frames.append(LabelledFrame(xy, video=str(video), frame=int(frame)))
        self._save_labels()
        self.changed.emit("labels")

    def remove_frame_label(self, video: str, frame: int) -> None:
        f = self.labelled_frame(video, frame)
        if f is not None:
            self.labels.frames.remove(f)
            self._save_labels()
            self.changed.emit("labels")

    def propose_frames(self, n: int = 20, seed: int = 0) -> list:
        """Frames to label next (``vole.pose.labelling.Proposal``): with a pose model chosen and the
        videos analysed, the ones it is least sure of, with its guesses; otherwise frames that look
        different from each other. Frames already labelled are left out."""
        from vole.pose import labelling

        done = {(f.video, f.frame) for f in (self.labels.frames if self.labels else []) if f.video}
        tracked = []
        for v in self.good_videos:
            r = self.results.get(v.key)
            tr = r.tracks if r is not None and r.tracks is not None else None
            tracked.append((str(v.path), tr))
        own = [(v, tr) for v, tr in tracked if tr is not None and not str(tr.attrs.get("tracker", "")).startswith("import:")]
        if self.pose_model and tracked and len(own) == len(tracked):
            from vole.pose.run import PoseModel

            return labelling.least_sure_frames(PoseModel.load(self.pose_model), tracked, n, exclude=done)
        return labelling.varied_frames(tracked, n, seed=seed, exclude=done)

    def training_request(self, steps: int = 2000, name: str = "my_model") -> dict:
        """What a training worker needs (``vole.pose.train.train_job``): plain data. Raises
        ``ValueError`` in words when there is too little to train on."""
        if self.labels is None or self.labels.n_labelled() < 20:
            n = 0 if self.labels is None else self.labels.n_labelled()
            raise ValueError(f"{n} frames are labelled; label at least 20 (100 or more is better) "
                             "before training")
        self._save_labels()
        return {"labels": str(self.labels_path()), "out_dir": str(self.models_dir()), "name": name,
                "steps": int(steps)}

    def adaptation_request(self, name: str = "adapted_model", device: str | None = None) -> dict:
        """What an adapting worker needs (``vole.pose.adapt.adapt_job``): the pose model in use and the
        analysed videos with their track files. Raises ``ValueError`` in words when it cannot be done."""
        from vole.pose.adapt import cannot_adapt

        if not self.pose_model:
            raise ValueError("choose a pose model and analyse the videos with it first")
        why = cannot_adapt(self.pose_model, device)
        if why:
            raise ValueError(why[0].lower() + why[1:].rstrip("."))
        videos = [(str(v.path), r.paths["tracks"]) for v, r in self.done_results()
                  if r.paths.get("tracks") and Path(r.paths["tracks"]).is_file()]
        if not videos:
            raise ValueError("analyse the videos with the pose model first: adapting learns from its guesses on them")
        if self.models_dir() is None:
            raise ValueError("choose where to save the results first")
        return {"model": self.pose_model, "videos": videos, "out_dir": str(self.models_dir()), "name": name}

    def tracking_settings(self, key: str) -> str:
        """Everything that decides what the tracker finds in one video, as text to compare: a finished
        analysis is taken only if this is still what it was when it was started (``vole.batch.tracking_key``;
        the measures' own settings are not in it, they are computed again)."""
        from vole.batch import tracking_key

        arena = self.arena(key)
        return json.dumps(tracking_key({
            "arena": arena.to_dict() if arena is not None else None, "definition": self.definition().to_dict(),
            "polarity": self.polarity, "animal_length_cm": float(self.animal_length_cm),
            "points": self.job_points(key), "n_animals": self.shared_animals}), sort_keys=True, default=str)

    def job_points(self, key: str) -> dict | None:
        """The ``points`` of this video's analysis job (``vole.app.jobs.Job``)."""
        entry = self.video(key)
        if entry is not None and entry.points_file:
            return {"import": {"path": entry.points_file, "sha256": entry.points_sha256,
                               "options": dict(entry.points_options)}}
        if self.pose_model:
            return {"pose_model": {"path": self.pose_model, "sha256": self.pose_model_sha256}}
        return None

    def set_check_done(self, done: bool = True) -> None:
        self.check_done = done
        self.changed.emit("check")

    def default_out_dir(self) -> Path | None:
        good = self.good_videos
        return good[0].path.parent / "vole_results" if good else None

    def _reset_from(self, step: int, results: bool) -> None:
        self.confirmed = {s for s in self.confirmed if s < step}
        if step <= CHECK:
            self.check_done = False
        if results:
            self.not_opened = {}  # they were made with the settings before
        if results and self.results:
            self.results = {}
            self.changed.emit("results")

    # ------------------------------------------------------------------ results
    def result(self, key: str) -> VideoResult:
        return self.results.setdefault(key, VideoResult())

    def done_results(self) -> list[tuple[VideoEntry, VideoResult]]:
        out = []
        for v in self.good_videos:
            r = self.results.get(v.key)
            if r is not None and r.status == "done" and r.analysis is not None:
                out.append((v, r))
        return out

    def set_tracks(self, key: str, tracks: Tracks) -> None:
        """A finished video's tracks: compute its measures in this process (fast)."""
        r = self.result(key)
        self.not_opened.pop(key, None)
        r.tracks, r.status, r.progress = tracks, "done", 1.0
        r.start_s = tracks.attrs.get("trial_start_s")
        self.remeasure(key, emit=False)
        self.changed.emit("results")

    def remeasure(self, key: str, emit: bool = True) -> None:
        from vole.pipeline import measure

        r = self.results.get(key)
        arena = self.arena(key)
        if r is None or r.tracks is None or arena is None:
            return
        tracks = self._named(key, r.tracks)
        r.analysis = measure(Path(key), tracks, arena, self.definition(), start_s=r.start_s,
                             corrections=r.corrections, validation=r.validation)
        stale = [k for k in set(self.behaviours.results) | set(self.behaviours._features)
                 if k == key or k.startswith(key + "::")]  # the video, or each of its animals
        for k in stale:
            self.behaviours.forget_features(k)  # tracks or window changed: find the behaviours again
        if stale and self.behaviours.sources:
            self.detect_behaviours(stale, emit=False)
        r.comparison = None
        if r.manual_score is not None:
            self._compare_score(r)
        if r.manual_tracks is not None:
            self._compare_track(r)
        self._compare_mouse_scores(r)
        if emit:
            self.changed.emit("measures")

    def _named(self, key: str, tracks: Tracks) -> Tracks:
        """The tracks with the animals named as the user named them (several animals in one video: one
        per compartment, or sharing the arena); corrections name animals by these names."""
        if tracks.n_individuals > 1:
            names = self.animal_names(key)
            if len(names) == tracks.n_individuals and len(set(names)) == len(names):
                return replace(tracks, individuals=list(names))
        return tracks

    def remeasure_all(self) -> None:
        for key, r in self.results.items():
            if r.tracks is not None:
                self.remeasure(key, emit=False)
        if self.results:
            self.changed.emit("measures")

    def set_start(self, key: str, start_s: float) -> None:
        r = self.results.get(key)
        if r is None or r.tracks is None:
            return
        if self.has_compartments:
            # one number would replace every mouse's own start; no screen offers this yet
            raise ValueError("each mouse in a compartment has its own start; one start for all is not offered")
        r.start_s = float(start_s)
        self.remeasure(key)

    # ------------------------------------------------------------------ corrections
    def add_correction(self, key: str, correction: Correction) -> None:
        """Apply one correction to a video's tracks and recompute its measures. Raises
        ``vole.corrections.CorrectionError`` (with words for the user) if it cannot be applied;
        nothing changes in that case."""
        from vole.corrections import apply_corrections

        r = self.results.get(key)
        if r is None or r.tracks is None:
            return
        apply_corrections(self._named(key, r.tracks), [*r.corrections, correction])  # raises if it does not apply
        r.corrections.append(correction)
        r.undone.clear()
        self.remeasure(key, emit=False)
        self.changed.emit("corrections")
        self.changed.emit("measures")

    def undo_correction(self, key: str) -> bool:
        r = self.results.get(key)
        if r is None or not r.corrections:
            return False
        r.undone.append(r.corrections.pop())
        self.remeasure(key, emit=False)
        self.changed.emit("corrections")
        self.changed.emit("measures")
        return True

    def redo_correction(self, key: str) -> bool:
        r = self.results.get(key)
        if r is None or not r.undone:
            return False
        r.corrections.append(r.undone.pop())
        self.remeasure(key, emit=False)
        self.changed.emit("corrections")
        self.changed.emit("measures")
        return True

    def remove_correction(self, key: str, index: int) -> None:
        """Take back one correction anywhere in the list (``index`` counts from the oldest). It
        can be made again with redo, which puts it at the end of the list. Raises
        ``vole.corrections.CorrectionError`` if a later correction needs it (a straight line
        between two points placed by hand needs both); nothing changes in that case."""
        from vole.corrections import CorrectionError, apply_corrections

        r = self.results.get(key)
        if r is None or r.tracks is None or not 0 <= index < len(r.corrections):
            return
        rest = r.corrections[:index] + r.corrections[index + 1:]
        try:
            apply_corrections(self._named(key, r.tracks), rest)
        except CorrectionError as e:
            raise CorrectionError("A later correction depends on this one, so it cannot be taken back "
                                  f"on its own. Take the later one back first. ({e})") from None
        r.undone.append(r.corrections[index])
        r.corrections = rest
        self.remeasure(key, emit=False)
        self.changed.emit("corrections")
        self.changed.emit("measures")

    def correction_lines(self, key: str) -> list[str]:
        """The corrections of a video in plain words, oldest first."""
        from vole.corrections import describe

        r = self.results.get(key)
        if r is None:
            return []
        return [describe(c, r.tracks) for c in r.corrections]

    def clear_corrections(self, key: str) -> None:
        """Take back every correction of a video (they can be made again one by one with redo)."""
        r = self.results.get(key)
        if r is None or not r.corrections:
            return
        r.undone.extend(reversed(r.corrections))
        r.corrections.clear()
        self.remeasure(key, emit=False)
        self.changed.emit("corrections")
        self.changed.emit("measures")

    # ------------------------------------------------------------------ the two-minute check
    def check_frames(self, key: str) -> list[CheckFrame]:
        """The frames of this video's check, chosen once: spread at random over the analysis
        window, plus some the tracker was unsure about. The choice depends only on the video
        file, so the same video is always checked on the same frames."""
        from vole.validation import choose_check_frames

        r = self.results.get(key)
        if r is None or r.tracks is None or r.analysis is None:
            return []
        window = tuple(r.analysis.result.window_s)
        if r.check_frames is not None and r.check_window != window and not r.answers:
            r.check_frames = None  # the test's start was moved before any answer: choose again
        if r.check_frames is None:
            r.check_window = window
            fingerprint = str(r.tracks.attrs.get("video", {}).get("fingerprint", key))
            seed = (sum(ord(c) * (i + 1) for i, c in enumerate(fingerprint)) + r.check_attempt) % (2**32)
            r.check_seed = seed
            r.check_frames = choose_check_frames(r.tracks, r.analysis.result.window_s, CHECK_RANDOM_FRAMES,
                                                 CHECK_DOUBTFUL_FRAMES, seed=seed)
        return r.check_frames

    def set_answer(self, key: str, answer: Answer) -> None:
        """Store the user's answer for one frame of the check (replacing an earlier one)."""
        r = self.results.get(key)
        if r is None:
            return
        r.answers[answer.frame] = answer
        self.changed.emit("answers")

    def finish_check(self, key: str) -> dict[str, Any] | None:
        """Compare the answers given so far with what the tracker found (not with corrected
        tracks: the check measures the tracker) and keep the summary with the result."""
        from vole.validation import summarise

        r = self.results.get(key)
        arena = self.arena(key)
        if r is None or r.tracks is None or arena is None:
            return None
        order = {c.frame: i for i, c in enumerate(r.check_frames or [])}
        answers = sorted(r.answers.values(), key=lambda a: order.get(a.frame, a.frame))
        r.validation = summarise(r.tracks, arena, answers) if answers else None
        if r.validation is not None:
            r.validation["sample"] = {"seed": r.check_seed, "attempt": r.check_attempt + 1,
                                      "window_s": list(r.check_window or ())}
        if r.analysis is not None:
            r.analysis.record["validation"] = r.validation  # the tracks did not change: no remeasuring
        self.changed.emit("validation")
        return r.validation

    def restart_check(self, key: str) -> None:
        """Throw the answers away and draw new frames, so that a second check is not made on
        pictures the user has already seen. The summary records which attempt it came from."""
        r = self.results.get(key)
        if r is None:
            return
        r.answers.clear()
        r.validation = None
        r.check_frames = None
        r.check_attempt += 1
        if r.analysis is not None:
            r.analysis.record["validation"] = None
        self.changed.emit("validation")

    def checked_videos(self) -> int:
        return sum(1 for _, r in self.done_results() if r.validation is not None)

    # ------------------------------------------------------------------ scoring and tracking by hand
    # ------------------------------------------------------------------ exploration scored by hand
    def explores(self) -> bool:
        """Whether this test's exploration can be scored by hand (novel object, object location,
        three-chamber, hole-board)."""
        from vole.scoring import EXPLORED

        return self.arena_kind in EXPLORED

    def exploration_scheme(self):  # noqa: ANN201 - vole.scoring.ScoringScheme
        from vole.scoring import exploration_scheme

        return exploration_scheme(self.arena_kind)

    def set_explore_score(self, key: str, layer: IntervalLayer | None) -> None:
        """Keep the user's own scoring of exploration for one video (None: forget it)."""
        r = self.results.get(key)
        if r is None or r.analysis is None:
            return
        r.explore_score = layer
        self.changed.emit("manual")

    def software_exploration(self, key: str) -> IntervalLayer | None:
        """The software's exploration of this video, frame by frame, by the test's rule."""
        r = self.results.get(key)
        if r is None or r.analysis is None or not self.explores():
            return None
        from vole.measures.exploration import ExplorationRule
        from vole.scoring import software_exploration

        d = self.definition()
        return software_exploration(r.analysis.tracks, self.arena(key), d.exploration_rule or ExplorationRule(),
                                    tuple(r.analysis.result.window_s))

    def exploration_comparison(self, key: str) -> dict | None:
        """The hand scoring of exploration against the software's over the stretch scored by hand
        (``vole.scoring.compare_layers``: seconds per object by each, agreement share, kappa), or None."""
        r = self.results.get(key)
        if r is None or r.explore_score is None:
            return None
        from vole.scoring import compare_layers, scored_stretch

        stretch = scored_stretch(r.explore_score, tuple(r.analysis.result.window_s))
        auto = self.software_exploration(key)
        if stretch is None or auto is None:
            return None
        return compare_layers(r.explore_score, auto, *stretch)

    def set_manual_score(self, key: str, layer: IntervalLayer | None) -> None:
        """Keep the user's own scoring of where the animal was, and compare it with the software's."""
        r = self.results.get(key)
        if r is None or r.analysis is None:
            return
        r.manual_score, r.score_comparison = layer, None
        if layer is not None:
            self._compare_score(r)
        self.changed.emit("manual")

    def _compare_score(self, r: VideoResult) -> None:
        from vole.scoring import compare_layers, scored_stretch, zone_group_layer

        arena = self.arena(next((k for k, v in self.results.items() if v is r), None))
        if arena is None or r.analysis is None or r.manual_score is None:
            return
        stretch = scored_stretch(r.manual_score, r.analysis.result.window_s)  # only what the user scored
        if stretch is None:
            r.score_comparison = None
            return
        t0, t1 = stretch
        automatic = zone_group_layer(r.analysis.result, arena)
        r.score_comparison = compare_layers(r.manual_score, automatic, t0, t1)
        if arena.kind == "y_maze":
            from vole.scoring import compare_sequences

            r.score_comparison["sequence"] = compare_sequences(r.manual_score, automatic, Y_ARM_LABELS, t0, t1)

    def zone_timeline(self, key: str):  # noqa: ANN201
        """Where the animal was on every frame of a video, by the software's zone rule (on the tracks
        the measures came from, corrections included) and, if the video was scored by hand, by the
        person (:class:`vole.scoring.ZoneTimeline`); None before the video is measured or for
        compartments."""
        from vole.scoring import zone_timeline

        r = self.results.get(key)
        arena = self.arena(key)
        if r is None or r.analysis is None or arena is None or self.has_compartments:
            return None
        return zone_timeline(r.analysis.result, arena, r.analysis.tracks, r.manual_score)

    def score_agreement(self) -> dict[str, Any] | None:
        """Agreement between hand scoring and the software across all videos scored by hand
        (``vole.scoring.agreement_across``); None if no video has been scored."""
        from vole.scoring import agreement_across

        comparisons = [r.score_comparison for _, r in self.done_results() if r.score_comparison]
        return agreement_across(comparisons) if comparisons else None

    # ------------------------------------------------------------------ immobility scored by hand
    def immobility_scoring_scheme(self):  # noqa: ANN201
        """The keys for scoring one mouse by hand as still or moving, in the chosen test's words."""
        from vole.scoring import immobility_scheme

        return immobility_scheme(self.assay.still, self.assay.title)

    def set_mouse_score(self, key: str, animal: int, layer: IntervalLayer | None) -> None:
        """Keep the user's own scoring of when one mouse of a compartment video was still, and
        compare it with the software's (None forgets it)."""
        r = self.results.get(key)
        if r is None or r.analysis is None or not self.has_compartments:
            return
        r.mouse_scores.pop(animal, None)
        r.mouse_comparisons.pop(animal, None)
        if layer is not None and len(layer.start_s):
            r.mouse_scores[animal] = layer
        self._compare_mouse_scores(r)
        self.changed.emit("manual")

    def _mouse_window(self, r: VideoResult, animal: int) -> tuple[float, float] | None:
        if r.analysis is None:
            return None
        by_animal = r.analysis.results_by_animal
        if not 0 <= animal < len(by_animal):
            return None
        w = by_animal[animal][1].window_s
        return float(w[0]), float(w[1])

    def _compare_mouse_scores(self, r: VideoResult) -> None:
        """Each scored mouse against the software over the stretch the person scored (inside that
        mouse's window), with the immobility rule now in use."""
        from vole.measures import immobility
        from vole.scoring import compare_layers, immobility_layer, scored_stretch

        r.mouse_comparisons = {}
        if r.analysis is None or not r.mouse_scores or not self.has_compartments:
            return
        tracks = r.analysis.tracks
        for animal, layer in r.mouse_scores.items():
            window = self._mouse_window(r, animal)
            if window is None or animal >= tracks.n_individuals:
                continue
            stretch = scored_stretch(layer, window)
            if stretch is None:
                continue
            imm = immobility(tracks, self.immobility_rule, animal)
            automatic = immobility_layer(tracks.time_s, imm.known, imm.immobile, window)
            r.mouse_comparisons[animal] = compare_layers(layer, automatic, *stretch)

    def immobility_timeline(self, key: str, animal: int):  # noqa: ANN201
        """Still or moving on every frame of one mouse by the software and, if scored by hand, by the
        person (:class:`vole.scoring.ZoneTimeline` with labels ``immobile`` / ``mobile``); None
        before the video is measured or for tests that are not compartment tests."""
        from vole.scoring import immobility_timeline

        r = self.results.get(key)
        imm = self.immobility_of(key, animal)
        window = self._mouse_window(r, animal) if r is not None else None
        if imm is None or window is None:
            return None
        tracks = r.analysis.tracks
        return immobility_timeline(tracks.time_s, tracks.frame, imm.known, imm.immobile, window,
                                   r.mouse_scores.get(animal))

    def threshold_suggestion(self):  # noqa: ANN201
        """The still / moving threshold that best matches every mouse scored by hand, in all videos
        (:class:`vole.calibration.ThresholdSuggestion`); None if no mouse is scored, the scored time is too short,
        or the tracks were made before the test's movement measure existed."""
        from vole.calibration import ScoredMouse, suggest_threshold
        from vole.scoring import scored_stretch

        mice = []
        for v, r in self.done_results():
            by_animal = r.analysis.results_by_animal
            for animal, layer in sorted(r.mouse_scores.items()):
                window = self._mouse_window(r, animal)
                stretch = scored_stretch(layer, window) if window is not None else None
                if stretch is None or animal >= r.analysis.tracks.n_individuals:
                    continue
                name = by_animal[animal][0] if animal < len(by_animal) else str(animal + 1)
                mice.append(ScoredMouse(f"{name} ({v.name})", r.analysis.tracks, animal, layer, stretch))
        return suggest_threshold(mice, self.immobility_rule) if mice else None

    def mouse_score_agreement(self) -> dict[str, Any] | None:
        """Agreement between hand scoring and the software across every mouse scored by hand, in all
        videos (``vole.scoring.agreement_across``); None if no mouse has been scored."""
        from vole.scoring import agreement_across

        comparisons = [c for _, r in self.done_results() for _, c in sorted(r.mouse_comparisons.items())]
        return agreement_across(comparisons) if comparisons else None

    def set_manual_tracks(self, key: str, tracks: Tracks | None) -> None:
        """Keep the positions the user marked by hand, and compare them with the tracking."""
        r = self.results.get(key)
        if r is None or r.analysis is None:
            return
        r.manual_tracks, r.track_comparison = tracks, None
        if tracks is not None:
            self._compare_track(r)
        self.changed.emit("manual")

    def _compare_track(self, r: VideoResult) -> None:
        """Distance between the user's marks and the tracker's body centre on the frames the user
        clicked (the straight lines between clicks are not marks and are left out)."""
        from vole.tracks import FrameState

        if r.tracks is None or r.manual_tracks is None:
            return
        manual = r.manual_tracks
        clicked = np.flatnonzero(manual.state[:, 0] == FrameState.CORRECTED)
        _, im, it = np.intersect1d(manual.frame[clicked], r.tracks.frame, return_indices=True)
        marks = manual.point("body_centre")[clicked[im]].astype(float)
        tracked = r.tracks.point("body_centre")[it].astype(float)
        have = np.isfinite(tracked).all(axis=1)
        d = np.hypot(*(marks[have] - tracked[have]).T)
        r.track_comparison = {
            "n_marks": int(len(clicked)), "n_compared": int(have.sum()),
            "n_tracker_missing": int(len(clicked) - have.sum()),
            "median_px": float(np.median(d)) if len(d) else None,
            "p95_px": float(np.percentile(d, 95)) if len(d) else None,
            "max_px": float(d.max()) if len(d) else None,
            "px_per_cm": self.px_per_cm(next((k for k, v in self.results.items() if v is r), None)),
        }

    def unfinished_videos(self) -> list[VideoEntry]:
        """Good videos without a finished analysis (never run, paused, or failed)."""
        return [v for v in self.good_videos
                if (r := self.results.get(v.key)) is None or r.status != "done"]

    def gallery(self) -> list[GalleryCard]:
        """One card per video, worst first: could not be analysed, then not finished, then the
        least of the test with a position, then the most marked for a look."""
        cards = []
        for v in self.good_videos:
            r = self.results.get(v.key)
            quality = (r.analysis.record.get("quality") or {}) if r is not None and r.analysis is not None else {}
            cards.append(GalleryCard(
                key=v.key, name=v.name, animal=v.animal, group=v.group,
                status=r.status if r is not None else "waiting",
                found_share=quality.get("found_share"), doubtful_share=quality.get("doubtful_share"),
                message=r.message if r is not None and r.status == "error" else ""))
        order = {"error": 0, "cancelled": 1, "waiting": 1, "running": 1, "done": 2}
        return sorted(cards, key=lambda c: (
            order.get(c.status, 1), c.found_share if c.found_share is not None else 2.0,
            -(c.doubtful_share or 0.0), c.name.lower()))

    def group_rows(self) -> tuple[list[dict[str, Any]], list[str], dict[str, str]]:
        """The group table's rows (one per good video), its measure ids and column titles. Values
        are the measures on screen: corrections and trial starts included."""
        definition = self.definition()
        rows = []
        texts: set[str] = set()
        for v in self.good_videos:
            r = self.results.get(v.key)
            status = r.status if r is not None else "not analysed"
            names, groups, treatments = self.animal_names(v.key), self.animal_groups(v.key), self.animal_treatments(v.key)
            columns = {c: self._per_animal(v.key, "column:" + c) for c in self.extra_columns}
            if not (self.has_compartments or self.is_social):  # one animal: one row
                names, groups, treatments = [v.animal or v.stem], [v.group], [v.treatment]
                columns = {c: [self.column_value(v, c)] for c in self.extra_columns}
            done = r is not None and r.status == "done" and r.analysis is not None
            per_animal = r.analysis.results_by_animal if done else [None] * len(names)
            animals = (r.analysis.record.get("animals") or []) if done else []
            for k, name in enumerate(names):
                row: dict[str, Any] = {"video": v.name, "animal": name, "group": groups[k], "treatment": treatments[k],
                                       "subject": self.typed_animal(v.key, k),
                                       "status": status if status != "error" else "could not be analysed",
                                       **{f"column:{c}": vals[k] if k < len(vals) else "" for c, vals in columns.items()}}
                if self.arena_kind in SIDE_CHOICES:  # the per-video choice: drug-paired side, novel object ...
                    from .assays import CHOICE_VALUE_WORDS

                    row["paired_side"] = CHOICE_VALUE_WORDS.get(v.paired_side, v.paired_side) or "not given"
                problems = self.label_problems(v.key)
                if problems:
                    row["status"] = f"{row['status']}; " + "; ".join(problems)
                if done and k < len(per_animal):
                    result = per_animal[k][1]
                    texts |= set(result.texts)
                    row.update(result.values)
                    quality = animals[k]["quality"] if k < len(animals) else (r.analysis.record.get("quality") or {})
                    row["found_share"] = quality.get("found_share")
                elif r is not None and r.status == "done":
                    row["status"] = "measures not ready"
                rows.append(row)
        measures = [m.id for m in definition.measures if m.id not in texts] + ["found_share"]
        titles = {m.id: f"{m.label} ({m.unit})" if m.unit else m.label for m in definition.measures}
        titles["found_share"] = "Share of the test with a position"
        return rows, measures, titles

    def trial_rows(self) -> list[dict[str, Any]]:
        """Alternation over trials, one row per animal (a T-maze): its finished videos in file-name
        order, each the arm chosen (``vole.measures.trials``). Videos whose animal has no name stand
        alone, so their alternation is empty."""
        from vole.measures.trials import natural_key, trial_alternation

        done = {v.key: r for v, r in self.done_results()}
        by_animal: dict[str, list] = {}
        for v in self.good_videos:  # a trial that failed or is not analysed stays in the chain, as a gap
            by_animal.setdefault(v.animal or v.stem, []).append(v)
        rows = []
        for animal, items in sorted(by_animal.items(), key=lambda kv: natural_key(kv[0])):
            items.sort(key=lambda v: natural_key(v.name))
            choices = [str(done[v.key].analysis.result.texts.get("choice", "")) if v.key in done else ""
                       for v in items]
            latencies = [float(getattr(done[v.key].analysis.result, "values", {}).get("choice_latency", math.nan))
                         if v.key in done else math.nan for v in items]
            first = items[0]
            rows.append({"animal": animal, "group": first.group, "treatment": first.treatment,
                         "videos": " ".join(v.name for v in items),
                         "not_analysed": sum(1 for v in items if v.key not in done),
                         **trial_alternation(choices, latencies)})
        return rows

    def write_group_table(self, path: str | Path) -> Path:
        """One table for the study (``vole.export.write_group_table``): a row per video with its
        animal, group and treatment, then mean, SD and n per group."""
        from vole.export import write_group_table

        rows, measures, titles = self.group_rows()
        from .assays import CHOICE_COLUMN

        labels = ({"paired_side": CHOICE_COLUMN.get(self.assay_id, "Choice per video")}
                  if self.arena_kind in SIDE_CHOICES else None)
        head = ["video", "animal", "group", *[f"column:{c}" for c in self.extra_columns], "status"]
        head_titles = {f"column:{c}": c for c in self.extra_columns}
        by = f"column:{self.summary_by}" if self.summary_by in self.extra_columns else "group"
        return write_group_table(path, rows, measures, titles, labels, head=head, head_titles=head_titles,
                                 summary_by=by, summary_title=self.summary_by or "group")

    def run_finished(self) -> bool:
        good = self.good_videos
        if not good:
            return False
        rs = [self.results.get(v.key) for v in good]
        return all(r is not None and r.finished for r in rs) and any(
            r is not None and r.status == "done" for r in rs)

    # ------------------------------------------------------------------ steps
    def confirm(self, step: int) -> None:
        self.confirmed.add(step)
        self.changed.emit("steps")

    def is_complete(self, step: int) -> bool:
        if step == VIDEOS:
            return bool(self.good_videos) and not any(v.loading for v in self.videos)
        if step == ASSAY:  # a test of one's own needs to be built first
            return ASSAY in self.confirmed and (self.assay_id != "custom" or self.custom_test is not None)
        if step == ARENA:
            return ARENA in self.confirmed and self.fit is not None and (
                bool(self.px_per_cm()) or self.has_compartments) and not getattr(self.fit, "missing", list)() and not (
                self.scale_line is not None and self.line_px_per_cm() is None)
        if step == CHECK:
            return self.check_done
        if step == RUN:
            return self.run_finished()
        if step == REVIEW:
            return REVIEW in self.confirmed and self.run_finished()
        if step == VALIDATE:  # done, or knowingly skipped; Results says which
            return VALIDATE in self.confirmed and self.run_finished()
        return False

    def is_reachable(self, step: int) -> bool:
        return all(self.is_complete(s) for s in range(step))

    def summary(self) -> dict[str, Any]:
        return {"videos": [v.name for v in self.videos], "steps": [self.is_complete(s) for s in range(len(STEPS))]}


def _name_range(stem: str, n: int) -> list[str] | None:
    """``n`` animal names from a range in a file name: "TST_MIR357-360_2025" -> MIR357 ... MIR360
    (also "MIR357-MIR360"); None if there is no such range of length ``n``."""
    import re

    for m in re.finditer(r"([A-Za-z]*)(\d+)-(?:([A-Za-z]*))?(\d+)", stem):
        prefix, a, prefix2, b = m.group(1), m.group(2), m.group(3) or "", m.group(4)
        if prefix2 and prefix2 != prefix:
            continue
        first, last = int(a), int(b)
        if len(b) < len(a):  # "357-60": the end shares the start's leading digits
            last = int(a[: len(a) - len(b)] + b)
        if last - first + 1 == n:
            return [f"{prefix}{str(first + k).zfill(len(a))}" for k in range(n)]
    return None
