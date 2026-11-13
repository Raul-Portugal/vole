"""Everything the user has chosen so far, and the results. One object shared by all steps."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import QObject, Signal

from .arena_fit import PlusMazeFit

if TYPE_CHECKING:
    from vole.arena import Arena
    from vole.measures import AssayDefinition
    from vole.pipeline import Analysis
    from vole.tracks import Tracks
    from vole.video import VideoIndex

STEPS = ("Videos", "Assay", "Arena", "Check tracking", "Run", "Review", "Results")
VIDEOS, ASSAY, ARENA, CHECK, RUN, REVIEW, RESULTS = range(len(STEPS))

ENTRY_DEPTH = "depth"  # body centre at least N cm into the arm
ENTRY_SHARE = "share"  # at least 80% of the body in the arm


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


@dataclass
class VideoEntry:
    path: Path
    index: VideoIndex | None = None
    error: str | None = None

    @property
    def key(self) -> str:
        return str(self.path)

    @property
    def name(self) -> str:
        return self.path.name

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
        return timing_note(t.missing_fraction, t.n_gaps)


@dataclass
class VideoResult:
    """One video's run: its progress, then its tracks and measures."""

    status: str = "waiting"  # waiting, running, done, error, cancelled
    progress: float = 0.0
    message: str = ""
    paths: dict[str, str] = field(default_factory=dict)
    tracks: Tracks | None = None
    analysis: Analysis | None = None
    start_s: float | None = None  # the trial start in use (None: as detected)
    comparison: dict[str, dict[str, float]] | None = None

    @property
    def finished(self) -> bool:
        return self.status in ("error", "cancelled") or (self.status == "done" and self.analysis is not None)


class Session(QObject):
    """The shared state of the guided flow. Emits ``changed(what)`` after every change."""

    changed = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self.videos: list[VideoEntry] = []
        self.duration_min: float = 5.0
        self.entry_rule: str = ENTRY_DEPTH
        self.entry_depth_cm: float = 2.0
        self.fit: PlusMazeFit | None = None
        self.polarity: str = "dark"
        self.animal_length_cm: float = 9.0
        self.check_done: bool = False
        self.out_dir: Path | None = None
        self.results: dict[str, VideoResult] = {}
        self.confirmed: set[int] = set()  # steps the user has said they are done with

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
        self._reset_from(ARENA, results=True)  # the maze fit should be checked on the new video
        self.changed.emit("videos")
        return entry

    def set_index(self, key: str, index: VideoIndex | None, error: str | None = None) -> None:
        entry = self.video(key)
        if entry is None:
            return
        entry.index, entry.error = index, error
        if index is not None and self.fit is None:
            self.fit = PlusMazeFit.default_for(index.width, index.height)
        self.changed.emit("videos")

    def remove_video(self, key: str) -> None:
        self.videos = [v for v in self.videos if v.key != key]
        self.results.pop(key, None)
        self._reset_from(ARENA, results=True)
        self.changed.emit("videos")

    # ------------------------------------------------------------------ assay
    def definition(self) -> AssayDefinition:
        from vole.measures import elevated_plus_maze

        base = elevated_plus_maze()
        if self.entry_rule == ENTRY_SHARE:
            rule = replace(base.zone_rule, point="body_share", body_share=0.8)
        else:
            rule = replace(base.zone_rule, point="body_centre", entry_depth_cm=float(self.entry_depth_cm))
        return replace(base, duration_s=float(self.duration_min) * 60.0, zone_rule=rule)

    def entry_rule_words(self) -> str:
        if self.entry_rule == ENTRY_SHARE:
            return "at least 80% of the body is in the arm"
        return f"the body centre is at least {self.entry_depth_cm:g} cm into the arm"

    def set_assay(self, duration_min: float, entry_rule: str, depth_cm: float) -> None:
        if (duration_min, entry_rule, depth_cm) == (self.duration_min, self.entry_rule, self.entry_depth_cm):
            return
        self.duration_min, self.entry_rule, self.entry_depth_cm = duration_min, entry_rule, depth_cm
        self.remeasure_all()
        self.changed.emit("assay")

    # ------------------------------------------------------------------ arena and tracking
    def arena(self) -> Arena | None:
        return self.fit.to_arena() if self.fit is not None else None

    def set_fit(self, fit: PlusMazeFit) -> None:
        self.fit = fit
        self._reset_from(CHECK, results=True)
        self.changed.emit("fit")

    def set_tracking(self, polarity: str, animal_length_cm: float) -> None:
        if (polarity, animal_length_cm) == (self.polarity, self.animal_length_cm):
            return
        self.polarity, self.animal_length_cm = polarity, animal_length_cm
        self._reset_from(CHECK, results=True)
        self.changed.emit("tracking")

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
        r.tracks, r.status, r.progress = tracks, "done", 1.0
        r.start_s = tracks.attrs.get("trial_start_s")
        self.remeasure(key, emit=False)
        self.changed.emit("results")

    def remeasure(self, key: str, emit: bool = True) -> None:
        from vole.pipeline import measure

        r = self.results.get(key)
        arena = self.arena()
        if r is None or r.tracks is None or arena is None:
            return
        r.analysis = measure(Path(key), r.tracks, arena, self.definition(), start_s=r.start_s)
        r.comparison = None
        if emit:
            self.changed.emit("measures")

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
        r.start_s = float(start_s)
        self.remeasure(key)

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
        if step == ASSAY:
            return ASSAY in self.confirmed
        if step == ARENA:
            return ARENA in self.confirmed and self.fit is not None and bool(self.fit.px_per_cm)
        if step == CHECK:
            return self.check_done
        if step == RUN:
            return self.run_finished()
        if step == REVIEW:
            return REVIEW in self.confirmed and self.run_finished()
        return False

    def is_reachable(self, step: int) -> bool:
        return all(self.is_complete(s) for s in range(step))

    def summary(self) -> dict[str, Any]:
        return {"videos": [v.name for v in self.videos], "steps": [self.is_complete(s) for s in range(len(STEPS))]}
