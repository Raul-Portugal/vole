"""One video in, tracks and assay measures out. This is what the application and batch runs call."""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

from vole import __version__
from vole.arena import Arena
from vole.export import write_frames_csv, write_long_csv, write_run_record, write_wide_csv
from vole.measures import AssayDefinition, AssayResult, compute_assay
from vole.tracking.classical.tracker import (
    ClassicalParams,
    FramePreview,
    preview_frames,
    track_video,
)
from vole.tracking.context import TrackerContext
from vole.tracks import Tracks, save_tracks
from vole.video import build_index


@dataclass
class Analysis:
    video: Path
    tracks: Tracks
    result: AssayResult
    record: dict[str, Any]  # the run record: everything needed to reproduce the numbers


@lru_cache(maxsize=1)
def code_revision() -> str:
    """The exact revision of the source code, when running from a git checkout (looked up once
    per program run)."""
    if getattr(sys, "frozen", False):  # a packaged copy: the revision was written in at build time
        try:
            return (Path(sys._MEIPASS) / "vole_revision.txt").read_text(encoding="utf-8").strip()
        except (OSError, AttributeError):
            return "unknown"
    try:
        root = Path(__file__).resolve().parents[2]
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root, capture_output=True,
                             text=True, timeout=5)
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True,
                               text=True, timeout=5).stdout.strip()
        if out.returncode == 0:
            return out.stdout.strip() + ("+changes" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        pass
    return "unknown"


def track(
    video: str | Path, arena: Arena, polarity: str = "dark", animal_length_cm: float = 9.0,
    params: ClassicalParams | None = None, progress: Callable[[float], bool | None] | None = None,
) -> Tracks:
    """Track the animal in one video with the fast tracker."""
    return track_video(video, _context(video, arena, polarity, animal_length_cm), params, progress)


def _context(video: str | Path, arena: Arena, polarity: str, animal_length_cm: float) -> TrackerContext:
    index = build_index(video)
    return TrackerContext(
        arena_mask=arena.floor_mask(index.width, index.height), px_per_cm=arena.px_per_cm,
        polarity=polarity, animal_length_cm=animal_length_cm, zones=dict(arena.zones),
    )


def preview(
    video: str | Path, arena: Arena, frame_numbers: list[int], polarity: str = "dark",
    animal_length_cm: float = 9.0, params: ClassicalParams | None = None,
) -> list[FramePreview]:
    """What the fast tracker finds on a few chosen frames, to check settings before a run."""
    return preview_frames(video, _context(video, arena, polarity, animal_length_cm), frame_numbers, params)


def save_analysis(analysis: Analysis, arena: Arena, out_dir: str | Path) -> dict[str, Path]:
    """Write everything about one analysed video into ``out_dir``: the track file, the per-frame
    table, the measures (long and wide tables) and the run record. Returns the paths."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = analysis.video.stem
    results = {analysis.video.name: analysis.result}
    return {
        "tracks": save_tracks(analysis.tracks, out / f"{stem}_tracks.h5"),
        "frames": write_frames_csv(out / f"{stem}_frames.csv", analysis.tracks, arena, analysis.result),
        "measures_long": write_long_csv(out / f"{stem}_measures_long.csv", results),
        "measures_wide": write_wide_csv(out / f"{stem}_measures_wide.csv", results),
        "run_record": write_run_record(out / f"{stem}_run.json", analysis.record),
    }


def measure(
    video: str | Path, tracks: Tracks, arena: Arena, definition: AssayDefinition,
    start_s: float | None = None, duration_s: float | None = None,
) -> Analysis:
    """Compute an assay's measures from existing tracks and assemble the run record."""
    result = compute_assay(tracks, arena, definition, start_s=start_s, duration_s=duration_s)
    record = {
        "software": "vole",
        "version": __version__,
        "code_revision": code_revision(),
        "computed_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "video": {"name": Path(video).name, **tracks.attrs.get("video", {})},
        "tracker": {
            "name": tracks.attrs.get("tracker"),
            "version": tracks.attrs.get("version"),
            "params": tracks.attrs.get("params"),
            "polarity": tracks.attrs.get("polarity"),
            "working_scale": tracks.attrs.get("working_scale"),
            "trial_start_found_s": tracks.attrs.get("trial_start_s"),
        },
        "arena": arena.to_dict(),
        "assay": definition.to_dict(),
        "analysis": result.settings | {"window_s": list(result.window_s)},
        "warnings": list(result.warnings),
    }
    return Analysis(video=Path(video), tracks=tracks, result=result, record=record)


def analyse_video(
    video: str | Path, arena: Arena, definition: AssayDefinition, polarity: str = "dark",
    animal_length_cm: float = 9.0, params: ClassicalParams | None = None,
    start_s: float | None = None, duration_s: float | None = None,
    progress: Callable[[float], bool | None] | None = None,
) -> Analysis:
    """Track one video and compute an assay's measures."""
    tracks = track(video, arena, polarity, animal_length_cm, params, progress)
    return measure(video, tracks, arena, definition, start_s, duration_s)


def default_params_dict() -> dict[str, Any]:
    return asdict(ClassicalParams())
