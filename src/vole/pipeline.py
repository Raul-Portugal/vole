"""One video in, tracks and assay measures out. This is what the application and batch runs call."""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from vole import __version__
from vole.arena import Arena
from vole.measures import AssayDefinition, AssayResult, compute_assay
from vole.tracking.classical.tracker import ClassicalParams, track_video
from vole.tracking.context import TrackerContext
from vole.tracks import Tracks
from vole.video import build_index


@dataclass
class Analysis:
    video: Path
    tracks: Tracks
    result: AssayResult
    record: dict[str, Any]  # the run record: everything needed to reproduce the numbers


def code_revision() -> str:
    """The exact revision of the source code, when running from a git checkout."""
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
    index = build_index(video)
    context = TrackerContext(
        arena_mask=arena.floor_mask(index.width, index.height), px_per_cm=arena.px_per_cm,
        polarity=polarity, animal_length_cm=animal_length_cm, zones=dict(arena.zones),
    )
    return track_video(video, context, params, progress)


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
