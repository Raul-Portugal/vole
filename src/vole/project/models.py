"""Plain data records returned by the project store."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

RUN_KINDS = ("classical", "pose", "manual", "import")
RUN_STATES = ("queued", "running", "done", "failed", "cancelled")


@dataclass(frozen=True)
class Subject:
    """One animal in the study."""

    id: int
    name: str
    group: str | None = None
    treatment: str | None = None
    sex: str | None = None
    notes: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""


@dataclass(frozen=True)
class Video:
    """One video file known to the project."""

    id: int
    rel_path: str | None
    abs_path: str
    fingerprint: str
    n_frames: int
    duration_s: float
    width: int
    height: int
    nominal_fps: float
    size_bytes: int
    excluded: bool
    exclusion_reason: str | None
    added_at: str


@dataclass(frozen=True)
class Arena:
    """One saved version of an arena definition."""

    id: int
    name: str
    version: int
    definition: dict[str, Any]
    created_at: str


@dataclass(frozen=True)
class Run:
    """One analysis of one video with one complete set of settings."""

    id: int
    video_id: int
    kind: str
    status: str
    record: dict[str, Any]
    record_sha256: str
    worker_id: str | None
    progress: float
    tracks_relpath: str | None
    error: str | None
    created_at: str
    started_at: str | None
    heartbeat_at: str | None
    finished_at: str | None
    attempts: int = 0  # times taken back from a worker that went silent
    stage: str | None = None  # what a running analysis is doing ("learning the empty arena")


@dataclass(frozen=True)
class RunState:
    """The few fields of a run the window checks several times a second (no settings parsed)."""

    id: int
    status: str
    progress: float
    stage: str | None
    worker_id: str | None
    error: str | None


@dataclass(frozen=True)
class ResultRow:
    """One measure for one individual from one run."""

    run_id: int
    assay: str
    measure: str
    individual: str
    value: float | None
    unit: str
    definition: str
    stale: bool
