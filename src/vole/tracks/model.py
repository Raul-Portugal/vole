"""The one data model every tracking method writes and every measure reads.

A :class:`Tracks` object describes one video: for each analysed frame a timestamp, and for each
animal a set of named points with a confidence each, an optional body outline, outline measures,
and a per-frame state. Ground truth for synthetic videos uses the same structure, so accuracy is
measured by comparing two ``Tracks``.

Conventions (do not change without updating docs/DESIGN.md and the file format version):

* Coordinates are raw image pixels, ``x`` to the right and ``y`` down, with ``(0, 0)`` the centre
  of the top-left pixel. They are never overwritten by calibration or smoothing.
* ``time_s`` is seconds since the first frame of the video, taken from frame timestamps. It is
  never ``frame / fps``.
* Missing values are ``NaN``. A tracker that cannot see the animal writes ``NaN`` and state
  ``NOT_FOUND``; it never invents a position.
* ``orientation`` is the heading in radians, pointing from tail base to nose, measured with
  ``atan2(dy, dx)`` in image coordinates (so 0 is "facing right", +pi/2 is "facing down").
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any

import numpy as np

# Standard point names written by the fast (classical) tracker. Pose models add more.
BODY_CENTRE = "body_centre"  # centre of the body with the tail excluded
NOSE = "nose"
TAIL_BASE = "tail_base"
CLASSICAL_KEYPOINTS = (BODY_CENTRE, NOSE, TAIL_BASE)


class FrameState(IntEnum):
    """What is known about one animal on one frame."""

    NOT_ANALYSED = 0  # outside the analysis window, or not processed
    GOOD = 1  # found, and nothing looked unusual
    DOUBTFUL = 2  # found, but something looked unusual; worth a look
    NOT_FOUND = 3  # no plausible animal; position is NaN
    INTERPOLATED = 4  # position filled in between two found frames
    CORRECTED = 5  # position set by the user


@dataclass
class Outlines:
    """Body outlines stored compactly: one polygon (or none) per frame per animal.

    ``points`` holds all polygon vertices one after another as ``(x, y)`` pixels.
    ``offsets`` has ``n_frames * n_individuals + 1`` entries; the polygon for frame ``t`` and
    animal ``i`` is ``points[offsets[t * n_individuals + i] : offsets[t * n_individuals + i + 1]]``.
    An empty slice means "no outline".
    """

    points: np.ndarray  # (N, 2) float32
    offsets: np.ndarray  # (T * I + 1,) int64
    n_individuals: int

    @classmethod
    def empty(cls, n_frames: int, n_individuals: int) -> Outlines:
        return cls(
            points=np.zeros((0, 2), np.float32),
            offsets=np.zeros(n_frames * n_individuals + 1, np.int64),
            n_individuals=n_individuals,
        )

    @classmethod
    def from_polygons(cls, polygons: list[list[np.ndarray | None]]) -> Outlines:
        """Build from ``polygons[t][i]``: an ``(n, 2)`` array, or ``None`` for no outline."""
        n_frames = len(polygons)
        n_ind = len(polygons[0]) if n_frames else 0
        counts = np.zeros(n_frames * n_ind, np.int64)
        chunks = []
        for t, row in enumerate(polygons):
            if len(row) != n_ind:
                raise ValueError("every frame must list the same number of animals")
            for i, poly in enumerate(row):
                if poly is None or len(poly) == 0:
                    continue
                p = np.asarray(poly, np.float32).reshape(-1, 2)
                counts[t * n_ind + i] = len(p)
                chunks.append(p)
        offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        points = np.concatenate(chunks) if chunks else np.zeros((0, 2), np.float32)
        return cls(points=points, offsets=offsets, n_individuals=n_ind)

    @property
    def n_frames(self) -> int:
        return (len(self.offsets) - 1) // max(self.n_individuals, 1)

    def get(self, t: int, i: int = 0) -> np.ndarray:
        """The polygon for frame ``t`` and animal ``i`` as ``(n, 2)``; empty if there is none."""
        k = t * self.n_individuals + i
        return self.points[self.offsets[k] : self.offsets[k + 1]]


@dataclass
class IntervalLayer:
    """A behaviour layer: time intervals, each with a label and an animal.

    Manual scoring, detected immobility, and (later) classifier or syllable output are all layers.
    """

    name: str
    source: str  # e.g. "manual:<scorer>", "auto:immobility", "truth"
    start_s: np.ndarray  # (N,) float64
    stop_s: np.ndarray  # (N,) float64
    label: list[str]  # N labels
    individual: list[str]  # N animal names

    def __post_init__(self) -> None:
        self.start_s = np.asarray(self.start_s, np.float64)
        self.stop_s = np.asarray(self.stop_s, np.float64)
        n = len(self.start_s)
        if not (len(self.stop_s) == len(self.label) == len(self.individual) == n):
            raise ValueError("start_s, stop_s, label and individual must have the same length")
        if np.any(self.stop_s < self.start_s):
            raise ValueError("an interval ends before it starts")


@dataclass
class Tracks:
    """Frame-by-frame data for one video. See the module docstring for conventions."""

    time_s: np.ndarray  # (T,) float64, seconds from the first video frame
    frame: np.ndarray  # (T,) int64, index of the video frame in presentation order
    individuals: list[str]
    keypoints: list[str]
    position: np.ndarray  # (T, I, K, 2) float32 pixels, NaN where missing
    confidence: np.ndarray  # (T, I, K) float32 in [0, 1], NaN where missing
    state: np.ndarray  # (T, I) uint8 FrameState
    frame_confidence: np.ndarray  # (T, I) float32 in [0, 1], NaN where not applicable
    area: np.ndarray  # (T, I) float32 body area in pixels^2 (tail excluded)
    orientation: np.ndarray  # (T, I) float32 heading in radians
    length: np.ndarray  # (T, I) float32 body long axis in pixels
    width: np.ndarray  # (T, I) float32 body short axis in pixels
    outlines: Outlines
    layers: dict[str, IntervalLayer] = field(default_factory=dict)
    attrs: dict[str, Any] = field(default_factory=dict)  # JSON-serialisable
    # other per-frame numbers for each animal, (T, I) float32, NaN where missing; e.g.
    # "changed_share" (how much of the animal's outline changed since the previous frame)
    signals: dict[str, np.ndarray] = field(default_factory=dict)

    # ------------------------------------------------------------------ construction
    @classmethod
    def empty(
        cls,
        time_s: np.ndarray,
        frame: np.ndarray | None = None,
        individuals: list[str] | tuple[str, ...] = ("animal_1",),
        keypoints: list[str] | tuple[str, ...] = CLASSICAL_KEYPOINTS,
        attrs: dict[str, Any] | None = None,
    ) -> Tracks:
        """All-missing tracks of the right shape, ready to be filled in."""
        time_s = np.asarray(time_s, np.float64)
        n_t, n_i, n_k = len(time_s), len(individuals), len(keypoints)
        if frame is None:
            frame = np.arange(n_t, dtype=np.int64)

        def nan(*shape: int) -> np.ndarray:
            return np.full(shape, np.nan, np.float32)

        return cls(
            time_s=time_s,
            frame=np.asarray(frame, np.int64),
            individuals=list(individuals),
            keypoints=list(keypoints),
            position=nan(n_t, n_i, n_k, 2),
            confidence=nan(n_t, n_i, n_k),
            state=np.zeros((n_t, n_i), np.uint8),
            frame_confidence=nan(n_t, n_i),
            area=nan(n_t, n_i),
            orientation=nan(n_t, n_i),
            length=nan(n_t, n_i),
            width=nan(n_t, n_i),
            outlines=Outlines.empty(n_t, n_i),
            attrs=dict(attrs or {}),
        )

    # ------------------------------------------------------------------ basics
    @property
    def n_frames(self) -> int:
        return len(self.time_s)

    @property
    def n_individuals(self) -> int:
        return len(self.individuals)

    def keypoint_index(self, name: str) -> int:
        try:
            return self.keypoints.index(name)
        except ValueError:
            raise KeyError(f"no point named {name!r}; this track has {self.keypoints}") from None

    def has_keypoint(self, name: str) -> bool:
        return name in self.keypoints

    def point(self, name: str, individual: int = 0) -> np.ndarray:
        """Positions of one named point for one animal, ``(T, 2)`` pixels."""
        return self.position[:, individual, self.keypoint_index(name), :]

    def found(self, individual: int = 0) -> np.ndarray:
        """Boolean ``(T,)``: frames where this animal has a position from any source."""
        s = self.state[:, individual]
        return (
            (s == FrameState.GOOD)
            | (s == FrameState.DOUBTFUL)
            | (s == FrameState.INTERPOLATED)
            | (s == FrameState.CORRECTED)
        )

    # ------------------------------------------------------------------ checks
    def validate(self) -> None:
        """Raise ``ValueError`` if shapes or conventions are broken."""
        n_t, n_i, n_k = self.n_frames, self.n_individuals, len(self.keypoints)
        expect = {
            "frame": (n_t,),
            "position": (n_t, n_i, n_k, 2),
            "confidence": (n_t, n_i, n_k),
            "state": (n_t, n_i),
            "frame_confidence": (n_t, n_i),
            "area": (n_t, n_i),
            "orientation": (n_t, n_i),
            "length": (n_t, n_i),
            "width": (n_t, n_i),
        }
        for name, shape in expect.items():
            got = getattr(self, name).shape
            if got != shape:
                raise ValueError(f"{name} has shape {got}, expected {shape}")
        if len(set(self.individuals)) != n_i or len(set(self.keypoints)) != n_k:
            raise ValueError("animal names and point names must be unique")
        if n_t > 1 and np.any(np.diff(self.time_s) <= 0):
            raise ValueError("time_s must increase from frame to frame")
        if n_t > 1 and np.any(np.diff(self.frame) <= 0):
            raise ValueError("frame indices must increase")
        if self.outlines.n_individuals != n_i or len(self.outlines.offsets) != n_t * n_i + 1:
            raise ValueError("outlines do not match the number of frames and animals")
        for name, values in self.signals.items():
            if values.shape != (n_t, n_i):
                raise ValueError(f"signal {name!r} has shape {values.shape}, expected {(n_t, n_i)}")
        if self.state.size and int(self.state.max()) > max(FrameState):
            raise ValueError("state contains an unknown value")
        # The central promise: a frame marked NOT_FOUND carries no position.
        not_found = self.state == FrameState.NOT_FOUND
        if np.any(np.isfinite(self.position[not_found])):
            raise ValueError("a frame marked NOT_FOUND has a position")
