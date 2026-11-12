"""Frame-by-frame track data: the model and its file format."""

from .io import FORMAT_VERSION, load_tracks, save_tracks
from .model import (
    BODY_CENTRE,
    CLASSICAL_KEYPOINTS,
    NOSE,
    TAIL_BASE,
    FrameState,
    IntervalLayer,
    Outlines,
    Tracks,
)

__all__ = [
    "BODY_CENTRE",
    "CLASSICAL_KEYPOINTS",
    "FORMAT_VERSION",
    "NOSE",
    "TAIL_BASE",
    "FrameState",
    "IntervalLayer",
    "Outlines",
    "Tracks",
    "load_tracks",
    "save_tracks",
]
