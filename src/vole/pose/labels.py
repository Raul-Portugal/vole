"""Skeletons and labelled frames: what a pose model is trained from.

A labelled frame is either a frame of a video (``video`` + ``frame``, read with Vole's exact
reader) or an image file (frames imported from DeepLabCut). Label sets are saved as JSON so a person
can read them; images are referenced, never copied.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

LABELS_FORMAT = "vole-pose-labels"
LABELS_VERSION = 1


@dataclass
class Skeleton:
    """The named points of a pose model.

    ``pairs`` are left/right twins (swapped when a picture is mirrored in training). ``length`` is
    the two points whose distance is the animal's length (sets the crop size). ``standard`` maps
    Vole's standard points (``body_centre``, ``nose``, ``tail_base``) to points of this skeleton.
    """

    name: str
    points: list[str]
    pairs: list[tuple[str, str]] = field(default_factory=list)
    length: tuple[str, str] | None = None
    standard: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if len(set(self.points)) != len(self.points) or not self.points:
            raise ValueError("a skeleton needs at least one point and unique point names")
        for a, b in self.pairs:
            if a not in self.points or b not in self.points:
                raise ValueError(f"pair ({a}, {b}) names a point not in the skeleton")
        if self.length and any(p not in self.points for p in self.length):
            raise ValueError("the length points must be in the skeleton")
        for v in self.standard.values():
            if v not in self.points:
                raise ValueError(f"{v!r} is not in the skeleton")

    def flip_permutation(self) -> list[int]:
        perm = list(range(len(self.points)))
        for a, b in self.pairs:
            i, j = self.points.index(a), self.points.index(b)
            perm[i], perm[j] = j, i
        return perm

    def to_json(self) -> dict:
        return {"name": self.name, "points": self.points, "pairs": [list(p) for p in self.pairs],
                "length": list(self.length) if self.length else None, "standard": self.standard}

    @classmethod
    def from_json(cls, d: dict) -> Skeleton:
        return cls(d["name"], list(d["points"]), [tuple(p) for p in d.get("pairs", [])],
                   tuple(d["length"]) if d.get("length") else None, dict(d.get("standard", {})))


# Presets. Top view. "mouse_topview_8" is the default for exploration tests (nose, ears, neck,
# body centre, hips, tail base); names follow common DeepLabCut and SLEAP usage.
PRESETS: dict[str, Skeleton] = {
    "mouse_4": Skeleton(
        "mouse_4", ["nose", "left_ear", "right_ear", "tail_base"],
        [("left_ear", "right_ear")], ("nose", "tail_base"),
        {"nose": "nose", "tail_base": "tail_base"},
    ),
    "mouse_topview_8": Skeleton(
        "mouse_topview_8",
        ["nose", "left_ear", "right_ear", "neck", "body_centre", "left_hip", "right_hip",
         "tail_base"],
        [("left_ear", "right_ear"), ("left_hip", "right_hip")], ("nose", "tail_base"),
        {"nose": "nose", "tail_base": "tail_base", "body_centre": "body_centre"},
    ),
}


@dataclass
class LabelledFrame:
    """One labelled picture. ``xy`` is ``(points, 2)`` pixels, NaN where not labelled
    (hidden or not yet done)."""

    xy: np.ndarray
    video: str | None = None  # path of the video, when the frame comes from one
    frame: int | None = None  # presentation-order frame number in that video
    image: str | None = None  # path of an image file, when it does not
    group: str = ""  # which recording it comes from (held-out frames are chosen by group)

    def __post_init__(self) -> None:
        self.xy = np.asarray(self.xy, np.float32)
        if (self.video is None) == (self.image is None):
            raise ValueError("a labelled frame comes from a video frame or an image, not both")
        if not self.group:
            self.group = Path(self.video or self.image or "").parent.name if self.image else \
                Path(self.video or "").stem


@dataclass
class LabelStore:
    skeleton: Skeleton
    frames: list[LabelledFrame] = field(default_factory=list)

    def n_labelled(self) -> int:
        return sum(1 for f in self.frames if np.isfinite(f.xy).any())

    def save(self, path: str | os.PathLike) -> Path:
        path = Path(path)
        doc = {
            "format": LABELS_FORMAT, "version": LABELS_VERSION, "skeleton": self.skeleton.to_json(),
            "frames": [
                {"video": f.video, "frame": f.frame, "image": f.image, "group": f.group,
                 "xy": [[None if not np.isfinite(v) else round(float(v), 3) for v in p]
                        for p in f.xy]}
                for f in self.frames
            ],
        }
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(doc, indent=1), encoding="utf-8")
        os.replace(tmp, path)
        return path

    @classmethod
    def load(cls, path: str | os.PathLike) -> LabelStore:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        if doc.get("format") != LABELS_FORMAT:
            raise ValueError(f"{Path(path).name} is not a Vole label file")
        sk = Skeleton.from_json(doc["skeleton"])
        frames = [
            LabelledFrame(np.array([[np.nan if v is None else v for v in p] for p in f["xy"]],
                                   np.float32),
                          f.get("video"), f.get("frame"), f.get("image"), f.get("group", ""))
            for f in doc["frames"]
        ]
        return cls(sk, frames)


def from_dlc_labels(csv_paths: list[str | os.PathLike], project_dir: str | os.PathLike,
                    skeleton: Skeleton | None = None) -> LabelStore:
    """A label store from DeepLabCut ``CollectedData_*.csv`` files (one per labelled video)."""
    from vole.pose.importers import read_dlc_labels

    project_dir = Path(project_dir)
    frames: list[LabelledFrame] = []
    points: list[str] | None = None
    for p in csv_paths:
        s = read_dlc_labels(p)
        if points is None:
            points = s.points
        elif s.points != points:
            raise ValueError(f"{Path(p).name} labels other points ({s.points}) than {points}")
        for fr in s.frames:
            img = project_dir / fr.image
            frames.append(LabelledFrame(fr.xy[0], image=str(img), group=Path(fr.image).parent.name))
    assert points is not None
    if skeleton is None:
        from vole.pose.importers import guess_standard_points

        std = guess_standard_points(points)
        length = (std["nose"], std["tail_base"]) if "nose" in std and "tail_base" in std else None
        lefts = [q for q in points if q.lower().startswith("left")]
        pairs = []
        for q in lefts:
            twin = "right" + q[4:]
            for r in points:
                if r.lower() == twin.lower():
                    pairs.append((q, r))
        skeleton = Skeleton("imported", points, pairs, length, std)
    return LabelStore(skeleton, frames)


def read_picture(f: LabelledFrame) -> np.ndarray:
    """The labelled picture, grey uint8."""
    import cv2

    if f.image is not None:
        img = cv2.imread(f.image, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f.image)
        return img
    from vole.video.reader import VideoReader

    with VideoReader(f.video) as r:
        return r.read(int(f.frame), fmt="gray")
