"""Small pictures of one animal alone, aligned to its body, for learning what each animal looks like.

Each picture is cut from the full-resolution frame around the body centre, turned so the body runs
from left (tail) to right (nose), scaled so the body is about ``BODY_SHARE`` of the picture wide, and
everything outside the animal's own outline (widened by a pixel or two) is blanked, so the floor and
any other animal near it cannot be learned. Grey levels are stored relative to the floor around the
animal, so a brighter or darker part of the arena does not change the picture much.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import cv2
import numpy as np

CROP_PX = int(os.environ.get("VOLE_CROP_PX", "40"))  # the picture is CROP_PX x CROP_PX (idtracker.ai's benchmark size)
BODY_SHARE = 0.85  # the body (nose to tail base) spans this share of the picture's width
MASK_GROW_PX = 2  # the outline is widened by this many picture pixels


def crop_animal(gray: np.ndarray, centre: tuple[float, float], orientation: float, body_px: float,
                outline: np.ndarray) -> np.ndarray | None:
    """The aligned, masked picture of one animal (``int8``, ``CROP_PX`` square; 0 outside the animal),
    or None when it would fall mostly outside the frame.

    ``gray`` is the full frame; ``centre``, ``outline`` (n x 2) and ``body_px`` are in its pixels;
    ``orientation`` is the direction from tail base to nose (radians, image coordinates)."""
    scale = CROP_PX * BODY_SHARE / max(body_px, 1.0)
    cx, cy = float(centre[0]), float(centre[1])
    h, w = gray.shape[:2]
    reach = 0.5 * CROP_PX / scale
    if cx < -reach / 2 or cy < -reach / 2 or cx > w + reach / 2 or cy > h + reach / 2:
        return None
    # rotate the body axis onto +x, scale, and put the centre in the middle of the picture
    m = cv2.getRotationMatrix2D((cx, cy), float(np.degrees(orientation)), scale)
    m[0, 2] += CROP_PX / 2 - cx
    m[1, 2] += CROP_PX / 2 - cy
    pic = cv2.warpAffine(gray, m, (CROP_PX, CROP_PX), flags=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    poly = np.c_[outline.astype(np.float64), np.ones(len(outline))] @ m.T
    mask = np.zeros((CROP_PX, CROP_PX), np.uint8)
    cv2.fillPoly(mask, [np.round(poly * 16).astype(np.int32)], 1, lineType=cv2.LINE_8, shift=4)
    if mask.sum() < 20:
        return None
    if MASK_GROW_PX:
        mask = cv2.dilate(mask, np.ones((2 * MASK_GROW_PX + 1,) * 2, np.uint8))
    floor = pic[mask == 0]
    level = float(np.median(floor)) if floor.size > 20 else float(np.median(pic))
    out = np.clip(np.rint((pic - level) / 2.0), -127, 127)  # half a grey level per step
    out[mask == 0] = 0
    return out.astype(np.int8)


def as_float(pics: np.ndarray) -> np.ndarray:
    """Stored pictures as the network's input: float32, about -1 to 1 for a dark animal on a light floor."""
    return pics.astype(np.float32) * (2.0 / 128.0)


@dataclass
class CropStore:
    """Pictures of animals alone, gathered during tracking. ``label`` is the tracker's own label (the
    track the picture belongs to), ``frame`` the frame number, ``time_s`` its time."""

    pics: list[np.ndarray] = field(default_factory=list)
    label: list[int] = field(default_factory=list)
    frame: list[int] = field(default_factory=list)
    time_s: list[float] = field(default_factory=list)

    def add(self, pic: np.ndarray, label: int, frame: int, time_s: float) -> None:
        self.pics.append(pic)
        self.label.append(int(label))
        self.frame.append(int(frame))
        self.time_s.append(float(time_s))

    def __len__(self) -> int:
        return len(self.pics)

    def arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if not self.pics:
            return (np.zeros((0, CROP_PX, CROP_PX), np.int8), np.zeros(0, int), np.zeros(0, int), np.zeros(0))
        return (np.stack(self.pics), np.array(self.label), np.array(self.frame), np.array(self.time_s))

    def flip(self, index: np.ndarray) -> None:
        """Turn the given pictures by half a turn (the head was at the other end)."""
        for k in np.flatnonzero(index):
            self.pics[k] = np.ascontiguousarray(self.pics[k][::-1, ::-1])
