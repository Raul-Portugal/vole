"""Animals that rested in one place for a whole video, taken back out of the learned empty arena.

The empty arena is learned from frames sampled across one video. When animals sleep in one spot for nearly the
whole video (four mice in a heap for an hour of a home-cage recording), that spot shows an animal in almost every
sample and the heap becomes part of the "empty" arena: the tracker then never sees it. The ghost rule
(``tracker._uncover_resting_animal``) repairs this from the video's own frames in which the animal was elsewhere;
a heap that never left gives it none.

Here frames sampled from *other* recordings of the same arena (the hours before and after, in a home cage) say
what the spot looks like without the animals. The arena learned from those frames alone may be wrong elsewhere (the
mice move the nest and the bedding), so it replaces this video's arena only where both hold:

- this video's arena is darker there (for a dark animal) than the other recordings' arena by at least what the
  tracker counts as unusual, and
- this video's arena is there darker than the typical floor by as much: as dark as an animal, not as a patch of
  bedding left where a bright nest used to be.

Patches smaller than a fraction of an animal are left alone. Nothing changes for a video tracked without other
recordings (the default everywhere outside the home cage).
"""

from __future__ import annotations

import cv2
import numpy as np

from .background import NOISE_FLOOR, BackgroundModel, brightness_gain, build_background

MIN_PATCH_SHARE = 0.3  # a repaired patch is at least this share of one animal's expected area
GROW_PX = 2  # the rim of an absorbed animal is faint: take a little more


def repair_absorbed(background: BackgroundModel, others: np.ndarray, floor: np.ndarray, area: np.ndarray,
                    z_threshold: float, min_difference: float, expected_area: float
                    ) -> tuple[BackgroundModel, dict]:
    """``background`` with animals absorbed into it replaced by what ``others`` (N, H, W grey frames of the same
    arena at the same size, from other recordings) show. ``floor``: where brightness is compared; ``area``: where
    a repair may be made (the floor and the band the animal may lean over). Returns the model and a record."""
    record: dict = {"other_frames": int(len(others)), "repaired_px": 0, "patches": 0}
    if background.polarity not in ("dark", "light") or len(others) < 5:
        record["why"] = "not done: needs a dark or a light animal and at least 5 frames from other recordings"
        return background, record
    sign = 1.0 if background.polarity == "dark" else -1.0
    gains = np.array([brightness_gain(f, background.level, floor) for f in others], np.float32)
    data = np.clip(others.astype(np.float32) * gains[:, None, None], 0, 255)
    pooled = build_background(data, background.polarity, floor, resting_area=floor)
    noise = np.maximum(np.maximum(background.noise, pooled.noise), NOISE_FLOOR)
    thr = np.maximum(z_threshold * noise, min_difference)
    deeper = sign * (pooled.level - background.level) > thr
    typical = float(np.median(background.level[floor])) if floor.any() else float(np.median(background.level))
    animal_like = sign * (typical - background.level) > thr
    cand = (deeper & animal_like & area).astype(np.uint8)
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n_lab, lab, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    keep = np.zeros(cand.shape, np.uint8)
    for k in range(1, n_lab):
        if stats[k, cv2.CC_STAT_AREA] >= MIN_PATCH_SHARE * expected_area:
            keep[lab == k] = 1
            record["patches"] += 1
    if not keep.any():
        return background, record
    if GROW_PX:
        keep = cv2.dilate(keep, np.ones((2 * GROW_PX + 1,) * 2, np.uint8)) & area.astype(np.uint8)
    fix = keep > 0
    level, noise_out = background.level.copy(), background.noise.copy()
    level[fix] = pooled.level[fix]
    noise_out[fix] = np.maximum(background.noise[fix], pooled.noise[fix])
    usual = background.usual_change
    record["repaired_px"] = int(fix.sum())
    return BackgroundModel(level=level, noise=noise_out, polarity=background.polarity,
                           n_samples=background.n_samples, usual_change=usual), record
