"""A deliberately naive tracker: the number to beat.

Median background, fixed threshold on the difference, centre of the largest blob. No arena
mask, no size check, no heading, no confidence. It exists so the harness has something to run
before the real tracker does, and so every later result can be read against "what the simplest
possible approach gets".
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from vole.tracks import BODY_CENTRE, FrameState, Tracks
from vole.video import VideoReader

THRESHOLD = 25  # grey levels
N_BACKGROUND_FRAMES = 60


def naive_tracker(video_path: Path, context) -> Tracks:
    with VideoReader(video_path) as reader:
        index = reader.index
        picks = np.unique(np.linspace(0, index.n_frames - 1, N_BACKGROUND_FRAMES).astype(int))
        background = np.median(np.stack([reader.read(int(i)) for i in picks]), axis=0).astype(np.int16)
        tracks = Tracks.empty(index.time_s, keypoints=[BODY_CENTRE])
        tracks.state[:] = FrameState.NOT_FOUND
        sign = 1 if context.polarity == "dark" else -1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        for i, frame in reader.frames():
            diff = sign * (background - frame.astype(np.int16))
            mask = cv2.morphologyEx((diff > THRESHOLD).astype(np.uint8), cv2.MORPH_OPEN, kernel)
            n, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
            if n > 1:
                j = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
                tracks.position[i, 0, 0] = centroids[j]
                tracks.confidence[i, 0, 0] = 1.0
                tracks.area[i, 0] = stats[j, cv2.CC_STAT_AREA]
                tracks.state[i, 0] = FrameState.GOOD
    tracks.attrs["tracker"] = "naive baseline"
    return tracks
