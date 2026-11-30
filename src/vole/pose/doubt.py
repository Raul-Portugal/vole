"""Moments of a pose run worth a look: where the model was least sure of the points the measures use.

Two signals, both free once the pose model has run (docs/PARITY.md section 11, P-bar 5):

* the heatmap peak of the nose and the tail base (``Tracks.confidence``): on pictures from a lab the model never
  saw, a peak below 0.5 on any head or tail point marked 8% of mice, 61% of them with a large error
  (``eval/tools/parity/doubt.py``); a point left out because its peak was too low counts as fully unsure;
* the nose and the tail base drawn on top of each other (closer than 0.4 of the animal's usual length): the model
  could not tell head from tail.

The ears are left out: on the owner's plus-maze video their peak is below 0.5 on a third of the frames, so a list
driven by them would hold everything. Only a sample is listed (the worst ``n`` moments): the peaks are not
comparable between videos, so no threshold says how many are wrong, only which are the likeliest.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vole.tracks import Tracks

KEY_POINTS = ("nose", "tail_base")
SURE_PEAK = 0.5  # a peak below this is unsure
SHORT_BODY = 0.4  # nose to tail base under this share of the usual length: the two points ran together
JOIN_S = 0.5  # unsure frames this close belong to one moment

UNSURE, MISSING, TOGETHER = "unsure", "missing", "together"
REASON_WORDS = {UNSURE: "the model was unsure of the nose or the tail base",
                MISSING: "the nose or the tail base was left out (too unsure to draw)",
                TOGETHER: "the nose and the tail base are on top of each other"}


@dataclass(frozen=True)
class DoubtfulMoment:
    start_frame: int  # video frame numbers
    stop_frame: int
    start_s: float
    stop_s: float
    individual: int
    worst_frame: int  # the video frame of the moment the model was least sure of (where to look)
    worst_s: float
    doubt: float  # 0 (sure) to 1 (no idea): the moment's worst frame
    reason: str  # UNSURE, MISSING or TOGETHER (of the worst frame)

    @property
    def words(self) -> str:
        return REASON_WORDS[self.reason]


def has_pose_doubt(tracks: Tracks) -> bool:
    """Whether the tracks carry pose points with scores (a pose model's run or imported points; the fast
    tracker's own nose and tail base, from the outline, are not what this is about)."""
    pose = "pose_model" in tracks.attrs or str(tracks.attrs.get("tracker", "")).startswith("import:")
    return pose and all(tracks.has_keypoint(k) for k in KEY_POINTS)


def frame_doubt(tracks: Tracks, individual: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Per frame: doubt from 0 to 1 (NaN where the animal was not found) and the reason of each frame."""
    n = tracks.n_frames
    doubt = np.full(n, np.nan)
    reason = np.full(n, UNSURE, dtype=object)
    if not has_pose_doubt(tracks):
        return doubt, reason
    found = tracks.found(individual)
    ki = [tracks.keypoint_index(k) for k in KEY_POINTS]
    xy = tracks.position[:, individual, ki, :].astype(np.float64)  # (T, 2, 2)
    peak = tracks.confidence[:, individual, ki].astype(np.float64)  # (T, 2)
    have = np.isfinite(xy).all(axis=2)  # (T, 2)
    peak = np.where(have, np.nan_to_num(peak, nan=1.0), 0.0)  # drawn without a score: as sure as can be told
    doubt[found] = 1.0 - np.clip(peak[found].min(axis=1), 0.0, 1.0)
    missing = found & ~have.all(axis=1)
    reason[missing] = MISSING
    both = found & have.all(axis=1)
    length = np.linalg.norm(xy[:, 0] - xy[:, 1], axis=1)
    if both.sum() >= 10:
        usual = float(np.median(length[both]))
        together = both & (length < SHORT_BODY * usual)
        doubt[together] = 1.0
        reason[together] = TOGETHER
    return doubt, reason


def doubtful_moments(tracks: Tracks, n: int = 20, window_s: tuple[float, float] | None = None,
                     join_s: float = JOIN_S) -> tuple[list[DoubtfulMoment], int]:
    """The ``n`` moments the model was least sure of, worst first, and how many unsure moments there are in all.

    A moment is a run of unsure frames (doubt above ``1 - SURE_PEAK``, a key point left out, or the two drawn
    together), runs closer than ``join_s`` joined; ranked by the worst frame's doubt, then by length (a long moment
    of a resting animal may be mostly right: its ``worst_frame`` is the one to look at). Every animal
    of the tracks is looked at; only frames inside ``window_s`` (the analysis window) count.
    """
    if not has_pose_doubt(tracks):
        return [], 0
    t = tracks.time_s
    inside = np.ones(len(t), bool) if window_s is None else (t >= window_s[0]) & (t <= window_s[1])
    moments: list[DoubtfulMoment] = []
    for i in range(len(tracks.individuals)):
        doubt, reason = frame_doubt(tracks, i)
        bad = np.nan_to_num(doubt, nan=0.0) > 1.0 - SURE_PEAK
        bad &= inside
        rows = np.flatnonzero(bad)
        if len(rows) == 0:
            continue
        cuts = np.flatnonzero(np.diff(t[rows]) > join_s) + 1
        for run in np.split(rows, cuts):
            worst = run[np.argmax(doubt[run])]
            moments.append(DoubtfulMoment(int(tracks.frame[run[0]]), int(tracks.frame[run[-1]]), float(t[run[0]]),
                                          float(t[run[-1]]), i, int(tracks.frame[worst]), float(t[worst]),
                                          float(doubt[worst]), str(reason[worst])))
    moments.sort(key=lambda m: (-m.doubt, -(m.stop_s - m.start_s), m.start_s))
    return moments[:n], len(moments)
