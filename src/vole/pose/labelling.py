"""Which frames to label (NumPy and OpenCV; no PyTorch).

* :func:`varied_frames` — before any model exists: frames that look different from each other, chosen
  by k-means on small pictures of the animal (DeepLabCut's k-means extraction does the same on whole
  frames; here the picture is cut around the fast tracker's body centre when there is one, so the choice
  is about the animal's posture, not the background).
* :func:`least_sure_frames` — once a model exists: the frames where the model's least sure point is least
  sure, with its guesses, for the user to correct.

Frames are ``(video, frame number)`` in presentation order (Vole's exact reader).
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import cv2
import numpy as np

from vole.pose import crops as C
from vole.tracks.model import BODY_CENTRE, Tracks

THUMB = 24


@dataclass
class Proposal:
    video: str
    frame: int
    guess: np.ndarray | None = None  # (points, 2) the model's guess in image pixels, NaN where unsure
    score: float | None = None  # the model's least sure point's score (lower: less sure)


def _candidates(n_frames: int, tracks: Tracks | None, want: int) -> np.ndarray:
    if tracks is not None:
        ok = np.flatnonzero(tracks.found(0) & np.isfinite(tracks.point(BODY_CENTRE)[:, 0]))
        frames = tracks.frame[ok]
    else:
        frames = np.arange(n_frames)
    if len(frames) > want:
        frames = frames[np.linspace(0, len(frames) - 1, want).round().astype(int)]
    return np.unique(frames)


def _thumbs(video: str, frames: np.ndarray, tracks: Tracks | None, length_px: float | None) -> np.ndarray:
    from vole.video.reader import VideoReader

    pos = {}
    if tracks is not None:
        c = tracks.point(BODY_CENTRE)
        pos = {int(f): c[t] for t, f in enumerate(tracks.frame)}
    out = []
    want = set(int(f) for f in frames)
    with VideoReader(video) as r:
        for f, img in r.frames(int(frames.min()), int(frames.max()) + 1):
            if f not in want:
                continue
            if f in pos and length_px:
                img = C.cut(img, C.crop_matrix(pos[f], length_px))
            t = cv2.resize(img, (THUMB, THUMB), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
            out.append((f, (t - t.mean()) / (t.std() + 1e-6)))
    out.sort()
    return np.array([f for f, _ in out]), np.stack([t for _, t in out]) if out else np.zeros((0, THUMB * THUMB))


def varied_frames(videos: list[tuple[str, Tracks | None]], n: int, seed: int = 0,
                  per_video: int = 300, exclude: set[tuple[str, int]] | None = None) -> list[Proposal]:
    """``n`` frames, spread over the videos, that look different from each other."""
    from vole.pose.run import animal_length_from_tracks
    from vole.video.index import load_or_build_index

    exclude = exclude or set()
    keys, feats = [], []
    for video, tracks in videos:
        idx = load_or_build_index(video)
        frames = _candidates(idx.n_frames, tracks, per_video)
        frames = np.array([f for f in frames if (str(video), int(f)) not in exclude])
        if not len(frames):
            continue
        length = None
        if tracks is not None:
            try:
                length = animal_length_from_tracks(tracks)
            except ValueError:
                length = None
        got, th = _thumbs(str(video), frames, tracks, length)
        keys += [(str(video), int(f)) for f in got]
        feats.append(th)
    if not keys:
        return []
    x = np.concatenate(feats).astype(np.float32)
    k = min(n, len(keys))
    cv2.setRNGSeed(seed)
    _, labels, centres = cv2.kmeans(x, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.1),
                                    3, cv2.KMEANS_PP_CENTERS)
    labels = labels.ravel()
    picks = []
    for c in range(k):
        members = np.flatnonzero(labels == c)
        if not len(members):
            continue
        d = np.linalg.norm(x[members] - centres[c], axis=1)
        picks.append(int(members[np.argmin(d)]))
    picks = sorted(set(picks), key=lambda i: keys[i])
    return [Proposal(*keys[i]) for i in picks]


def least_sure_frames(model, videos: list[tuple[str, Tracks]], n: int, per_video: int = 300,  # noqa: ANN001
                      exclude: set[tuple[str, int]] | None = None) -> list[Proposal]:
    """The ``n`` frames where ``model`` (a ``vole.pose.run.PoseModel``) is least sure, with its guesses."""
    from vole.pose.run import animal_length_from_tracks
    from vole.video.reader import VideoReader

    exclude = exclude or set()
    found: list[Proposal] = []
    for video, tracks in videos:
        frames = _candidates(len(tracks.frame), tracks, per_video)
        frames = [int(f) for f in frames if (str(video), int(f)) not in exclude]
        if not frames:
            continue
        length = animal_length_from_tracks(tracks)
        centre = {int(f): tracks.point(BODY_CENTRE)[t] for t, f in enumerate(tracks.frame)}
        want = set(frames)
        with VideoReader(video) as r:
            for f, img in r.frames(min(frames), max(frames) + 1):
                if f not in want:
                    continue
                pts, sc = model.predict_image(img, centre[f], length)
                found.append(Proposal(str(video), f, pts.astype(np.float32), float(np.min(sc))))
    found.sort(key=lambda p: p.score)
    return found[:n]


def frame_key(video: str | os.PathLike, frame: int) -> tuple[str, int]:
    return (str(video), int(frame))
