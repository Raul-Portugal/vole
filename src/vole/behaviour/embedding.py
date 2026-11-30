"""A movement representation learned once from many recordings without labels (docs/PARITY.md section 12, D3).

Classifiers trained on one apparatus transfer badly to another (rearing kappa about 0 from the open field to the
plus maze, ``docs/notes/behaviour-classifiers-need-the-users-own-videos.md``): hand-made features mix how the
animal moves with where it is. The 2025 MABe challenge's winning recipe, and BehaveMAE's (Stoffl et al. 2024, from
the paper), is to learn a description of movement first, from a large body of unlabelled pose recordings, by hiding
parts of it and asking a network to fill them in; a classifier then works on that description.

Here: the 11 body points (nose, head centre, neck, ears, body centre, mid-sides, hips, tail base) are put in the
animal's own frame (centred on the body centre, the tail-base-to-neck axis along +x, in body lengths), with the
body centre's forward and sideways speed and the turning rate, on a 25-per-second grid; a small transformer over
2.56-s windows (64 moments) learns to restore hidden moments and hidden points. Its per-moment output (``DIM``
numbers) is the ``learned`` tier of behaviour features. It runs with ONNX Runtime (no PyTorch needed), in
overlapping windows whose middle halves are kept.

Training is in ``eval/tools/parity/motion_pretrain.py`` (PyTorch, graphics card); the shipped model is a file with
its card, like the pose model.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

POINTS = ("nose", "head_midpoint", "neck", "left_ear", "right_ear", "mouse_center", "left_midside", "right_midside",
          "left_hip", "right_hip", "tail_base")
RATE_HZ = 25.0
WINDOW = 64
N_IN = 2 * len(POINTS) + 3  # aligned x, y per point; forward speed, sideways speed, turning
MIN_CONF = 0.5


def egocentric(points: np.ndarray, conf: np.ndarray, time_s: np.ndarray, rate_hz: float = RATE_HZ
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``points`` (frames, 11, 2) in pixels in ``POINTS`` order, ``conf`` (frames, 11), ``time_s`` (frames,) ->
    the grid moments ``(G,)``, the inputs ``(G, N_IN)`` and which are known ``(G, N_IN)`` (False where a point was
    unsure or missing, or the body could not be placed)."""
    grid = np.arange(time_s[0], time_s[-1] + 1e-9, 1.0 / rate_hz) if len(time_s) else np.zeros(0)
    j = np.clip(np.searchsorted(time_s, grid), 0, max(len(time_s) - 1, 0))
    jm = np.clip(j - 1, 0, None)
    near = np.where(np.abs(time_s[jm] - grid) < np.abs(time_s[j] - grid), jm, j)
    step = float(np.median(np.diff(time_s))) if len(time_s) > 1 else 1.0 / rate_hz
    gap = np.abs(time_s[near] - grid) > 0.75 * max(step, 1.0 / rate_hz)
    p = points[near].astype(np.float64)
    c = conf[near].astype(np.float64)
    p[(c < MIN_CONF) | gap[:, None]] = np.nan
    k = {n: i for i, n in enumerate(POINTS)}
    centre = p[:, k["mouse_center"]]
    axis = p[:, k["neck"]] - p[:, k["tail_base"]]
    length = np.nanmedian(np.linalg.norm(p[:, k["nose"]] - p[:, k["tail_base"]], axis=1))
    if not np.isfinite(length) or length <= 0:
        length = np.nan
    ang = np.arctan2(axis[:, 1], axis[:, 0])
    cos, sin = np.cos(ang), np.sin(ang)
    rel = (p - centre[:, None]) / length
    x = rel[..., 0] * cos[:, None] + rel[..., 1] * sin[:, None]
    y = -rel[..., 0] * sin[:, None] + rel[..., 1] * cos[:, None]
    v = np.gradient(centre, axis=0) * rate_hz / length
    fwd = v[:, 0] * cos + v[:, 1] * sin
    side = -v[:, 0] * sin + v[:, 1] * cos
    unwrapped = ang.copy()
    ok = np.isfinite(ang)
    if ok.any():
        unwrapped[ok] = np.unwrap(ang[ok])
    turn = np.gradient(unwrapped) * rate_hz
    feats = np.concatenate([np.stack([x, y], -1).reshape(len(grid), -1), np.stack([fwd, side, turn], 1)], 1)
    feats = np.clip(feats, -10, 10)
    known = np.isfinite(feats)
    known[:, -3:] &= np.isfinite(centre).all(1)[:, None] & np.isfinite(ang)[:, None]
    return grid, np.nan_to_num(feats).astype(np.float32), known


def points_from_tracks(tracks, i: int = 0) -> tuple[np.ndarray, np.ndarray] | None:  # noqa: ANN001
    """The 11 points of one animal from a pose run (``pose_`` names accepted); None if any is missing."""
    names = []
    for n in POINTS:
        if n in tracks.keypoints:
            names.append(n)
        elif f"pose_{n}" in tracks.keypoints:
            names.append(f"pose_{n}")
        else:
            return None
    idx = [tracks.keypoint_index(n) for n in names]
    p = tracks.position[:, i][:, idx]
    c = tracks.confidence[:, i][:, idx]
    return p, np.where(np.isfinite(c), c, 0.0)


@dataclass
class MotionModel:
    path: Path
    card: dict
    session: object  # onnxruntime.InferenceSession

    @classmethod
    def load(cls, path: str | os.PathLike, threads: int = 0) -> MotionModel:
        import onnxruntime as ort

        path = Path(path)
        card = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if card.get("format") != "vole-motion-model":
            raise ValueError(f"{path.name} is not a Vole movement model")
        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        return cls(path, card, ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"]))

    @property
    def dim(self) -> int:
        return int(self.card["dim"])

    def embed(self, feats: np.ndarray, known: np.ndarray) -> np.ndarray:
        """``(G, N_IN)`` inputs -> ``(G, dim)``; windows of ``WINDOW`` moments overlapping by half, the middle half
        of each kept (the ends of the recording from the first and last window)."""
        g = len(feats)
        out = np.full((g, self.dim), np.nan, np.float32)
        if g == 0:
            return out
        w, hop = WINDOW, WINDOW // 2
        starts = list(range(0, max(g - w, 0) + 1, hop))
        if starts[-1] + w < g:
            starts.append(g - w)
        x = np.zeros((len(starts), w, 2 * N_IN), np.float32)
        for b, s0 in enumerate(starts):
            n = min(w, g - s0)
            x[b, :n, :N_IN] = feats[s0:s0 + n]
            x[b, :n, N_IN:] = known[s0:s0 + n]
        emb = np.concatenate([self.session.run(None, {"x": x[a:a + 64]})[0] for a in range(0, len(x), 64)])
        for b, s0 in enumerate(starts):
            lo = 0 if b == 0 else w // 4
            hi = w if b == len(starts) - 1 else 3 * w // 4
            n = min(w, g - s0)
            hi = min(hi, n)
            out[s0 + lo:s0 + hi] = emb[b, lo:hi]
        body = known[:, :2 * len(POINTS)].mean(1) >= 0.5  # most points known: the description means something
        out[~body] = np.nan
        return out


def learned_features(model: MotionModel, tracks, i: int, grid_s: np.ndarray) -> np.ndarray | None:  # noqa: ANN001
    """The learned description of one animal on the behaviour features' grid ``grid_s`` (G', dim), or None when the
    track lacks the 11 points."""
    got = points_from_tracks(tracks, i)
    if got is None:
        return None
    t, feats, known = egocentric(*got, tracks.time_s)
    emb = model.embed(feats, known)
    j = np.clip(np.searchsorted(t, grid_s), 0, len(t) - 1)
    jm = np.clip(j - 1, 0, None)
    near = np.where(np.abs(t[jm] - grid_s) < np.abs(t[j] - grid_s), jm, j)
    out = emb[near]
    out[np.abs(t[near] - grid_s) > 1.0 / RATE_HZ] = np.nan
    return out
