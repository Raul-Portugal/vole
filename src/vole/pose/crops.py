"""Crops around the animal and heatmap decoding (NumPy and OpenCV only; shared by training and
running a model).

The network sees a square grey crop (``CROP`` = 256 pixels unless a model's card says otherwise) whose side is
``BODY_LENGTHS`` times the animal's length (likewise), so the animal is about 128 crop pixels long whatever the
camera. Heatmap cell ``i`` is crop coordinate ``4 i + 2``.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

CROP = 256
STRIDE = 4
HM = CROP // STRIDE
BODY_LENGTHS = 2.0  # crop side in animal lengths
CENTRE_JITTER = 0.2  # training moves the crop centre by up to this many animal lengths


def crop_matrix(centre: np.ndarray, animal_length_px: float, angle_deg: float = 0.0,
                zoom: float = 1.0, flip: bool = False, body_lengths: float = BODY_LENGTHS,
                size: int = CROP) -> np.ndarray:
    """2 x 3 matrix from image pixels to crop pixels (crop side ``body_lengths`` animal lengths; a model's card
    says which it was trained with)."""
    s = size / (body_lengths * float(animal_length_px)) * zoom
    a = math.radians(angle_deg)
    r = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]) * s
    if flip:
        r = r @ np.array([[-1.0, 0.0], [0.0, 1.0]])
    t = np.array([size / 2, size / 2]) - r @ np.asarray(centre, np.float64)
    return np.hstack([r, t[:, None]]).astype(np.float32)


def apply(m: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return pts @ m[:, :2].T + m[:, 2]


def invert(m: np.ndarray) -> np.ndarray:
    return cv2.invertAffineTransform(m)


def cut(img: np.ndarray, m: np.ndarray, size: int = CROP) -> np.ndarray:
    interp = cv2.INTER_AREA if abs(np.linalg.det(m[:, :2])) < 1 else cv2.INTER_LINEAR
    return cv2.warpAffine(img, m, (size, size), flags=interp, borderMode=cv2.BORDER_CONSTANT,
                          borderValue=0)


def gaussian_targets(kp: np.ndarray, sigma: float = 2.0, cells: int = HM) -> tuple[np.ndarray, np.ndarray]:
    """Heatmap targets ``(K, cells, cells)`` and weights ``(K,)`` (0 for unlabelled points)."""
    ys, xs = np.mgrid[0:cells, 0:cells].astype(np.float32)
    hm = np.zeros((kp.shape[0], cells, cells), np.float32)
    w = np.zeros((kp.shape[0],), np.float32)
    for k in range(kp.shape[0]):
        x, y = kp[k, 0] / STRIDE - 0.5, kp[k, 1] / STRIDE - 0.5
        if not np.isfinite(x) or x < -2 or y < -2 or x > cells + 1 or y > cells + 1:
            continue
        hm[k] = np.exp(-((xs - x) ** 2 + (ys - y) ** 2) / (2 * sigma**2))
        w[k] = 1.0
    return hm, w


def decode(hm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Heatmaps ``(N, K, H, W)`` to crop coordinates ``(N, K, 2)`` and peak height ``(N, K)``.

    Peak, then a second-order Taylor step on the log-heatmap per axis (the DARK idea, Zhang et al.
    CVPR 2020), clamped to one cell. Vectorised.
    """
    n, k, h, w = hm.shape
    flat = hm.reshape(n, k, -1)
    idx = flat.argmax(-1)
    score = np.take_along_axis(flat, idx[..., None], -1)[..., 0]
    py, px = idx // w, idx % w
    lg = np.log(np.clip(hm, 1e-8, None))
    ni, ki = np.meshgrid(np.arange(n), np.arange(k), indexing="ij")

    def at(dy: np.ndarray, dx: np.ndarray) -> np.ndarray:
        return lg[ni, ki, np.clip(py + dy, 0, h - 1), np.clip(px + dx, 0, w - 1)]

    c = at(0, 0)
    fx = px.astype(np.float32)
    fy = py.astype(np.float32)
    for axis, f, pos, size in ((1, fx, px, w), (0, fy, py, h)):
        plus = at(0, 1) if axis else at(1, 0)
        minus = at(0, -1) if axis else at(-1, 0)
        d, dd = 0.5 * (plus - minus), plus - 2 * c + minus
        ok = (pos > 0) & (pos < size - 1) & (dd < 0)
        step = np.where(ok, np.clip(-d / np.where(ok, dd, -1), -1, 1), 0)
        f += step.astype(np.float32)
    return np.stack([(fx + 0.5) * STRIDE, (fy + 0.5) * STRIDE], -1), score


def animal_length(xy: np.ndarray, length_idx: tuple[int, int] | None) -> float:
    """Length of one labelled animal: the length points' distance, else the labelled extent."""
    if length_idx is not None:
        d = float(np.linalg.norm(xy[length_idx[0]] - xy[length_idx[1]]))
        if np.isfinite(d) and d > 0:
            return d
    ok = np.isfinite(xy).all(1)
    if ok.sum() < 2:
        return math.nan
    p = xy[ok]
    return float(np.max(np.linalg.norm(p[:, None] - p[None], axis=-1)))
