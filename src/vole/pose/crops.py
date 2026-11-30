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


# --- conditioning: where this animal and the others are (docs/PARITY.md section 12, P5) -----------------------
# A conditioned model receives two more channels beside the picture: this animal's body as a filled ellipse and
# the other animals' bodies likewise (BUCTD's idea of conditioning a top-down network, Zhou et al. 2023, from the
# paper). In the application the ellipses come from the fast tracker (body centre, heading, length, width); in
# training from the labels with noise of the tracker's size. Measured on a real video (BehaviorDEPOT demo 6,
# 2026-11-30): the tracker's length is 0.97 (0.92-1.05) of the nose-to-tail-base distance, its width 0.49
# (0.40-0.70) of it, its body centre 0.06 (90%: 0.14) of the length from the midpoint of nose and tail base.
CONDITION_CHANNELS = ("this animal", "other animals")


def ellipse_from_track(centre: np.ndarray, heading: float, length: float, width: float) -> np.ndarray:
    """``(cx, cy, semi-major, semi-minor, angle)`` in image pixels from a tracker's body measures."""
    return np.array([centre[0], centre[1], 0.5 * length, 0.5 * width, heading], np.float64)


def ellipse_from_points(xy: np.ndarray, length_idx: tuple[int, int] | None, length: float,
                        rng: np.random.Generator | None = None) -> np.ndarray | None:
    """An ellipse like the tracker's from an animal's labelled points; with ``rng``, moved and resized by the
    tracker's typical error. None when fewer than two points are labelled."""
    ok = np.isfinite(xy).all(1)
    if ok.sum() < 2:
        return None
    if length_idx is not None and ok[length_idx[0]] and ok[length_idx[1]]:
        a, b = xy[length_idx[0]], xy[length_idx[1]]
        c, d = (a + b) / 2, a - b
        span = float(np.linalg.norm(d))
        heading = math.atan2(d[1], d[0]) if span > 0 else 0.0
        span = span if span > 0.3 * length else length
    else:
        p = xy[ok]
        c = p.mean(0)
        u, s, vt = np.linalg.svd(p - c, full_matrices=False)
        heading = math.atan2(vt[0, 1], vt[0, 0])
        span = length
    if rng is None:
        return np.array([c[0], c[1], 0.5 * 0.97 * span, 0.5 * 0.49 * span, heading], np.float64)
    big = rng.random() < 0.15  # now and then a tracker's split of touching animals is worse
    jitter = (0.16 if big else 0.07) * span
    c = c + np.clip(rng.normal(0, jitter, 2), -2.5 * jitter, 2.5 * jitter)
    heading += math.radians(rng.normal(0, 25 if big else 10))
    return np.array([c[0], c[1], 0.5 * span * rng.uniform(0.85, 1.12), 0.5 * span * rng.uniform(0.36, 0.68),
                     heading], np.float64)


def draw_ellipse(m: np.ndarray, ell: np.ndarray | None, size: int = CROP, into: np.ndarray | None = None
                 ) -> np.ndarray:
    """Fill ``ell`` (image pixels) into a ``size`` x ``size`` uint8 channel through the image-to-crop matrix ``m``."""
    out = np.zeros((size, size), np.uint8) if into is None else into
    if ell is None or not np.isfinite(ell).all():
        return out
    cx, cy, a, b, th = (float(v) for v in ell)
    u = np.array([math.cos(th), math.sin(th)])
    v = np.array([-u[1], u[0]])
    c = np.array([cx, cy])
    pc = apply(m, c[None])[0]
    pa = apply(m, (c + a * u)[None])[0] - pc
    pb = apply(m, (c + b * v)[None])[0] - pc
    big_a, big_b = float(np.linalg.norm(pa)), float(np.linalg.norm(pb))
    if not (big_a > 0.5 and big_b > 0.5) or abs(pc[0]) > 4 * size or abs(pc[1]) > 4 * size:
        return out
    ang = math.degrees(math.atan2(pa[1], pa[0]))
    cv2.ellipse(out, ((float(pc[0]), float(pc[1])), (2 * big_a, 2 * big_b), ang), 255, -1, cv2.LINE_AA)
    return out


def condition_channels(m: np.ndarray, own: np.ndarray | None, others: list[np.ndarray], size: int = CROP
                       ) -> np.ndarray:
    """``(2, size, size)`` uint8: this animal's ellipse, then the others' (image pixels through ``m``)."""
    ch = np.zeros((2, size, size), np.uint8)
    draw_ellipse(m, own, size, ch[0])
    for e in others:
        draw_ellipse(m, e, size, ch[1])
    return ch
