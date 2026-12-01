"""Splitting a shape that holds several touching animals with a small learned model (no PyTorch needed to run).

The fast tracker finds one shape where animals touch and knows how many animals it holds. Classically each pixel
goes to the nearest expected position (``classical.multi._split``), which cuts across bodies lying side by side.
This module asks a small network instead (trained by ``vole.tracking.split_train`` on other labs' pictures of mice
outlined one by one, DAMM, CC BY 4.0) and runs it through ONNX Runtime:

* the picture around the shape is cut out at a size set by the animal's length (``SplitCrop``), so a mouse is
  always about the same number of pixels long;
* the network sees the picture and the tracker's shape, and gives for each pixel how likely it is to be an
  animal, a map of animal body centres, and for each pixel the step to its own animal's body centre (the
  centre-and-offset grouping of Panoptic-DeepLab, Cheng et al. 2020, written from the paper);
* ``group_pixels`` takes the ``k`` strongest centres the shape needs and gives each pixel of the shape to the
  centre its step points at. If the network finds fewer than ``k`` clear centres the classical split is used.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

CROP = 128  # pixels on a side of the picture the network sees
SIDE_LENGTHS = 2.4  # the picture spans this many animal lengths (or the shape and a margin, if larger)
OUT_STRIDE = 2  # the network's maps are at half the picture's size
CENTRE_SIGMA = 3.0  # crop pixels: spread of a centre on the centre map (training target)
PEAK_MIN = 0.2  # a centre this strong on the map counts
PEAK_APART_LENGTHS = 0.25  # two centres closer than this many animal lengths are one


@dataclass(frozen=True)
class SplitCrop:
    """A square cut-out: crop pixel (u, v) is frame pixel (x0 + u * scale, y0 + v * scale)."""

    x0: float
    y0: float
    scale: float  # frame pixels per crop pixel

    @classmethod
    def around(cls, x0: int, y0: int, w: int, h: int, length_px: float) -> SplitCrop:
        side = max(SIDE_LENGTHS * length_px, 1.25 * max(w, h))
        cx, cy = x0 + w / 2.0, y0 + h / 2.0
        return cls(cx - side / 2.0, cy - side / 2.0, side / CROP)

    def matrix(self) -> np.ndarray:
        """Affine map from frame to crop pixels (for cv2.warpAffine)."""
        s = 1.0 / self.scale
        return np.array([[s, 0.0, -self.x0 * s], [0.0, s, -self.y0 * s]], np.float32)

    def cut(self, image: np.ndarray, interpolation: int = cv2.INTER_LINEAR) -> np.ndarray:
        return cv2.warpAffine(image, self.matrix(), (CROP, CROP), flags=interpolation,
                              borderMode=cv2.BORDER_REPLICATE if image.dtype != bool else cv2.BORDER_CONSTANT)

    def to_frame(self, uv: np.ndarray) -> np.ndarray:
        uv = np.asarray(uv, np.float64)
        return np.c_[self.x0 + uv[:, 0] * self.scale, self.y0 + uv[:, 1] * self.scale]

    def to_crop(self, xy: np.ndarray) -> np.ndarray:
        xy = np.asarray(xy, np.float64)
        return np.c_[(xy[:, 0] - self.x0) / self.scale, (xy[:, 1] - self.y0) / self.scale]


def network_input(gray: np.ndarray, shape_mask: np.ndarray, crop: SplitCrop) -> np.ndarray:
    """The two channels the network sees, (2, CROP, CROP) float32: the picture (each cut-out scaled to its own
    median and spread, so lighting and coat do not matter) and the tracker's shape (1 inside)."""
    pic = crop.cut(gray.astype(np.float32))
    med = float(np.median(pic))
    spread = float(np.percentile(np.abs(pic - med), 90)) + 1.0
    pic = (pic - med) / spread
    m = crop.cut(shape_mask.astype(np.uint8), cv2.INTER_NEAREST).astype(np.float32)
    return np.stack([pic, m]).astype(np.float32)


def find_centres(centre_map: np.ndarray, k: int, length_crop_px: float) -> np.ndarray:
    """Up to ``k`` local maxima of the centre map (output pixels), strongest first, at least PEAK_APART_LENGTHS
    animal lengths apart and at least PEAK_MIN high. Returns (m, 2) as (u, v) in crop pixels."""
    apart = max(2, int(round(PEAK_APART_LENGTHS * length_crop_px / OUT_STRIDE)))
    dil = cv2.dilate(centre_map.astype(np.float32), np.ones((2 * apart + 1, 2 * apart + 1), np.uint8))
    vs, us = np.nonzero((centre_map >= dil - 1e-7) & (centre_map >= PEAK_MIN))
    order = np.argsort(-centre_map[vs, us])
    picked: list[tuple[float, float]] = []
    for j in order:
        p = (float(us[j]), float(vs[j]))
        if all(np.hypot(p[0] - q[0], p[1] - q[1]) > apart for q in picked):
            picked.append(p)
        if len(picked) == k:
            break
    return (np.array(picked, np.float64).reshape(-1, 2) + 0.5) * OUT_STRIDE - 0.5


def group_pixels(pix_uv: np.ndarray, offsets: np.ndarray, centres_uv: np.ndarray, length_crop_px: float
                 ) -> np.ndarray:
    """Which centre each pixel belongs to: the centre nearest where its predicted step lands.

    ``pix_uv``: (N, 2) crop pixels; ``offsets``: (2, H, W) the step to the own centre, in animal lengths, at the
    output stride; ``centres_uv``: (k, 2) crop pixels. Returns (N,) indices into the centres."""
    if len(centres_uv) == 0:
        return np.zeros(len(pix_uv), int)
    h, w = offsets.shape[1:]
    ou = np.clip(((pix_uv[:, 0] + 0.5) / OUT_STRIDE - 0.5).round().astype(int), 0, w - 1)
    ov = np.clip(((pix_uv[:, 1] + 0.5) / OUT_STRIDE - 0.5).round().astype(int), 0, h - 1)
    land = pix_uv + np.c_[offsets[0, ov, ou], offsets[1, ov, ou]] * length_crop_px
    d = ((land[:, None, :] - centres_uv[None]) ** 2).sum(-1)
    return d.argmin(1)


class LearnedSplitter:
    """The splitting network loaded with ONNX Runtime (one thread: the tracker runs several videos at once)."""

    def __init__(self, path: str | os.PathLike):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.path = Path(path)
        self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        card = self.path.with_suffix(".json")
        self.card = json.loads(card.read_text(encoding="utf-8")) if card.is_file() else {}

    def maps(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Animal probability (H, W), centre map (H, W) and offsets (2, H, W) for one input (2, CROP, CROP)."""
        (out,) = self.session.run(None, {"input": x[None]})
        out = out[0]
        fg = 1.0 / (1.0 + np.exp(-out[0]))
        centre = 1.0 / (1.0 + np.exp(-out[1]))
        return fg, centre, out[2:4]

    def split(self, gray: np.ndarray, shape_mask: np.ndarray, box: tuple[int, int, int, int], k: int,
              length_px: float, seeds: np.ndarray | None = None) -> np.ndarray | None:
        """Labels 0..k-1 for the shape's pixels (``shape_mask``'s True pixels, in ``np.nonzero`` order), or None
        when the network does not see ``k`` animals there. ``box``: (x0, y0, w, h) of the shape in ``gray``'s
        pixels. With ``seeds`` ((k, 2) expected positions, same pixels) the labels are in the seeds' order
        (the nearest centre to each seed, best overall match); otherwise strongest centre first."""
        crop = SplitCrop.around(*box, length_px)
        x = network_input(gray, shape_mask, crop)
        _fg, centre, off = self.maps(x)
        lc = length_px / crop.scale
        cuv = find_centres(centre, k, lc)
        if len(cuv) < k:
            return None
        ys, xs = np.nonzero(shape_mask)
        lab = group_pixels(crop.to_crop(np.c_[xs, ys]), off, cuv, lc)
        if any(np.sum(lab == j) == 0 for j in range(k)):
            return None
        if seeds is not None and len(seeds) == k:
            from scipy.optimize import linear_sum_assignment

            cxy = crop.to_frame(cuv)
            d = np.hypot(*(cxy[:, None, :] - np.asarray(seeds, np.float64)[None]).transpose(2, 0, 1))
            rows, cols = linear_sum_assignment(d)
            to_seed = np.empty(k, int)
            to_seed[rows] = cols
            lab = to_seed[lab]
        return lab


def splitter_path() -> Path | None:
    """The shipped splitting network, if this copy of Vole has one."""
    from vole.pose.general import models_dir

    p = models_dir() / "mouse_splitter.onnx"
    return p if p.is_file() else None
