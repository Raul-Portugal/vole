"""Training the network that splits touching animals (needs PyTorch: the training add-on).

Training material is *patches*: a grey picture of animals at a fixed size (an animal ``PATCH_LENGTH`` pixels
long), with a label map (0 = floor, 1..m = each animal outlined on its own). Patches come from pictures where
people outlined every animal (``eval/tools/split_damm.py`` makes them from DAMM's sets). Each training example is
cut from a patch with a random turn, size, flip, light and blur, and half the time another animal is pasted onto
the patch so that it touches or lies over one already there (copy-paste: Ghiasi et al. 2021, CVPR), which makes
touching animals with exact outlines from pictures of animals apart. What the network sees is what
``vole.tracking.split.network_input`` gives the tracker: the picture and the shape the tracker would see (the
animals' union, grown or shrunk a little at random). Targets, at the network's output stride: animal or not, a
map of body centres (each animal's visible pixels' mean), and for each animal pixel the step to its centre in
animal lengths.
"""

# ruff: noqa: ANN001, ANN201, ANN204, N806

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from vole.tracking.split import CENTRE_SIGMA, CROP, OUT_STRIDE, SIDE_LENGTHS

PATCH = 256  # patch side, pixels
PATCH_LENGTH = 64.0  # an animal's length in patch pixels


# ------------------------------------------------------------------------------------------------ network
class _Block(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.SiLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.SiLU(inplace=True))

    def forward(self, x):
        return self.body(x)


class SplitNet(nn.Module):
    """A small U-Net: picture and shape in (2 x 128 x 128), four maps out at stride 2 (animal, centre, step x,
    step y). About 0.9 M weights."""

    def __init__(self, width: int = 24):
        super().__init__()
        w = width
        self.stem = _Block(2, w)  # 128
        self.d1 = _Block(w, 2 * w)  # 64
        self.d2 = _Block(2 * w, 4 * w)  # 32
        self.d3 = _Block(4 * w, 6 * w)  # 16
        self.d4 = _Block(6 * w, 8 * w)  # 8
        self.u3 = _Block(8 * w + 6 * w, 6 * w)
        self.u2 = _Block(6 * w + 4 * w, 4 * w)
        self.u1 = _Block(4 * w + 2 * w, 2 * w)
        self.head = nn.Conv2d(2 * w, 4, 1)

    def forward(self, x):
        s0 = self.stem(x)
        s1 = self.d1(F.max_pool2d(s0, 2))
        s2 = self.d2(F.max_pool2d(s1, 2))
        s3 = self.d3(F.max_pool2d(s2, 2))
        s4 = self.d4(F.max_pool2d(s3, 2))
        y = self.u3(torch.cat([F.interpolate(s4, scale_factor=2.0, mode="nearest"), s3], 1))
        y = self.u2(torch.cat([F.interpolate(y, scale_factor=2.0, mode="nearest"), s2], 1))
        y = self.u1(torch.cat([F.interpolate(y, scale_factor=2.0, mode="nearest"), s1], 1))
        return self.head(y)  # (B, 4, 64, 64)


# ------------------------------------------------------------------------------------------------ examples
@dataclass
class Patches:
    """``gray`` (N, PATCH, PATCH) uint8, ``labels`` (N, PATCH, PATCH) uint8, ``group`` (N,) the set each came
    from (for a fair split), ``focus`` (N,) the animal (label) the patch is centred on."""

    gray: np.ndarray
    labels: np.ndarray
    group: np.ndarray
    focus: np.ndarray

    def __len__(self) -> int:
        return len(self.gray)


def _instances(labels: np.ndarray) -> list[int]:
    return [int(v) for v in np.unique(labels) if v > 0]


def _paste(gray: np.ndarray, labels: np.ndarray, src_gray: np.ndarray, src_mask: np.ndarray, rng) -> tuple:
    """Paste the animal ``src_mask`` of ``src_gray`` (patch coordinates, centred) onto the patch, turned at
    random and moved so that it touches or lies over an animal already there. Returns new (gray, labels)."""
    ids = _instances(labels)
    if not ids:
        return gray, labels
    target = ids[rng.integers(len(ids))]
    ys, xs = np.nonzero(labels == target)
    tc = np.array([xs.mean(), ys.mean()])
    sy, sx = np.nonzero(src_mask)
    if len(sx) < 50:
        return gray, labels
    sc = np.array([sx.mean(), sy.mean()])
    ang = rng.uniform(0, 360)
    dist = rng.uniform(0.35, 0.95) * PATCH_LENGTH
    th = rng.uniform(0, 2 * np.pi)
    dest = tc + dist * np.array([np.cos(th), np.sin(th)])
    M = cv2.getRotationMatrix2D((float(sc[0]), float(sc[1])), ang, 1.0)
    M[:, 2] += dest - sc
    g2 = cv2.warpAffine(src_gray, M, (PATCH, PATCH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    m2 = cv2.warpAffine(src_mask.astype(np.uint8), M, (PATCH, PATCH), flags=cv2.INTER_NEAREST) > 0
    if m2.sum() < 50:
        return gray, labels
    # the pasted animal lies on top; an animal left with less than 35% of itself is dropped from the patch
    soft = cv2.GaussianBlur(m2.astype(np.float32), (0, 0), 0.8)
    out_g = (gray.astype(np.float32) * (1 - soft) + g2.astype(np.float32) * soft).astype(np.uint8)
    out_l = labels.copy()
    new = max(ids) + 1
    for i in ids:
        before = int((labels == i).sum())
        after = int(((labels == i) & ~m2).sum())
        if before and after < 0.35 * before:
            return gray, labels
    out_l[m2] = new
    return out_g, out_l


def example(p: Patches, i: int, rng, paste_from: Patches | None = None, paste_share: float = 0.5
            ) -> tuple[np.ndarray, np.ndarray] | None:
    """One training example: input (2, CROP, CROP) float32 and target (4, CROP/2, CROP/2) float32 (animal,
    centre map, step x, step y; steps NaN off the animals). None when the patch has no two animals close."""
    gray, labels = p.gray[i], p.labels[i]
    if paste_from is not None and (rng.random() < paste_share or len(_instances(labels)) < 2):
        j = int(rng.integers(len(paste_from)))
        src = paste_from.labels[j] == paste_from.focus[j]
        gray, labels = _paste(gray, labels, paste_from.gray[j], src, rng)
    ids = _instances(labels)
    if len(ids) < 2:
        return None
    # centre the crop on a touching pair (or the nearest two animals)
    cents = {k: np.array(np.nonzero(labels == k)[::-1]).mean(1) for k in ids}
    a = int(p.focus[i]) if int(p.focus[i]) in ids else ids[0]
    b = min((k for k in ids if k != a), key=lambda k: np.hypot(*(cents[k] - cents[a])))
    mid = (cents[a] + cents[b]) / 2
    length_crop = rng.uniform(0.85, 1.25) * CROP / SIDE_LENGTHS  # animal length in crop pixels
    scale = length_crop / PATCH_LENGTH  # crop pixels per patch pixel
    ang = rng.uniform(0, 360)
    M = cv2.getRotationMatrix2D((float(mid[0]), float(mid[1])), ang, scale)
    M[:, 2] += np.array([CROP / 2, CROP / 2]) - mid + rng.normal(0, 0.1 * CROP, 2)
    if rng.random() < 0.5:
        M = np.array([[-1, 0, CROP - 1], [0, 1, 0]], np.float64) @ np.vstack([M, [0, 0, 1]])
    g = cv2.warpAffine(gray, M, (CROP, CROP), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    lab = cv2.warpAffine(labels, M, (CROP, CROP), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
    g = g.astype(np.float32)
    # light, contrast, coat, blur, noise
    if rng.random() < 0.3:
        g = 255 - g
    g = (g - 128) * rng.uniform(0.6, 1.4) + 128 + rng.uniform(-30, 30)
    if rng.random() < 0.4:
        g = cv2.GaussianBlur(g, (0, 0), rng.uniform(0.5, 1.8))
    g = g + rng.normal(0, rng.uniform(0, 6), g.shape)
    union = (lab > 0).astype(np.uint8)
    if union.sum() < 30:
        return None
    # the tracker's shape: the union, grown or shrunk, with the odd hole
    k = int(rng.integers(-2, 4))
    shape = cv2.dilate(union, np.ones((3, 3), np.uint8), iterations=k) if k > 0 else (
        cv2.erode(union, np.ones((3, 3), np.uint8), iterations=-k) if k < 0 else union)
    if rng.random() < 0.3:
        hole = np.zeros_like(shape)
        cv2.circle(hole, (int(rng.integers(CROP)), int(rng.integers(CROP))), int(rng.integers(3, 9)), 1, -1)
        shape = shape & (1 - hole)
    med = float(np.median(g))
    spread = float(np.percentile(np.abs(g - med), 90)) + 1.0
    x = np.stack([(g - med) / spread, shape.astype(np.float32)]).astype(np.float32)
    # targets at the output stride
    H = CROP // OUT_STRIDE
    lab_s = cv2.resize(lab, (H, H), interpolation=cv2.INTER_NEAREST)
    fg = (lab_s > 0).astype(np.float32)
    centre = np.zeros((H, H), np.float32)
    dx = np.full((H, H), np.nan, np.float32)
    dy = np.full((H, H), np.nan, np.float32)
    vv, uu = np.mgrid[0:H, 0:H]
    pu, pv = (uu + 0.5) * OUT_STRIDE - 0.5, (vv + 0.5) * OUT_STRIDE - 0.5
    for kk in _instances(lab):
        ys, xs = np.nonzero(lab == kk)
        if len(xs) < 15:
            continue
        cu, cv = xs.mean(), ys.mean()
        sig = CENTRE_SIGMA
        centre = np.maximum(centre, np.exp(-((pu - cu) ** 2 + (pv - cv) ** 2) / (2 * sig ** 2)).astype(np.float32))
        sel = lab_s == kk
        dx[sel] = (cu - pu[sel]) / length_crop
        dy[sel] = (cv - pv[sel]) / length_crop
    return x, np.stack([fg, centre, dx, dy])


def batch(p: Patches, idx: np.ndarray, rng, paste_from: Patches | None, paste_share: float = 0.5):
    xs, ys = [], []
    for i in idx:
        for _ in range(4):
            e = example(p, int(i), rng, paste_from, paste_share)
            if e is not None:
                xs.append(e[0])
                ys.append(e[1])
                break
    return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys))


def loss_fn(out, target):
    fg_t, c_t, off_t = target[:, 0], target[:, 1], target[:, 2:4]
    l_fg = F.binary_cross_entropy_with_logits(out[:, 0], fg_t)
    # centres: per-pixel cross-entropy against the soft map, centres weighted up (they are few)
    w = 1.0 + 20.0 * c_t
    l_c = (F.binary_cross_entropy_with_logits(out[:, 1], c_t, reduction="none") * w).sum() / w.sum()
    known = torch.isfinite(off_t).all(1)
    if known.any():
        diff = (out[:, 2:4] - torch.nan_to_num(off_t)).abs().sum(1)
        l_off = diff[known].mean()
    else:
        l_off = out.sum() * 0.0
    return l_fg + 4.0 * l_c + l_off, {"fg": float(l_fg), "centre": float(l_c), "offset": float(l_off)}


# ------------------------------------------------------------------------------------------------ training
@dataclass
class SplitTrainSettings:
    steps: int = 30000
    batch: int = 64
    learning_rate: float = 2e-3
    width: int = 24
    paste_share: float = 0.5
    seed: int = 0
    device: str = "auto"
    max_seconds: float = 4 * 3600.0


def train_splitter(patches: Patches, paste_from: Patches, settings: SplitTrainSettings | None = None,
                   log=print) -> tuple[SplitNet, dict]:
    s = settings or SplitTrainSettings()
    torch.manual_seed(s.seed)
    rng = np.random.default_rng(s.seed)
    dev = torch.device("cuda" if (s.device == "auto" and torch.cuda.is_available()) else
                       ("cpu" if s.device == "auto" else s.device))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = SplitNet(s.width).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=s.learning_rate, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, s.learning_rate, total_steps=s.steps, pct_start=0.05)
    started = time.monotonic()
    hist = []
    model.train()
    for step in range(s.steps):
        idx = rng.integers(len(patches), size=s.batch)
        x, y = batch(patches, idx, rng, paste_from, s.paste_share)
        out = model(x.to(dev))
        loss, parts = loss_fn(out, y.to(dev))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 500 == 0 or step == s.steps - 1:
            hist.append({"step": step, "loss": float(loss), **parts, "seconds": round(time.monotonic() - started)})
            log(json.dumps(hist[-1]))
        if time.monotonic() - started > s.max_seconds:
            break
    model.eval()
    return model, {"settings": asdict(s), "history": hist, "device": str(dev),
                   "weights": int(sum(p.numel() for p in model.parameters()))}


def export_onnx(model: SplitNet, path: Path) -> None:
    model = model.to("cpu").eval()
    x = torch.zeros(1, 2, CROP, CROP)
    torch.onnx.export(model, x, str(path), input_names=["input"], output_names=["maps"], opset_version=17,
                      dynamic_axes={"input": {0: "batch"}, "maps": {0: "batch"}}, dynamo=False)
