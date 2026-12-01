"""Training the learned finder (needs PyTorch: the training add-on). See ``vole.tracking.finder``.

Training material is *pictures*: whole camera pictures, grey, shrunk so that a mouse is ``STORE_LENGTH`` pixels
long, each with a label map (0 = not a mouse, 1..m = each mouse outlined by a person, body without the tail), kept
as compressed bytes so thousands fit in memory. ``eval/tools/finder_damm.py`` makes them from DAMM's sets.

Each training example is a square tile cut from a picture with a random turn, size (a mouse 0.7 to 1.45 times
``finder.LENGTH``: the length a user types may be off), flip, light, contrast, blur, noise and compression; three
in four tiles are centred near a mouse, the rest anywhere. Half the time one or two mice cut from other pictures
(other labs, other floors) are pasted on, lying anywhere or touching a mouse already there (copy-paste, Ghiasi et
al. 2021), so the network meets coats on floors it has not seen them on. The target is every mouse's body at the
network's output stride.
"""

# ruff: noqa: ANN001, ANN201, ANN204, N806

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from vole.tracking.finder import LENGTH, OUT_STRIDE

STORE_LENGTH = 48.0  # a mouse's length in stored pictures
TILE = 192  # training tile side, pixels of the network's picture


# ------------------------------------------------------------------------------------------------ network
class _Block(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.SiLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.SiLU(inplace=True))

    def forward(self, x):
        return self.body(x)


class FinderNet(nn.Module):
    """A small U-Net: a grey picture in (1 x H x W, sides a multiple of 16; with ``in_ch`` 2 also the difference
    from the empty arena), the body's logit out at stride 2."""

    def __init__(self, width: int = 24, in_ch: int = 1):
        super().__init__()
        w = width
        self.stem = _Block(in_ch, w)
        self.d1 = _Block(w, 2 * w)
        self.d2 = _Block(2 * w, 4 * w)
        self.d3 = _Block(4 * w, 6 * w)
        self.d4 = _Block(6 * w, 8 * w)
        self.u3 = _Block(8 * w + 6 * w, 6 * w)
        self.u2 = _Block(6 * w + 4 * w, 4 * w)
        self.u1 = _Block(4 * w + 2 * w, 2 * w)
        self.head = nn.Conv2d(2 * w, 1, 1)

    def forward(self, x):
        s0 = self.stem(x)
        s1 = self.d1(F.max_pool2d(s0, 2))
        s2 = self.d2(F.max_pool2d(s1, 2))
        s3 = self.d3(F.max_pool2d(s2, 2))
        s4 = self.d4(F.max_pool2d(s3, 2))
        y = self.u3(torch.cat([F.interpolate(s4, scale_factor=2.0, mode="nearest"), s3], 1))
        y = self.u2(torch.cat([F.interpolate(y, scale_factor=2.0, mode="nearest"), s2], 1))
        y = self.u1(torch.cat([F.interpolate(y, scale_factor=2.0, mode="nearest"), s1], 1))
        return self.head(y)


class FinderNetFast(nn.Module):
    """The same job for about a quarter of the work: the first layer already halves the picture, five levels
    (stride 2 to 32), widths 16-128. Body logit out at stride 2."""

    def __init__(self, width: int = 16, in_ch: int = 1):
        super().__init__()
        w = width
        self.stem = nn.Sequential(nn.Conv2d(in_ch, w, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(w),
                                  nn.SiLU(inplace=True))
        self.e1 = _Block(w, w)  # /2
        self.e2 = _Block(w, 2 * w)  # /4
        self.e3 = _Block(2 * w, 4 * w)  # /8
        self.e4 = _Block(4 * w, 6 * w)  # /16
        self.e5 = _Block(6 * w, 8 * w)  # /32
        self.u4 = _Block(8 * w + 6 * w, 6 * w)
        self.u3 = _Block(6 * w + 4 * w, 4 * w)
        self.u2 = _Block(4 * w + 2 * w, 2 * w)
        self.u1 = _Block(2 * w + w, w)
        self.head = nn.Conv2d(w, 1, 1)

    def forward(self, x):
        s1 = self.e1(self.stem(x))
        s2 = self.e2(F.max_pool2d(s1, 2))
        s3 = self.e3(F.max_pool2d(s2, 2))
        s4 = self.e4(F.max_pool2d(s3, 2))
        s5 = self.e5(F.max_pool2d(s4, 2))
        y = self.u4(torch.cat([F.interpolate(s5, scale_factor=2.0, mode="nearest"), s4], 1))
        y = self.u3(torch.cat([F.interpolate(y, scale_factor=2.0, mode="nearest"), s3], 1))
        y = self.u2(torch.cat([F.interpolate(y, scale_factor=2.0, mode="nearest"), s2], 1))
        y = self.u1(torch.cat([F.interpolate(y, scale_factor=2.0, mode="nearest"), s1], 1))
        return self.head(y)


ARCHS = {"unet": FinderNet, "fast": FinderNetFast}


# ------------------------------------------------------------------------------------------------ pictures
@dataclass
class Pictures:
    """Compressed grey pictures (JPEG bytes) and label maps (PNG bytes), the set each came from, and where known
    the empty arena behind it (JPEG bytes, or empty bytes: the median of the set's pictures from the same camera)."""

    gray: list[bytes] = field(default_factory=list)
    labels: list[bytes] = field(default_factory=list)
    group: list[int] = field(default_factory=list)
    names: list[str] = field(default_factory=list)  # set names, indexed by group
    background: list[bytes] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.gray)

    def add(self, gray: np.ndarray, labels: np.ndarray, group: int, background: np.ndarray | None = None) -> None:
        self.gray.append(cv2.imencode(".jpg", gray, [cv2.IMWRITE_JPEG_QUALITY, 94])[1].tobytes())
        self.labels.append(cv2.imencode(".png", labels)[1].tobytes())
        self.group.append(int(group))
        self.background.append(b"" if background is None else
                               cv2.imencode(".jpg", background, [cv2.IMWRITE_JPEG_QUALITY, 94])[1].tobytes())

    def get(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        g = cv2.imdecode(np.frombuffer(self.gray[i], np.uint8), cv2.IMREAD_GRAYSCALE)
        lab = cv2.imdecode(np.frombuffer(self.labels[i], np.uint8), cv2.IMREAD_UNCHANGED)
        return g, lab

    def get_background(self, i: int) -> np.ndarray | None:
        if i >= len(self.background) or not self.background[i]:
            return None
        return cv2.imdecode(np.frombuffer(self.background[i], np.uint8), cv2.IMREAD_GRAYSCALE)

    def save(self, path: Path) -> None:
        np.savez(path, gray=np.array(self.gray, dtype=object), labels=np.array(self.labels, dtype=object),
                 group=np.array(self.group), names=np.array(self.names),
                 background=np.array(self.background, dtype=object))

    @classmethod
    def load(cls, path: Path) -> Pictures:
        z = np.load(path, allow_pickle=True)
        bg = list(z["background"]) if "background" in z.files else []
        return cls(list(z["gray"]), list(z["labels"]), [int(g) for g in z["group"]], [str(n) for n in z["names"]],
                   bg)


def _mouse_cut(pics: Pictures, rng) -> tuple[np.ndarray, np.ndarray] | None:
    """One mouse cut from a random picture: (grey patch, mask), stored size."""
    g, lab = pics.get(int(rng.integers(len(pics))))
    ids = [int(v) for v in np.unique(lab) if v > 0]
    if not ids:
        return None
    k = ids[int(rng.integers(len(ids)))]
    ys, xs = np.nonzero(lab == k)
    if len(xs) < 40:
        return None
    pad = 6
    y0, y1 = max(0, ys.min() - pad), min(g.shape[0], ys.max() + 1 + pad)
    x0, x1 = max(0, xs.min() - pad), min(g.shape[1], xs.max() + 1 + pad)
    return g[y0:y1, x0:x1].copy(), (lab[y0:y1, x0:x1] == k)


def _paste(tile: np.ndarray, target: np.ndarray, cut: tuple[np.ndarray, np.ndarray], scale: float, rng) -> None:
    """Paste a mouse onto the tile (in place): turned at random, anywhere, or touching a mouse already there."""
    pg, pm = cut
    h, w = pg.shape
    c = np.array([w / 2.0, h / 2.0])
    if target.any() and rng.random() < 0.4:
        ys, xs = np.nonzero(target > 0.5)
        j = int(rng.integers(len(xs)))
        th = rng.uniform(0, 2 * np.pi)
        dest = np.array([xs[j], ys[j]], float) + rng.uniform(0.2, 0.6) * LENGTH * np.array([np.cos(th), np.sin(th)])
    else:
        dest = rng.uniform(0.1, 0.9, 2) * TILE
    M = cv2.getRotationMatrix2D((float(c[0]), float(c[1])), rng.uniform(0, 360), scale)
    M[:, 2] += dest - c
    g2 = cv2.warpAffine(pg.astype(np.float32), M, (TILE, TILE), flags=cv2.INTER_LINEAR)
    m2 = cv2.warpAffine(pm.astype(np.float32), M, (TILE, TILE), flags=cv2.INTER_LINEAR)
    if (m2 > 0.5).sum() < 30:
        return
    soft = cv2.GaussianBlur(m2, (0, 0), 0.7)
    tile[:] = tile * (1 - soft) + g2 * soft
    target[:] = np.maximum(target, (m2 > 0.5).astype(np.float32))


def example(pics: Pictures, i: int, rng, paste_share: float = 0.5, in_ch: int = 1,
            drop_background: float = 0.15) -> tuple[np.ndarray, np.ndarray]:
    """One training example: input (in_ch, TILE, TILE) float32, target (1, TILE/2, TILE/2) float32 (body or not).
    With ``in_ch`` 2 the second channel is the picture minus the empty arena (zeros where that is not known, and
    for a share ``drop_background`` of the examples), on the picture's scale."""
    g, lab = pics.get(i)
    bg = pics.get_background(i) if in_ch == 2 and rng.random() >= drop_background else None
    length = LENGTH * float(np.exp(rng.uniform(np.log(0.7), np.log(1.45))))
    scale = length / STORE_LENGTH
    ids = [int(v) for v in np.unique(lab) if v > 0]
    if ids and rng.random() < 0.75:
        k = ids[int(rng.integers(len(ids)))]
        ys, xs = np.nonzero(lab == k)
        c = np.array([xs.mean(), ys.mean()]) + rng.normal(0, 0.8 * STORE_LENGTH, 2)
    else:
        c = rng.uniform(0, 1, 2) * np.array([g.shape[1], g.shape[0]])
    M = cv2.getRotationMatrix2D((float(c[0]), float(c[1])), rng.uniform(0, 360), scale)
    M[:, 2] += np.array([TILE / 2, TILE / 2]) - c
    if rng.random() < 0.5:
        M = np.array([[-1, 0, TILE - 1], [0, 1, 0]], np.float64) @ np.vstack([M, [0, 0, 1]])
    tile = cv2.warpAffine(g.astype(np.float32), M, (TILE, TILE), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT)
    empty = None if bg is None else cv2.warpAffine(bg.astype(np.float32), M, (TILE, TILE), flags=cv2.INTER_LINEAR,
                                                   borderMode=cv2.BORDER_REFLECT)
    body = cv2.warpAffine((lab > 0).astype(np.float32), M, (TILE, TILE), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT)
    body = (body > 0.5).astype(np.float32)
    if rng.random() < paste_share:
        for _ in range(1 + int(rng.random() < 0.3)):
            cut = _mouse_cut(pics, rng)
            if cut is not None:
                _paste(tile, body, cut, scale, rng)
    # light, contrast, coat, uneven light, blur (the same for the picture and the empty arena), noise, compression
    invert = rng.random() < 0.15
    gamma = float(np.exp(rng.uniform(np.log(0.6), np.log(1.6))))
    contrast, shift = rng.uniform(0.5, 1.4), rng.uniform(-30, 30)
    slope = rng.uniform(-40, 40, 2) if rng.random() < 0.3 else None
    blur = rng.uniform(0.4, 1.6) if rng.random() < 0.4 else None
    noise = rng.uniform(0, 7)
    quality = int(rng.integers(30, 90)) if rng.random() < 0.3 else None

    def look(im: np.ndarray) -> np.ndarray:
        if invert:
            im = 255.0 - im
        t = np.clip(im, 0, 255) / 255.0
        im = (t ** gamma - 0.5) * contrast * 255.0 + 128.0 + shift
        if slope is not None:
            yy, xx = np.mgrid[0:TILE, 0:TILE].astype(np.float32) / TILE
            im = im + slope[0] * (xx - 0.5) + slope[1] * (yy - 0.5)
        if blur is not None:
            im = cv2.GaussianBlur(im.astype(np.float32), (0, 0), blur)
        im = im + rng.normal(0, noise, im.shape).astype(np.float32)
        if quality is not None:
            enc = cv2.imencode(".jpg", np.clip(im, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, quality])[1]
            im = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE).astype(np.float32)
        return im.astype(np.float32)

    tile = look(tile)
    med = float(np.median(tile)) + rng.normal(0, 3)
    spread = (float(np.percentile(np.abs(tile - med), 90)) + 1.0) * rng.uniform(0.85, 1.15)
    chans = [(tile - med) / spread]
    if in_ch == 2:
        chans.append(np.zeros_like(tile) if empty is None else
                     cv2.GaussianBlur(tile - look(empty), (0, 0), 1.0) / spread)
    x = np.stack(chans).astype(np.float32)
    H = TILE // OUT_STRIDE
    y = cv2.resize(body, (H, H), interpolation=cv2.INTER_AREA)[None].astype(np.float32)
    return x, y


class _Examples(torch.utils.data.IterableDataset):
    def __init__(self, pics: Pictures, batch: int, seed: int, paste_share: float, in_ch: int = 1):
        self.pics, self.batch, self.seed, self.paste_share, self.in_ch = pics, batch, seed, paste_share, in_ch
        groups = np.asarray(pics.group)
        counts = np.bincount(groups)
        w = 1.0 / np.sqrt(counts[groups])  # each set weighs the square root of its size
        self.p = w / w.sum()

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng(self.seed + (info.id if info else 0) * 7919)
        while True:
            idx = rng.choice(len(self.pics), size=self.batch, p=self.p)
            xs, ys = zip(*(example(self.pics, int(i), rng, self.paste_share, self.in_ch) for i in idx),
                         strict=True)
            yield torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys))


def loss_fn(logit, target):
    bce = F.binary_cross_entropy_with_logits(logit, target, pos_weight=torch.tensor(2.0, device=logit.device))
    p = torch.sigmoid(logit)
    inter = (p * target).sum((1, 2, 3))
    dice = 1 - (2 * inter + 1) / (p.sum((1, 2, 3)) + target.sum((1, 2, 3)) + 1)
    return bce + 0.5 * dice.mean(), {"bce": float(bce.detach()), "dice": float(dice.mean().detach())}


# ------------------------------------------------------------------------------------------------ training
@dataclass
class FinderTrainSettings:
    steps: int = 12000
    batch: int = 32
    learning_rate: float = 2e-3
    width: int = 24
    arch: str = "unet"  # "unet" (FinderNet) or "fast" (FinderNetFast)
    in_ch: int = 1  # 2: the difference from the empty arena as a second channel
    paste_share: float = 0.5
    seed: int = 0
    workers: int = 6
    device: str = "auto"
    max_seconds: float = 4 * 3600.0


def train_finder(pics: Pictures, settings: FinderTrainSettings | None = None, log=print) -> tuple[nn.Module, dict]:
    s = settings or FinderTrainSettings()
    torch.manual_seed(s.seed)
    dev = torch.device("cuda" if (s.device == "auto" and torch.cuda.is_available()) else
                       ("cpu" if s.device == "auto" else s.device))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = ARCHS[s.arch](s.width, s.in_ch).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=s.learning_rate, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, s.learning_rate, total_steps=s.steps, pct_start=0.05)
    loader = torch.utils.data.DataLoader(_Examples(pics, s.batch, s.seed, s.paste_share, s.in_ch), batch_size=None,
                                         num_workers=s.workers, persistent_workers=s.workers > 0,
                                         prefetch_factor=4 if s.workers else None)
    started = time.monotonic()
    hist = []
    model.train()
    for step, (x, y) in enumerate(loader):
        if step >= s.steps:
            break
        out = model(x.to(dev, non_blocking=True))
        loss, parts = loss_fn(out, y.to(dev, non_blocking=True))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 500 == 0 or step == s.steps - 1:
            hist.append({"step": step, "loss": round(float(loss), 4), **{k: round(v, 4) for k, v in parts.items()},
                         "seconds": round(time.monotonic() - started)})
            log(json.dumps(hist[-1]), flush=True)
        if time.monotonic() - started > s.max_seconds:
            break
    model.eval()
    return model, {"settings": asdict(s), "history": hist, "device": str(dev),
                   "weights": int(sum(p.numel() for p in model.parameters()))}


def export_onnx(model: nn.Module, path: Path) -> None:
    model = model.to("cpu").eval()
    x = torch.zeros(1, model.stem[0].in_channels if isinstance(model.stem, nn.Sequential)
                    else model.stem.body[0].in_channels, 128, 160)
    torch.onnx.export(model, x, str(path), input_names=["input"], output_names=["body"], opset_version=17,
                      dynamic_axes={"input": {0: "batch", 2: "height", 3: "width"},
                                    "body": {0: "batch", 2: "h", 3: "w"}}, dynamo=False)
