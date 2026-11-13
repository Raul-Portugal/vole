"""Shared code for the pose feasibility spike (experiment code, not product code).

Data loading for the DeepLabCut open-field project, the crop/augmentation
pipeline, the keypoint model and the heatmap decoder. Written from scratch for
this spike. The CSPNeXt backbone layout follows the published RTMDet/RTMPose
architecture (MMDetection / MMPose, Apache-2.0) so that the Apache-2.0
`DeepLabCut/DeepLabCut-Backbones` weights can be loaded; no code was copied
from DeepLabCut, DeepLabCut-live or sleap-nn.

The dataset is treated as untrusted: only CSV label files and PNG images are
read. No pickle, no HDF5 object loading, nothing executed.
"""

from __future__ import annotations

import csv
import math
import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[3]
DATA = REPO / "eval" / "data" / "dlc-openfield" / "openfield-Pranav-2018-08-20" / "labeled-data"
SCRATCH = Path(os.environ.get(
    "POSE_SPIKE_SCRATCH",
    r"~\AppData\Local\Temp\claude\eb38471e93522dea\8f2a3541-ed9c-41f7-b52e-522b34113773\scratchpad\pose_spike",
))

BODYPARTS = ["snout", "leftear", "rightear", "tailbase"]
FLIP_PERM = [0, 2, 1, 3]  # left/right ear swap under a mirror flip
CROP = 256
STRIDE = 4  # heatmap is 64 x 64
HM = CROP // STRIDE
OFFSET = 25  # crop centre is displaced by up to +-25 px, train and test (imperfect tracker)
PAD_REGION = 512  # pre-cut region around the animal; big enough for rotation + scale + offset

# Split by video, holding out whole mice: m4 (camera 1, 640x480) and m8 (camera 2, ~800x800).
TEST_VIDEOS = ["m4s1", "m8s1"]


# --------------------------------------------------------------------------- data

@dataclass
class Frame:
    video: str
    name: str
    path: Path
    kp: np.ndarray  # (K, 2) float, NaN where not labelled


def load_labels(data_dir: Path = DATA) -> list[Frame]:
    """Parse every labeled-data/<video>/CollectedData_*.csv (3 header rows: scorer/bodyparts/coords)."""
    frames: list[Frame] = []
    for vdir in sorted(p for p in data_dir.iterdir() if p.is_dir()):
        csvs = sorted(vdir.glob("CollectedData_*.csv"))
        if not csvs:
            continue
        with open(csvs[0], newline="") as fh:
            rows = list(csv.reader(fh))
        parts, coords = rows[1], rows[2]
        cols = {}
        for j in range(1, len(parts)):
            cols[(parts[j], coords[j])] = j
        for r in rows[3:]:
            if not r or not r[0]:
                continue
            kp = np.full((len(BODYPARTS), 2), np.nan, np.float32)
            for k, bp in enumerate(BODYPARTS):
                for c, ax in enumerate("xy"):
                    s = r[cols[(bp, ax)]].strip()
                    if s:
                        kp[k, c] = float(s)
            name = r[0].replace("\\", "/").split("/")[-1]
            frames.append(Frame(vdir.name, name, vdir / name, kp))
    return frames


def split(frames: list[Frame]) -> tuple[list[Frame], list[Frame]]:
    train = [f for f in frames if f.video not in TEST_VIDEOS]
    test = [f for f in frames if f.video in TEST_VIDEOS]
    return train, test


def animal_centre(kp: np.ndarray) -> np.ndarray:
    return np.nanmean(kp, axis=0)


@dataclass
class Region:
    """A PAD_REGION x PAD_REGION grey patch cut around the labelled animal centre,
    resampled so that the crop side (2 x the video's median snout-tail length)
    becomes CROP pixels."""
    img: np.ndarray  # uint8 (R, R)
    A: np.ndarray  # 2x3 affine, original image coords -> region coords
    kp: np.ndarray  # keypoints in region coordinates


CROP_BODY_LENGTHS = 2.0  # crop side = 2 x median snout-tail length of the video


def video_scales(frames: list[Frame]) -> dict[str, float]:
    """Crop pixels per original pixel, per video. Stands in for the tracker's estimate of
    animal size (blob size / arena calibration); uses the median over the video only."""
    by: dict[str, list] = {}
    for f in frames:
        by.setdefault(f.video, []).append(np.linalg.norm(f.kp[0] - f.kp[3]))
    return {v: CROP / (CROP_BODY_LENGTHS * float(np.nanmedian(d))) for v, d in by.items()}


def cut_region(fr: Frame, scale: float) -> Region:
    img = cv2.imread(str(fr.path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise RuntimeError(f"cannot read {fr.path}")
    c = animal_centre(fr.kp)
    A = np.array([[scale, 0, PAD_REGION / 2 - scale * c[0]],
                  [0, scale, PAD_REGION / 2 - scale * c[1]]], np.float32)
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    reg = cv2.warpAffine(img, A, (PAD_REGION, PAD_REGION), flags=interp,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return Region(reg, A, apply_affine(A, fr.kp))


def load_regions(frames: list[Frame], scales: dict[str, float]) -> list[Region]:
    return [cut_region(f, scales[f.video]) for f in frames]


def crop_affine(centre: np.ndarray, angle_deg: float = 0.0, scale: float = 1.0, flip: bool = False) -> np.ndarray:
    """2x3 matrix mapping region coords -> crop coords (crop centre at CROP/2)."""
    a = math.radians(angle_deg)
    ca, sa = math.cos(a) * scale, math.sin(a) * scale
    R = np.array([[ca, -sa], [sa, ca]], np.float64)
    if flip:
        R = R @ np.array([[-1, 0], [0, 1]], np.float64)
    t = np.array([CROP / 2, CROP / 2]) - R @ centre
    return np.hstack([R, t[:, None]]).astype(np.float32)


def apply_affine(M: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return pts @ M[:, :2].T + M[:, 2]


def invert_affine(M: np.ndarray) -> np.ndarray:
    return cv2.invertAffineTransform(M)


def make_sample(reg: Region, rng: np.random.Generator, augment: bool):
    """Return crop (uint8 HxW), keypoints in crop coords (K,2), the affine used."""
    centre = animal_centre(reg.kp) + rng.uniform(-OFFSET, OFFSET, size=2)
    if augment:
        angle = rng.uniform(-180, 180)
        scale = rng.uniform(0.8, 1.25)
        flip = bool(rng.random() < 0.5)
    else:
        angle, scale, flip = 0.0, 1.0, False
    M = crop_affine(centre, angle, scale, flip)
    crop = cv2.warpAffine(reg.img, M, (CROP, CROP), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    kp = apply_affine(M, reg.kp)
    if flip:
        kp = kp[FLIP_PERM]
    if augment:
        alpha = rng.uniform(0.7, 1.3)  # contrast
        beta = rng.uniform(-30, 30)  # brightness
        crop = np.clip(crop.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    return crop, kp.astype(np.float32), M


def gaussian_targets(kp: np.ndarray, sigma: float = 2.0):
    """Heatmap targets (K, HM, HM) and visibility weights (K,)."""
    K = kp.shape[0]
    ys, xs = np.mgrid[0:HM, 0:HM].astype(np.float32)
    hm = np.zeros((K, HM, HM), np.float32)
    w = np.zeros((K,), np.float32)
    for k in range(K):
        # heatmap cell i <-> crop coordinate 4i + 2; decode() uses the exact inverse
        x, y = kp[k, 0] / STRIDE - 0.5, kp[k, 1] / STRIDE - 0.5
        if not np.isfinite(x) or x < -2 or y < -2 or x > HM + 1 or y > HM + 1:
            continue
        hm[k] = np.exp(-((xs - x) ** 2 + (ys - y) ** 2) / (2 * sigma ** 2))
        w[k] = 1.0
    return hm, w


def batch_from(regions, idx, rng, augment):
    crops, hms, ws = [], [], []
    for i in idx:
        c, kp, _ = make_sample(regions[i], rng, augment)
        h, w = gaussian_targets(kp)
        crops.append(c)
        hms.append(h)
        ws.append(w)
    x = torch.from_numpy(np.stack(crops)[:, None])
    return x, torch.from_numpy(np.stack(hms)), torch.from_numpy(np.stack(ws))


# --------------------------------------------------------------------------- model

class ConvBNAct(nn.Module):
    def __init__(self, cin, cout, k=1, s=1, groups=1):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, s, k // 2, groups=groups, bias=False)
        self.norm = nn.BatchNorm2d(cout, eps=1e-3, momentum=0.03)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


class DWSep(nn.Module):
    def __init__(self, cin, cout, k=5):
        super().__init__()
        self.depthwise_conv = ConvBNAct(cin, cin, k, groups=cin)
        self.pointwise_conv = ConvBNAct(cin, cout, 1)

    def forward(self, x):
        return self.pointwise_conv(self.depthwise_conv(x))


class CSPNeXtBlock(nn.Module):
    def __init__(self, c, add_identity):
        super().__init__()
        self.conv1 = ConvBNAct(c, c, 3)
        self.conv2 = DWSep(c, c, 5)
        self.add = add_identity

    def forward(self, x):
        y = self.conv2(self.conv1(x))
        return x + y if self.add else y


class ChannelAttention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.fc = nn.Conv2d(c, c, 1, bias=True)

    def forward(self, x):
        return x * F.hardsigmoid(self.fc(x.mean((2, 3), keepdim=True)))


class CSPLayer(nn.Module):
    def __init__(self, cin, cout, n, add_identity):
        super().__init__()
        mid = cout // 2
        self.main_conv = ConvBNAct(cin, mid, 1)
        self.short_conv = ConvBNAct(cin, mid, 1)
        self.final_conv = ConvBNAct(2 * mid, cout, 1)
        self.blocks = nn.Sequential(*[CSPNeXtBlock(mid, add_identity) for _ in range(n)])
        self.attention = ChannelAttention(2 * mid)

    def forward(self, x):
        y = torch.cat([self.blocks(self.main_conv(x)), self.short_conv(x)], 1)
        return self.final_conv(self.attention(y))


class SPP(nn.Module):
    def __init__(self, c, ks=(5, 9, 13)):
        super().__init__()
        mid = c // 2
        self.conv1 = ConvBNAct(c, mid, 1)
        self.pools = nn.ModuleList([nn.MaxPool2d(k, 1, k // 2) for k in ks])
        self.conv2 = ConvBNAct(mid * (len(ks) + 1), c, 1)

    def forward(self, x):
        x = self.conv1(x)
        return self.conv2(torch.cat([x] + [p(x) for p in self.pools], 1))


class CSPNeXt(nn.Module):
    """CSPNeXt backbone (RTMDet paper, arXiv 2212.07784). widen/deepen as in the s/t variants."""

    def __init__(self, widen=0.5, deepen=0.33, in_ch=1):
        super().__init__()
        ch = [int(c * widen) for c in (64, 128, 256, 512, 1024)]
        nb = [max(round(n * deepen), 1) for n in (3, 6, 6, 3)]
        s0 = ch[0] // 2
        self.stem = nn.Sequential(ConvBNAct(in_ch, s0, 3, 2), ConvBNAct(s0, s0, 3), ConvBNAct(s0, ch[0], 3))
        self.stage1 = nn.Sequential(ConvBNAct(ch[0], ch[1], 3, 2), CSPLayer(ch[1], ch[1], nb[0], True))
        self.stage2 = nn.Sequential(ConvBNAct(ch[1], ch[2], 3, 2), CSPLayer(ch[2], ch[2], nb[1], True))
        self.stage3 = nn.Sequential(ConvBNAct(ch[2], ch[3], 3, 2), CSPLayer(ch[3], ch[3], nb[2], True))
        self.stage4 = nn.Sequential(ConvBNAct(ch[3], ch[4], 3, 2), SPP(ch[4]), CSPLayer(ch[4], ch[4], nb[3], False))
        self.channels = ch[1:]

    def forward(self, x):
        x = self.stem(x)
        c2 = self.stage1(x)   # stride 4
        c3 = self.stage2(c2)  # stride 8
        c4 = self.stage3(c3)  # stride 16
        c5 = self.stage4(c4)  # stride 32
        return c2, c3, c4, c5


class PoseNet(nn.Module):
    """CSPNeXt backbone + light top-down FPN decoder -> K heatmaps at stride 4 (64x64)."""

    def __init__(self, k=4, widen=0.5, deepen=0.33, dec=64):
        super().__init__()
        self.backbone = CSPNeXt(widen, deepen, in_ch=1)
        chs = self.backbone.channels
        self.lat = nn.ModuleList([ConvBNAct(c, dec, 1) for c in chs])
        self.smooth = nn.ModuleList([DWSep(dec, dec, 5) for _ in chs[:-1]])
        self.out = nn.Conv2d(dec, k, 1)
        nn.init.normal_(self.out.weight, std=0.001)
        nn.init.constant_(self.out.bias, 0.0)
        # grey input normalisation (mean/std of the RGB ImageNet values averaged)
        self.register_buffer("mean", torch.tensor(116.5))
        self.register_buffer("std", torch.tensor(57.6))

    def forward(self, x_uint8_as_float):
        x = (x_uint8_as_float - self.mean) / self.std
        feats = self.backbone(x)
        p = self.lat[3](feats[3])
        for i in (2, 1, 0):
            p = F.interpolate(p, scale_factor=2.0, mode="nearest") + self.lat[i](feats[i])
            p = self.smooth[i](p)
        return self.out(p)


def load_pretrained_cspnext(model: PoseNet, path: Path) -> list[str]:
    """Load CSPNeXt weights (torch.save of {'state_dict': ...}); RGB stem summed to 1 grey channel."""
    sd = torch.load(path, map_location="cpu", weights_only=True)
    sd = sd.get("state_dict", sd)
    w = sd["stem.0.conv.weight"]
    sd["stem.0.conv.weight"] = w.sum(1, keepdim=True)
    missing, unexpected = model.backbone.load_state_dict(sd, strict=False)
    return list(missing) + ["unexpected:" + u for u in unexpected]


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


# --------------------------------------------------------------------------- decoding / evaluation

def decode(hm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Heatmaps (N,K,H,W) -> crop coordinates (N,K,2) and peak score (N,K).

    Integer argmax, then sub-pixel refinement by a second-order Taylor step on the
    log-heatmap around the peak, per axis (exact for a Gaussian peak; idea from
    the DARK paper, Zhang et al. CVPR 2020). Step clamped to +-1 cell.
    """
    N, K, H, W = hm.shape
    flat = hm.reshape(N, K, -1)
    idx = flat.argmax(-1)
    score = flat.max(-1)
    py, px = idx // W, idx % W
    L = np.log(np.clip(hm, 1e-8, None))
    out = np.zeros((N, K, 2), np.float32)
    for n in range(N):
        for k in range(K):
            y, x = int(py[n, k]), int(px[n, k])
            fx, fy = float(x), float(y)
            l = L[n, k]
            if 0 < x < W - 1:
                d, dd = 0.5 * (l[y, x + 1] - l[y, x - 1]), l[y, x + 1] - 2 * l[y, x] + l[y, x - 1]
                if dd < 0:
                    fx += float(np.clip(-d / dd, -1, 1))
            if 0 < y < H - 1:
                d, dd = 0.5 * (l[y + 1, x] - l[y - 1, x]), l[y + 1, x] - 2 * l[y, x] + l[y - 1, x]
                if dd < 0:
                    fy += float(np.clip(-d / dd, -1, 1))
            out[n, k] = ((fx + 0.5) * STRIDE, (fy + 0.5) * STRIDE)
    return out, score


def make_test_set(regions: list[Region], seed: int = 12345):
    """Fixed test crops: animal centre displaced by a seeded random offset of up to +-25 px."""
    rng = np.random.default_rng(seed)
    crops, Ms = [], []
    for r in regions:
        c, _, M = make_sample(r, rng, augment=False)
        crops.append(c)
        Ms.append(M)
    return np.stack(crops), Ms


@torch.no_grad()
def predict(model: nn.Module, crops: np.ndarray, device, bs: int = 32) -> np.ndarray:
    model.eval()
    outs = []
    for i in range(0, len(crops), bs):
        x = torch.from_numpy(crops[i:i + bs][:, None]).float().to(device)
        outs.append(model(x).float().cpu().numpy())
    return np.concatenate(outs)


def to_original(pred_crop: np.ndarray, Ms, regions) -> np.ndarray:
    out = np.zeros_like(pred_crop)
    for i, (M, r) in enumerate(zip(Ms, regions)):
        out[i] = apply_affine(invert_affine(r.A), apply_affine(invert_affine(M), pred_crop[i]))
    return out


def errors(pred_orig: np.ndarray, frames: list[Frame]) -> np.ndarray:
    gt = np.stack([f.kp for f in frames])
    return np.linalg.norm(pred_orig - gt, axis=-1)  # (N, K), NaN where unlabelled


def body_lengths(frames: list[Frame]) -> np.ndarray:
    """Per-frame snout-to-tail-base distance in original pixels."""
    return np.array([np.linalg.norm(f.kp[0] - f.kp[3]) for f in frames])


def _stats(e, rel):
    ok = np.isfinite(e)
    e, rel = e[ok], rel[ok]
    return {"mean": float(e.mean()), "rmse": float(np.sqrt((e ** 2).mean())),
            "median": float(np.median(e)), "mean_pct_body": float(100 * rel.mean()), "n": int(e.size)}


def summarise(err: np.ndarray, frames: list[Frame]) -> dict:
    """Error stats in original pixels, plus mean error as % of that frame's snout-tail distance."""
    rel = err / body_lengths(frames)[:, None]
    d = {bp: _stats(err[:, k], rel[:, k]) for k, bp in enumerate(BODYPARTS)}
    d["all"] = _stats(err.ravel(), rel.ravel())
    vids = sorted({f.video for f in frames})
    for v in vids:
        m = np.array([f.video == v for f in frames])
        d["video_" + v] = _stats(err[m].ravel(), rel[m].ravel())
    return d
