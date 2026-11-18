"""Train a pose model from labelled frames (needs PyTorch: ``uv sync --extra train``).

``train_model`` holds out whole recordings when there are several (else a tenth of the frames),
trains, measures the error on the held-out frames in pixels and as a share of the animal's length,
and writes ``<name>.onnx`` plus ``<name>.json`` (the model card: skeleton, how it was trained, the
held-out error). Running a model needs only ONNX Runtime (:mod:`vole.pose.run`).

Defaults are the milestone 0 feasibility settings (docs/research/feasibility-pose.md): Gaussian
targets of 2 cells, mean squared error, AdamW, cosine learning rate 2e-3, batch 16, rotation over the
full circle (top view), zoom 0.8-1.25, brightness and contrast, mirroring with left/right swapped,
crop centre moved by up to 0.2 animal lengths.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from vole.pose import crops as C
from vole.pose.labels import LabelStore, read_picture

REGION = 2 * C.CROP  # pre-cut region side in crop pixels; room for rotation, zoom and jitter
MODEL_FORMAT = "vole-pose-model"


@dataclass
class TrainSettings:
    steps: int = 2000
    batch: int = 16
    learning_rate: float = 2e-3
    seed: int = 0
    device: str = "auto"  # "cpu", "cuda", "mps" or "auto"
    rotate: bool = True  # full-circle rotation: right for a camera above the arena
    held_out_share: float = 0.1
    held_out_groups: list[str] | None = None  # hold out exactly these recordings


@dataclass
class TrainResult:
    onnx_path: Path
    card_path: Path
    card: dict = field(default_factory=dict)
    model: object = None  # the trained network (PyTorch), for further evaluation


@dataclass
class _Region:
    img: np.ndarray  # (REGION, REGION) uint8, animal centred, scaled to the crop convention
    kp: np.ndarray  # (K, 2) in region pixels
    to_region: np.ndarray  # 2x3 image -> region
    length_px: float  # animal length in image pixels
    index: int  # index into the label store


def _regions(store: LabelStore, idx: list[int], lengths: dict[str, float]) -> list[_Region]:
    sk = store.skeleton
    out = []
    for i in idx:
        f = store.frames[i]
        img = read_picture(f)
        centre = np.nanmean(f.xy, axis=0)
        length = lengths[f.group]
        s = C.CROP / (C.BODY_LENGTHS * length)
        m = np.array([[s, 0, REGION / 2 - s * centre[0]], [0, s, REGION / 2 - s * centre[1]]],
                     np.float32)
        interp = 3 if s < 1 else 1  # INTER_AREA / INTER_LINEAR
        import cv2

        reg = cv2.warpAffine(img, m, (REGION, REGION), flags=interp,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        out.append(_Region(reg, C.apply(m, f.xy), m, length, i))
    del sk
    return out


def group_lengths(store: LabelStore) -> dict[str, float]:
    """The median animal length of each recording, in image pixels."""
    sk = store.skeleton
    li = (sk.points.index(sk.length[0]), sk.points.index(sk.length[1])) if sk.length else None
    by: dict[str, list[float]] = {}
    for f in store.frames:
        by.setdefault(f.group, []).append(C.animal_length(f.xy, li))
    out = {}
    for g, v in by.items():
        val = float(np.nanmedian(v)) if np.isfinite(v).any() else math.nan
        if not np.isfinite(val) or val <= 0:
            raise ValueError(f"cannot tell the animal's length in {g!r}: label the "
                             f"{' and '.join(sk.length) if sk.length else 'points'} on some frames")
        out[g] = val
    return out


def split_held_out(store: LabelStore, share: float, seed: int) -> tuple[list[int], list[int]]:
    """Training and held-out frame indices; whole recordings held out when there are four or
    more, else a random share of frames."""
    usable = [i for i, f in enumerate(store.frames) if np.isfinite(f.xy).all(1).sum() >= 2]
    rng = np.random.default_rng(seed)
    groups = sorted({store.frames[i].group for i in usable})
    if len(groups) >= 4:
        order = list(rng.permutation(groups))
        held: list[int] = []
        for g in order:
            if len(held) >= share * len(usable):
                break
            held += [i for i in usable if store.frames[i].group == g]
    else:
        n = max(1, round(share * len(usable))) if len(usable) >= 10 else 0
        held = sorted(int(i) for i in rng.choice(usable, size=n, replace=False)) if n else []
    hs = set(held)
    return [i for i in usable if i not in hs], sorted(held)


def _sample(reg: _Region, rng: np.random.Generator, augment: bool, perm: list[int],
            rotate: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    length_r = C.CROP / C.BODY_LENGTHS  # animal length in region pixels
    centre = np.nanmean(reg.kp, axis=0) + rng.uniform(-1, 1, 2) * C.CENTRE_JITTER * length_r
    angle = rng.uniform(-180, 180) if (augment and rotate) else 0.0
    zoom = rng.uniform(0.8, 1.25) if augment else 1.0
    flip = bool(augment and rng.random() < 0.5)  # a mirrored mouse is a mouse, twins swapped
    m = C.crop_matrix(centre, length_r, angle, zoom, flip)
    crop = C.cut(reg.img, m)
    kp = C.apply(m, reg.kp)
    if flip:
        kp = kp[perm]
    if augment:
        crop = np.clip(crop.astype(np.float32) * rng.uniform(0.7, 1.3) + rng.uniform(-30, 30),
                       0, 255).astype(np.uint8)
    return crop, kp.astype(np.float32), m


def _device(name: str):  # noqa: ANN202
    import torch

    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train_model(
    store: LabelStore,
    out_dir: str | os.PathLike,
    name: str = "pose_model",
    settings: TrainSettings | None = None,
    progress: Callable[[int, int, float], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> TrainResult:
    import torch

    from vole.pose.network import PoseNet, n_params

    st = settings or TrainSettings()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(st.seed)
    rng = np.random.default_rng(st.seed)
    sk = store.skeleton
    perm = sk.flip_permutation()
    lengths = group_lengths(store)
    if st.held_out_groups is not None:
        hg = set(st.held_out_groups)
        usable = [i for i, f in enumerate(store.frames) if np.isfinite(f.xy).all(1).sum() >= 2]
        train_idx = [i for i in usable if store.frames[i].group not in hg]
        held_idx = [i for i in usable if store.frames[i].group in hg]
    else:
        train_idx, held_idx = split_held_out(store, st.held_out_share, st.seed)
    if len(train_idx) + len(held_idx) < 20:
        raise ValueError(f"only {len(train_idx) + len(held_idx)} frames have at least two labelled points; "
                         "label at least 20 to train a first model")
    regions = _regions(store, train_idx, lengths)
    dev = _device(st.device)
    model = PoseNet(k=len(sk.points)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=st.learning_rate, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=st.steps)
    t0 = time.perf_counter()
    model.train()
    last_loss = math.nan
    steps_done = 0
    for step in range(st.steps):
        if should_stop and should_stop():
            break
        pick = rng.integers(0, len(regions), st.batch)
        xs, hms, ws = [], [], []
        for j in pick:
            c, kp, _ = _sample(regions[j], rng, True, perm, st.rotate)
            h, w = C.gaussian_targets(kp)
            xs.append(c)
            hms.append(h)
            ws.append(w)
        x = torch.from_numpy(np.stack(xs)[:, None]).float().to(dev)
        y = torch.from_numpy(np.stack(hms)).to(dev)
        w = torch.from_numpy(np.stack(ws)).to(dev)
        pred = model(x)
        loss = (((pred - y) ** 2).mean((2, 3)) * w).sum() / w.sum().clamp(min=1) * 1000
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        last_loss = float(loss.detach().cpu())
        steps_done = step + 1
        if progress and (step % 10 == 0 or step == st.steps - 1):
            progress(step + 1, st.steps, last_loss)
    train_s = time.perf_counter() - t0
    model.eval().cpu()

    held = evaluate_held_out(model, store, held_idx, lengths, st.seed)
    onnx_path = out_dir / f"{name}.onnx"
    export_onnx(model, onnx_path)
    card = {
        "format": MODEL_FORMAT, "version": 1, "skeleton": sk.to_json(),
        "crop": {"size": C.CROP, "body_lengths": C.BODY_LENGTHS, "stride": C.STRIDE},
        "trained": {
            "frames": len(train_idx), "held_out_frames": len(held_idx),
            "recordings": sorted({store.frames[i].group for i in train_idx}),
            "held_out_recordings": sorted({store.frames[i].group for i in held_idx}),
            # held-out frames from recordings also used in training: their error is likely too kind
            "held_out_same_recordings": bool({store.frames[i].group for i in held_idx}
                                             & {store.frames[i].group for i in train_idx}),
            "steps": steps_done, "steps_planned": st.steps, "seconds": round(train_s, 1),
            "device": str(dev), "seed": st.seed, "learning_rate": st.learning_rate,
            "batch": st.batch, "rotate": st.rotate, "final_loss": last_loss,
            "parameters": n_params(model),
        },
        "held_out_error": held,
    }
    try:
        from vole import __version__ as vv
    except ImportError:  # pragma: no cover
        vv = "unknown"
    card["vole_version"] = vv
    card_path = out_dir / f"{name}.json"
    card_path.write_text(json.dumps(card, indent=1), encoding="utf-8")
    return TrainResult(onnx_path, card_path, card, model)


def evaluate_held_out(model, store: LabelStore, idx: list[int], lengths: dict[str, float],  # noqa: ANN001
                      seed: int) -> dict:
    """Error on frames the model never saw. The crop centre is moved as in training (an
    imperfect tracker), with a fixed seed."""
    import torch

    if not idx:
        return {"n_frames": 0, "note": "too few frames to hold any out"}
    sk = store.skeleton
    regs = _regions(store, idx, lengths)
    rng = np.random.default_rng(seed + 12345)
    crops, ms = [], []
    for r in regs:
        c, _, m = _sample(r, rng, False, sk.flip_permutation(), False)
        crops.append(c)
        ms.append(m)
    with torch.no_grad():
        hm = model(torch.from_numpy(np.stack(crops)[:, None]).float()).numpy()
    pc, _ = C.decode(hm)
    errs, rel = [], []
    for r, m, p in zip(regs, ms, pc, strict=True):
        img_pts = C.apply(C.invert(r.to_region), C.apply(C.invert(m), p))
        e = np.linalg.norm(img_pts - store.frames[r.index].xy, axis=-1)
        errs.append(e)
        rel.append(e / r.length_px)
    e, q = np.array(errs), np.array(rel)

    def stats(a: np.ndarray, b: np.ndarray) -> dict:
        ok = np.isfinite(a)
        if not ok.any():
            return {"n": 0}
        return {"n": int(ok.sum()), "mean_px": round(float(a[ok].mean()), 3),
                "median_px": round(float(np.median(a[ok])), 3),
                "p90_px": round(float(np.percentile(a[ok], 90)), 3),
                "mean_pct_length": round(float(100 * b[ok].mean()), 3)}

    out = {"n_frames": len(idx), "all": stats(e.ravel(), q.ravel())}
    out["points"] = {p: stats(e[:, k], q[:, k]) for k, p in enumerate(sk.points)}
    return out


def export_onnx(model, path: Path) -> None:  # noqa: ANN001
    import torch

    dummy = torch.zeros(1, 1, C.CROP, C.CROP)
    kwargs = dict(input_names=["crop"], output_names=["heatmaps"],
                  dynamic_axes={"crop": {0: "n"}, "heatmaps": {0: "n"}}, opset_version=17)
    import warnings

    # The TorchScript exporter is deprecated but needs no extra packages and exports this plain
    # convolutional network exactly (checked in milestone 0: heatmaps within 5e-6 of PyTorch's).
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        try:
            torch.onnx.export(model, dummy, str(path), dynamo=False, **kwargs)
        except TypeError:  # older torch without the dynamo switch
            torch.onnx.export(model, dummy, str(path), **kwargs)


def train_job(request: dict, queue, cancel) -> None:  # noqa: ANN001
    """Worker-process entry point for training (``Session.training_request``). Sends
    ``("progress", step, total, loss)``, then ``("done", onnx_path, card)`` or ``("failed", message)``.
    Without PyTorch it fails with words that say how to add it."""
    try:
        import torch  # noqa: F401
    except ImportError:
        queue.put(("failed", "Training a pose model needs the training add-on (PyTorch), which is not "
                             "installed. Running a model does not need it."))
        return
    try:
        from vole.pose.labels import LabelStore

        store = LabelStore.load(request["labels"])
        r = train_model(store, request["out_dir"], request["name"], TrainSettings(steps=int(request["steps"])),
                        progress=lambda s, n, loss: queue.put(("progress", s, n, loss)),
                        should_stop=cancel.is_set)
        queue.put(("done", str(r.onnx_path), r.card))
    except Exception as exc:  # noqa: BLE001 - reported to the user
        queue.put(("failed", f"Training stopped: {exc}"))

