"""Train a pose model from labelled frames (needs PyTorch: ``uv sync --extra train``).

``train_model`` holds out whole recordings when there are several (else a tenth of the frames),
trains, measures the error on the held-out frames in pixels and as a share of the animal's length,
and writes ``<name>.onnx`` plus ``<name>.json`` (the model card: skeleton, how it was trained, the
held-out error). Running a model needs only ONNX Runtime (:mod:`vole.pose.run`).

Defaults are the milestone 0 feasibility settings (docs/research/feasibility-pose.md): Gaussian
targets of 2 cells, mean squared error, AdamW, cosine learning rate 2e-3, batch 16, rotation over the
full circle (top view), zoom 0.8-1.25, brightness and contrast, mirroring with left/right swapped,
crop centre moved by up to 0.2 animal lengths.

For large label sets (the general model: many labs, several animals per picture) the settings also
allow a wider and deeper network, each animal's own length instead of its recording's median, pictures
kept compressed in memory, crops made on several threads and a learning-rate warm-up. A point a label
set does not have counts for nothing in the loss (the idea SuperAnimal calls keypoint masking).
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

REGION_SHARE = 2  # pre-cut region side in crop sides; room for rotation, zoom and jitter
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
    widen: float = 0.5  # network width and depth (CSPNeXt "s" by default; "m" is 0.75 / 0.67)
    deepen: float = 0.33
    length_from: str = "group"  # "group": each recording's median length; "frame": each animal's own
    compress: bool | None = None  # keep pictures compressed in memory (None: when more than 3,000 frames)
    threads: int = 0  # threads that cut training crops (0: one, in the training loop)
    warmup: int = 0  # steps of linearly rising learning rate before the cosine decay
    init_from: str | None = None  # start from a trained model's weights (its ``.pt``); points matched by name
    body_lengths: float = C.BODY_LENGTHS  # crop side in animal lengths (wider keeps the tail end in the crop)
    crop_size: int = C.CROP  # crop side in pixels (wider crops need more to keep the head's detail)
    min_frames: int = 20  # fewer usable frames refuse to train (benchmarks of a few labels lower it)
    # the network also sees where this animal and the others are (ellipses; docs/PARITY.md section 12, P5)
    condition: bool = False


@dataclass
class TrainResult:
    onnx_path: Path
    card_path: Path
    card: dict = field(default_factory=dict)
    model: object = None  # the trained network (PyTorch), for further evaluation


@dataclass
class _Region:
    img: np.ndarray | bytes  # (REGION, REGION) uint8, animal centred, scaled to the crop convention; or PNG bytes
    kp: np.ndarray  # (K, 2) in region pixels
    to_region: np.ndarray  # 2x3 image -> region
    length_px: float  # animal length in image pixels
    index: int  # index into the label store
    others: list = field(default_factory=list)  # other labelled animals of the same picture, region pixels


def _length_index(sk) -> tuple[int, int] | None:  # noqa: ANN001
    return (sk.points.index(sk.length[0]), sk.points.index(sk.length[1])) if sk.length else None


def animal_centre(xy: np.ndarray, length_idx: tuple[int, int] | None) -> np.ndarray:
    """Where the crop is centred in training: midway between the length points (nose and tail base)
    when both are labelled, as the tracker's body centre is; else the mean of the labelled points."""
    if length_idx is not None:
        a, b = xy[length_idx[0]], xy[length_idx[1]]
        if np.isfinite(a).all() and np.isfinite(b).all():
            return (a + b) / 2
    return np.nanmean(xy, axis=0)


def frame_length(store: LabelStore, i: int, lengths: dict[str, float], length_from: str) -> float:
    f = store.frames[i]
    if length_from == "frame":
        d = C.animal_length(f.xy, _length_index(store.skeleton))
        if np.isfinite(d) and d > 0.3 * lengths[f.group]:  # a labelled extent of two close points is no length
            return d
    return lengths[f.group]


def _regions(store: LabelStore, idx: list[int], lengths: dict[str, float], length_from: str = "group",
             compress: bool = False, body_lengths: float = C.BODY_LENGTHS, size: int = C.CROP) -> list[_Region]:
    import cv2

    region = REGION_SHARE * size

    li = _length_index(store.skeleton)
    out = []
    pictures: dict[str, np.ndarray] = {}  # several animals of one picture: read it once
    by_picture: dict[str, list[int]] = {}  # every labelled animal of each picture, for the others' ellipses
    for j, f in enumerate(store.frames):
        by_picture.setdefault(f.image or f"{f.video}#{f.frame}", []).append(j)
    for i in idx:
        f = store.frames[i]
        key = f.image or f"{f.video}#{f.frame}"
        if key not in pictures:
            pictures.clear()
            pictures[key] = read_picture(f)
        img = pictures[key]
        centre = animal_centre(f.xy, li)
        length = frame_length(store, i, lengths, length_from)
        s = size / (body_lengths * length)
        m = np.array([[s, 0, region / 2 - s * centre[0]], [0, s, region / 2 - s * centre[1]]],
                     np.float32)
        interp = 3 if s < 1 else 1  # INTER_AREA / INTER_LINEAR
        reg = cv2.warpAffine(img, m, (region, region), flags=interp,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        if compress:
            reg = cv2.imencode(".png", reg, [cv2.IMWRITE_PNG_COMPRESSION, 1])[1].tobytes()
        others = [C.apply(m, store.frames[j].xy) for j in by_picture[key] if j != i]
        out.append(_Region(reg, C.apply(m, f.xy), m, length, i, others))
    return out


def _region_img(reg: _Region) -> np.ndarray:
    if isinstance(reg.img, bytes):
        import cv2

        return cv2.imdecode(np.frombuffer(reg.img, np.uint8), cv2.IMREAD_GRAYSCALE)
    return reg.img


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
            rotate: bool, body_lengths: float = C.BODY_LENGTHS, size: int = C.CROP,
            condition: tuple[int, int] | None | bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One training (or held-out) crop. ``condition``: False for the picture alone, else the length points'
    indices (or None) and the crop gains this animal's and the others' ellipses, drawn with the tracker's noise."""
    length_r = size / body_lengths  # animal length in region pixels
    region = REGION_SHARE * size
    centre = np.array([region / 2, region / 2]) + rng.uniform(-1, 1, 2) * C.CENTRE_JITTER * length_r
    angle = rng.uniform(-180, 180) if (augment and rotate) else 0.0
    zoom = rng.uniform(0.8, 1.25) if augment else 1.0
    flip = bool(augment and rng.random() < 0.5)  # a mirrored mouse is a mouse, twins swapped
    m = C.crop_matrix(centre, length_r, angle, zoom, flip, body_lengths, size)
    crop = C.cut(_region_img(reg), m, size)
    kp = C.apply(m, reg.kp)
    if flip:
        kp = kp[perm]
    if augment:
        crop = np.clip(crop.astype(np.float32) * rng.uniform(0.7, 1.3) + rng.uniform(-30, 30),
                       0, 255).astype(np.uint8)
    if condition is not False:
        li = condition if isinstance(condition, tuple) else None
        own = C.ellipse_from_points(reg.kp, li, length_r, rng)
        others = [e for e in (C.ellipse_from_points(o, li, length_r, rng) for o in reg.others) if e is not None]
        if augment and rng.random() < 0.05:  # the tracker gave no body for this animal
            own = None
        if augment and rng.random() < 0.10:  # nor for the others
            others = []
        crop = np.concatenate([crop[None], C.condition_channels(m, own, others, size)], 0)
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
    if len(train_idx) + len(held_idx) < st.min_frames:
        raise ValueError(f"only {len(train_idx) + len(held_idx)} frames have at least two labelled points; "
                         f"label at least {st.min_frames} to train a first model")
    compress = st.compress if st.compress is not None else len(train_idx) > 3000
    regions = _regions(store, train_idx, lengths, st.length_from, compress, st.body_lengths, st.crop_size)
    dev = _device(st.device)
    arch = {"widen": st.widen, "deepen": st.deepen}
    init_note = None
    if st.init_from:
        saved = torch.load(st.init_from, map_location="cpu", weights_only=True)
        arch = dict(saved["architecture"])
    arch.pop("in_ch", None)
    if st.condition:
        arch["in_ch"] = 1 + len(C.CONDITION_CHANNELS)
    cond: tuple[int, int] | None | bool = (_length_index(sk) if st.condition else False)
    model = PoseNet(k=len(sk.points), **arch)
    if st.init_from:
        init_note = load_matching(model, saved, sk.points)
    model = model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=st.learning_rate, weight_decay=1e-4)
    if st.warmup > 0:
        sched = torch.optim.lr_scheduler.SequentialLR(opt, [
            torch.optim.lr_scheduler.LinearLR(opt, 0.01, 1.0, st.warmup),
            torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, st.steps - st.warmup))], [st.warmup])
    else:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=st.steps)

    def make_one(j: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        c, kp, _ = _sample(regions[j], np.random.default_rng(seed), True, perm, st.rotate, st.body_lengths,
                           st.crop_size, cond)
        h, w = C.gaussian_targets(kp, cells=st.crop_size // C.STRIDE)
        return c, h, w

    def make_batch(step: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pick = rng.integers(0, len(regions), st.batch)
        seeds = rng.integers(0, 2**31, st.batch)
        if pool is not None:
            got = list(pool.map(make_one, pick, seeds))
        else:
            got = [make_one(int(j), int(s)) for j, s in zip(pick, seeds, strict=True)]
        return tuple(np.stack(a) for a in zip(*got, strict=True))  # type: ignore[return-value]

    from concurrent.futures import ThreadPoolExecutor

    pool = ThreadPoolExecutor(st.threads) if st.threads > 0 else None
    ahead = ThreadPoolExecutor(1) if pool is not None else None  # the next batch is cut while this one trains
    t0 = time.perf_counter()
    model.train()
    last_loss = math.nan
    steps_done = 0
    pending = ahead.submit(make_batch, 0) if ahead else None
    for step in range(st.steps):
        if should_stop and should_stop():
            break
        if pending is not None:
            xs, hms, ws = pending.result()
            pending = ahead.submit(make_batch, step + 1) if step + 1 < st.steps else None
        else:
            xs, hms, ws = make_batch(step)
        x = torch.from_numpy(xs[:, None] if xs.ndim == 3 else xs).float().to(dev)
        y = torch.from_numpy(hms).to(dev)
        w = torch.from_numpy(ws).to(dev)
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
    if pool is not None:
        pool.shutdown()
        ahead.shutdown(cancel_futures=True)
    regions.clear()  # free the pictures before the held-out ones are cut
    model.eval()

    held = evaluate_held_out(model, store, held_idx, lengths, st.seed, st.length_from, st.body_lengths,
                             st.crop_size, cond)
    model.cpu()
    onnx_path = out_dir / f"{name}.onnx"
    export_onnx(model, onnx_path, st.crop_size, arch.get("in_ch", 1))
    torch.save({"state_dict": model.state_dict(), "points": list(sk.points), "architecture": arch},
               out_dir / f"{name}.pt")  # for fine-tuning from this model (not needed to run it)
    card = {
        "format": MODEL_FORMAT, "version": 1, "skeleton": sk.to_json(),
        "crop": {"size": st.crop_size, "body_lengths": st.body_lengths, "stride": C.STRIDE},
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
            "parameters": n_params(model), "architecture": arch, "length_from": st.length_from,
            "warmup": st.warmup, "init_from": init_note,
        },
        "held_out_error": held,
    }
    if st.condition:
        card["input"] = {"channels": ["picture", *C.CONDITION_CHANNELS], "condition": "ellipses"}
    try:
        from vole import __version__ as vv
    except ImportError:  # pragma: no cover
        vv = "unknown"
    card["vole_version"] = vv
    card_path = out_dir / f"{name}.json"
    card_path.write_text(json.dumps(card, indent=1), encoding="utf-8")
    return TrainResult(onnx_path, card_path, card, model)


def load_matching(model, saved: dict, points: list[str]) -> dict:  # noqa: ANN001
    """Give ``model`` a trained model's weights: everything but the last layer as it is, and the last layer's
    row of each point whose name the trained model has (the others start fresh), as SuperAnimal's fine-tuning
    matches keypoints. Returns what was carried over."""
    import torch

    state = dict(saved["state_dict"])
    w, b = state.pop("out.weight"), state.pop("out.bias")
    stem = "backbone.stem.0.conv.weight"
    if stem in state and tuple(state[stem].shape) != tuple(model.state_dict()[stem].shape):
        # a picture-only model starting a conditioned one: the picture channel's weights kept, the condition
        # channels' start at zero, so the new model begins exactly where the old one was
        old = state.pop(stem)
        new = torch.zeros_like(model.state_dict()[stem])
        n = min(old.shape[1], new.shape[1])
        new[:, :n] = old[:, :n]
        state[stem] = new
    model.load_state_dict(state, strict=False)
    src = list(saved["points"])
    kept = []
    with torch.no_grad():
        for k, p in enumerate(points):
            if p in src:
                model.out.weight[k] = w[src.index(p)]
                model.out.bias[k] = b[src.index(p)]
                kept.append(p)
    return {"points_carried": kept, "points_new": [p for p in points if p not in kept],
            "architecture": saved["architecture"]}


def evaluate_held_out(model, store: LabelStore, idx: list[int], lengths: dict[str, float],  # noqa: ANN001
                      seed: int, length_from: str = "group", body_lengths: float = C.BODY_LENGTHS,
                      size: int = C.CROP, condition: tuple[int, int] | None | bool = False) -> dict:
    """Error on frames the model never saw. The crop centre is moved as in training (an
    imperfect tracker), with a fixed seed."""
    import torch

    if not idx:
        return {"n_frames": 0, "note": "too few frames to hold any out"}
    sk = store.skeleton
    regs = _regions(store, idx, lengths, length_from, compress=len(idx) > 3000, body_lengths=body_lengths,
                    size=size)
    rng = np.random.default_rng(seed + 12345)
    crops, ms = [], []
    for r in regs:
        c, _, m = _sample(r, rng, False, sk.flip_permutation(), False, body_lengths, size, condition)
        crops.append(c)
        ms.append(m)
    dev = next(model.parameters()).device
    hms = []
    with torch.no_grad():
        for a in range(0, len(crops), 64):
            xs = np.stack(crops[a:a + 64])
            x = torch.from_numpy(xs[:, None] if xs.ndim == 3 else xs).float().to(dev)
            hms.append(model(x).float().cpu().numpy())
    pc, _ = C.decode(np.concatenate(hms))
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


def export_onnx(model, path: Path, size: int = C.CROP, channels: int = 1) -> None:  # noqa: ANN001
    import torch

    dummy = torch.zeros(1, channels, size, size)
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

