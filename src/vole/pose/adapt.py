"""Adapting a pose model to the user's own videos without labels ("adapt to this video", docs/PARITY.md P4).

The model guesses the points on frames spread over the analysed videos, twice each (the plain crop, and the crop
turned half a circle and mirrored, left and right points swapped back). A point is kept as a label where the plain
guess's heatmap peak is at least ``PEAK`` and the two guesses agree within ``SPREAD`` animal lengths; a frame is
kept when its nose and tail base are. The model is then trained further on those frames, starting from its own
weights (the ``.pt`` beside the ``.onnx``).

Measured on labs the starting model never saw (``eval/tools/parity/adapt.py``, ``eval/results/parity/adapt_*.json``):
the nose, ears and tail base reach what ten hand-labelled frames give (mean error Labouesse 3.41 to 3.29 px,
Parenting 8.33 to 7.18; ten labels 3.31 and 7.06), with 3,000 steps (about 3 minutes on a laptop graphics card).
It does not learn a lab's own placement of the body points: for that, label frames.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from vole.tracks import BODY_CENTRE, Tracks

PEAK = 0.5
SPREAD = 0.05  # in animal lengths
FRAMES = 400  # animal-frames to guess on, over all videos
STEPS = 3000
MIN_KEPT = 50  # fewer frames kept: the model is too unsure on these videos to teach itself


def weights_path(onnx_path: str | Path) -> Path | None:
    """The model's PyTorch weights (the ``.pt`` beside the ``.onnx``), needed to train it further."""
    p = Path(onnx_path).with_suffix(".pt")
    return p if p.is_file() else None


def cannot_adapt(onnx_path: str | Path | None, device: str | None = None) -> str:
    """Why this model cannot be adapted here, in words; empty when it can. ``device``: the graphics card
    PyTorch can use (``vole.pose.gpu.device_name``), when already found out; else it is found out here
    (which loads PyTorch)."""
    if not onnx_path or weights_path(onnx_path) is None:
        return "This model cannot be adapted: its training weights (.pt file) are not beside it."
    if device is None:
        try:
            import torch  # noqa: F401
        except ImportError:
            return "Adapting needs the training add-on (PyTorch), which is not installed."
        from vole.pose.gpu import device_name

        device = device_name()
    if not device:
        return ("Adapting needs the training add-on and a graphics card it can use; on the processor alone it "
                "would take hours.")
    return ""


def frames_to_guess(tracks: Tracks, n: int) -> list[tuple[int, int]]:
    """Up to ``n`` (row, animal) pairs spread evenly over the frames where each animal was found."""
    out: list[tuple[int, int]] = []
    centre = tracks.position[:, :, tracks.keypoint_index(BODY_CENTRE)]
    per = max(1, n // max(1, tracks.n_individuals))
    for i in range(tracks.n_individuals):
        rows = np.flatnonzero(tracks.found(i) & np.isfinite(centre[:, i]).all(axis=1))
        if len(rows) == 0:
            continue
        pick = rows[np.unique(np.linspace(0, len(rows) - 1, min(per, len(rows))).round().astype(int))]
        out += [(int(r), i) for r in pick]
    return sorted(out)


def pseudo_labels(model, videos: list[tuple[str, Tracks]], n_frames: int = FRAMES, peak: float = PEAK,  # noqa: ANN001
                  spread: float = SPREAD, should_stop=None) -> tuple[list, int]:  # noqa: ANN001
    """The frames the model is sure of, as ``LabelledFrame`` (points not kept are NaN), and how many were guessed.

    ``videos``: (video path, its tracks) pairs; the tracks place each crop (body centre, the animal's length).
    """
    from vole.pose import crops as C
    from vole.pose.labels import LabelledFrame
    from vole.pose.run import animal_length_from_tracks
    from vole.video.reader import VideoReader

    pts = list(model.skeleton.points)
    ni, ti = pts.index("nose"), pts.index("tail_base")
    perm = np.asarray(model.skeleton.flip_permutation())
    per_video = max(10, math.ceil(n_frames / max(1, len(videos))))
    frames, guessed = [], 0
    for video, tracks in videos:
        todo = frames_to_guess(tracks, per_video)
        if not todo:
            continue
        lengths = [animal_length_from_tracks(tracks, i) for i in range(tracks.n_individuals)]
        centre = tracks.position[:, :, tracks.keypoint_index(BODY_CENTRE)]
        with VideoReader(video) as reader:
            for row, i in todo:
                if should_stop is not None and should_stop():
                    return frames, guessed
                length = lengths[i]
                if not (length and np.isfinite(length)):
                    continue
                fno = int(tracks.frame[row])
                img = reader.read(fno)
                mats = [C.crop_matrix(centre[row, i], length, a, 1.0, f, model.body_lengths, model.crop_size)
                        for a, f in ((0, False), (180, True))]
                p, s = model.predict_crops(np.stack([C.cut(img, m, model.crop_size) for m in mats]))
                g0 = C.apply(C.invert(mats[0]), p[0])
                g1 = C.apply(C.invert(mats[1]), p[1])[perm]
                guessed += 1
                ok = (s[0] >= peak) & (np.linalg.norm(g0 - g1, axis=-1) / 2 / length <= spread)
                if not (ok[ni] and ok[ti]):
                    continue
                xy = np.where(ok[:, None], g0, np.nan).astype(np.float32)
                frames.append(LabelledFrame(xy, video=str(video), frame=fno, group=Path(video).stem,
                                            animal=tracks.individuals[i] if tracks.n_individuals > 1 else ""))
    return frames, guessed


def adapt_model(onnx_path: str | Path, videos: list[tuple[str, Tracks]], out_dir: str | Path, name: str,
                steps: int = STEPS, n_frames: int = FRAMES, progress=None, should_stop=None,  # noqa: ANN001
                device: str = "auto") -> tuple[Path, dict]:
    """Adapt the model to these videos; returns the new model's ``.onnx`` and its card. Raises ``ValueError``
    in words when too few frames are sure enough to learn from."""
    from vole.pose.labels import LabelStore, Skeleton
    from vole.pose.run import PoseModel
    from vole.pose.train import TrainSettings, train_model

    onnx_path = Path(onnx_path)
    pt = weights_path(onnx_path)
    if pt is None:
        raise ValueError("this model's training weights (.pt file) are not beside it")
    model = PoseModel.load(onnx_path, gpu=device != "cpu")
    frames, guessed = pseudo_labels(model, videos, n_frames, should_stop=should_stop)
    if should_stop is not None and should_stop():
        raise ValueError("stopped before training")
    if len(frames) < MIN_KEPT:
        raise ValueError(f"the model was sure of the nose and the tail base on only {len(frames)} of {guessed} "
                         "frames, too few to learn from; label frames of these videos instead")
    store = LabelStore(Skeleton.from_json(model.card["skeleton"]), frames)
    st = TrainSettings(steps=steps, batch=16, held_out_groups=[], init_from=str(pt), min_frames=1, warmup=0,
                       learning_rate=1e-3, device=device, body_lengths=model.body_lengths,
                       crop_size=model.crop_size)
    r = train_model(store, out_dir, name, st, progress=progress, should_stop=should_stop)
    card = dict(r.card)
    # what it started from and was taught with, so the card says what the new model is (the starting model's
    # data and its licence carry over; its measured error does not: this is another model)
    for k in ("sources", "data_licence", "data_credit"):
        if k in model.card:
            card[k] = model.card[k]
    card["name"] = f"{model.card.get('name', onnx_path.stem)}, adapted to these videos"
    card["adapted"] = {"from": model.card.get("name", onnx_path.stem), "from_file": onnx_path.name,
                       "videos": [Path(v).name for v, _ in videos], "frames_guessed": guessed,
                       "frames_kept": len(frames), "peak": PEAK, "spread_lengths": SPREAD, "steps": steps,
                       "basis": "docs/PARITY.md section 11: the head and tail points reach what ten hand-labelled "
                                "frames give, on two labs; the body points are not learned"}
    Path(r.onnx_path).with_suffix(".json").write_text(json.dumps(card, indent=1), encoding="utf-8")
    return Path(r.onnx_path), card


def adapt_job(request: dict, queue, cancel) -> None:  # noqa: ANN001
    """Worker-process entry point (``Session.adaptation_request``): like ``vole.pose.train.train_job``, sends
    ``("progress", step, total, loss)``, then ``("done", onnx_path, card)`` or ``("failed", message)``."""
    try:
        import torch  # noqa: F401
    except ImportError:
        queue.put(("failed", "Adapting needs the training add-on (PyTorch), which is not installed."))
        return
    try:
        from vole.tracks import load_tracks

        videos = [(v, load_tracks(t)) for v, t in request["videos"]]
        queue.put(("progress", 0, int(request.get("steps", STEPS)), float("nan")))
        onnx, card = adapt_model(request["model"], videos, request["out_dir"], request["name"],
                                 steps=int(request.get("steps", STEPS)),
                                 progress=lambda s, n, loss: queue.put(("progress", s, n, loss)),
                                 should_stop=cancel.is_set)
        queue.put(("done", str(onnx), card))
    except ValueError as exc:
        msg = str(exc)
        queue.put(("failed", f"Not adapted: {msg[0].lower() + msg[1:]}."))
    except Exception as exc:  # noqa: BLE001 - reported to the user
        queue.put(("failed", f"Adapting stopped: {exc}"))
