"""Run a trained pose model over a video (ONNX Runtime and NumPy; on the graphics card through PyTorch when
the training add-on and a GPU are there, after a check that it gives the same answers: ``vole.pose.gpu``).

The fast tracker finds the animal; the model sees a crop around the tracker's body centre whose side
is two animal lengths, and returns every point of its skeleton. The result is the tracker's
``Tracks`` with the model's points added (named as in the model's skeleton) and, where the skeleton
maps them, the standard nose and tail base replaced by the model's. The tracker's body centre is
kept unless the skeleton names its own, because the zone measures were validated on it.

The tracker's own output is never edited: this returns a new ``Tracks``.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from vole.pose import crops as C
from vole.pose.labels import Skeleton
from vole.tracks.model import BODY_CENTRE, NOSE, TAIL_BASE, FrameState, Tracks


@dataclass
class PoseModel:
    path: Path
    card: dict
    skeleton: Skeleton
    session: object  # onnxruntime.InferenceSession
    gpu: object = None  # vole.pose.gpu.TorchPose when the model runs on the graphics card

    @property
    def device(self) -> str:
        return self.gpu.device if self.gpu is not None else "cpu"

    @classmethod
    def load(cls, onnx_path: str | os.PathLike, threads: int = 0, gpu: bool = True) -> PoseModel:
        import onnxruntime as ort

        onnx_path = Path(onnx_path)
        card_path = onnx_path.with_suffix(".json")
        if not card_path.exists():
            raise FileNotFoundError(f"the model card {card_path.name} is missing beside the model")
        card = json.loads(card_path.read_text(encoding="utf-8"))
        if card.get("format") != "vole-pose-model":
            raise ValueError(f"{card_path.name} is not a Vole pose model card")
        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        sess = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
        skeleton = Skeleton.from_json(card["skeleton"])
        torch_model = None
        if gpu:
            from vole.pose.gpu import from_onnx

            torch_model = from_onnx(onnx_path, len(skeleton.points), sess)
        return cls(onnx_path, card, skeleton, sess, torch_model)

    def predict_crops(self, crops: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(N, 256, 256)`` uint8 crops to crop coordinates ``(N, K, 2)`` and scores ``(N, K)``."""
        x = crops[:, None].astype(np.float32)
        hm = None
        if self.gpu is not None:
            try:
                hm = self.gpu.heatmaps(x)
            except Exception:  # noqa: BLE001 - out of memory, a driver error: the processor from here on
                self.gpu = None
        if hm is None:
            hm = self.session.run(None, {"crop": x})[0]
        return C.decode(hm)

    def predict_image(self, img: np.ndarray, centre: np.ndarray, animal_length_px: float
                      ) -> tuple[np.ndarray, np.ndarray]:
        """Points ``(K, 2)`` in image pixels and their scores ``(K,)`` for one grey picture."""
        m = C.crop_matrix(centre, animal_length_px)
        p, s = self.predict_crops(C.cut(img, m)[None])
        return C.apply(C.invert(m), p[0]), s[0]


def animal_length_from_tracks(tracks: Tracks, individual: int = 0) -> float:
    """Nose-to-tail-base length the fast tracker saw (median over found frames), in pixels."""
    n, t = tracks.point(NOSE, individual), tracks.point(TAIL_BASE, individual)
    d = np.hypot(*(n - t).T)
    d = d[np.isfinite(d)]
    if d.size:
        return float(np.median(d))
    lg = tracks.length[:, individual]
    lg = lg[np.isfinite(lg)]
    if lg.size:
        return float(np.median(lg))
    raise ValueError("the fast tracker found the animal too rarely to tell its length, so the pose model has "
                     "nothing to look at: check the arena and the animal's look and size on the Check step")


def run_pose(
    model: PoseModel,
    video_path: str | os.PathLike,
    tracks: Tracks,
    *,
    animal_length_px: float | None = None,
    min_score: float = 0.2,
    batch: int | None = None,
    progress: Callable[[int, int], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> Tracks:
    """The model's points on every frame where the tracker found the animal.

    ``min_score``: points whose heatmap peak is lower are left missing (the model is not sure).
    """
    from vole.video.reader import VideoReader

    if batch is None:  # the graphics card works best on larger batches
        batch = 64 if model.device != "cpu" else 16
    sk = model.skeleton
    n_t, n_i = tracks.n_frames, tracks.n_individuals
    lengths = [animal_length_px or animal_length_from_tracks(tracks, i) for i in range(n_i)]
    # new keypoint list: the tracker's, then the model's points not already present
    std = dict(sk.standard)
    names = list(tracks.keypoints)
    # the model's own name for each of its points in the result: the tracker's nose and tail base are
    # replaced by the model's; any other clash (its body centre) is kept beside the tracker's as "pose_..."
    out_name = {p: (p if p not in names or p in (NOSE, TAIL_BASE) else f"pose_{p}") for p in sk.points}
    names += [out_name[p] for p in sk.points if out_name[p] not in names]
    out = Tracks(
        time_s=tracks.time_s.copy(), frame=tracks.frame.copy(), individuals=list(tracks.individuals),
        keypoints=names,
        position=np.full((n_t, n_i, len(names), 2), np.nan, np.float32),
        confidence=np.full((n_t, n_i, len(names)), np.nan, np.float32),
        state=tracks.state.copy(), frame_confidence=tracks.frame_confidence.copy(),
        area=tracks.area.copy(), orientation=tracks.orientation.copy(), length=tracks.length.copy(),
        width=tracks.width.copy(), outlines=tracks.outlines, layers=dict(tracks.layers),
        attrs=dict(tracks.attrs), signals={k: v.copy() for k, v in tracks.signals.items()},
    )
    k0 = len(tracks.keypoints)
    out.position[:, :, :k0] = tracks.position
    out.confidence[:, :, :k0] = tracks.confidence

    centre = tracks.position[:, :, tracks.keypoint_index(BODY_CENTRE)]
    todo = [(t, i) for t in range(n_t) for i in range(n_i)
            if tracks.found(i)[t] and np.isfinite(centre[t, i]).all()]
    pts = np.full((n_t, n_i, len(sk.points), 2), np.nan, np.float32)
    scs = np.full((n_t, n_i, len(sk.points)), np.nan, np.float32)
    by_frame: dict[int, list[int]] = {}
    for t, i in todo:
        by_frame.setdefault(int(tracks.frame[t]), []).append(t * n_i + i)
    frame_to_t = {int(f): t for t, f in enumerate(tracks.frame)}
    pending: list[tuple[int, int, np.ndarray, np.ndarray]] = []

    def flush() -> None:
        if not pending:
            return
        p, s = model.predict_crops(np.stack([c for *_, c, _ in pending]))
        for (t, i, _, m), pp, ss in zip(pending, p, s, strict=True):
            pts[t, i] = C.apply(C.invert(m), pp)
            scs[t, i] = ss
        pending.clear()

    done = 0
    with VideoReader(video_path) as reader:
        wanted = sorted(by_frame)
        for fno, img in reader.frames(wanted[0], wanted[-1] + 1) if wanted else ():
            if should_stop and should_stop():
                break
            if fno not in by_frame:
                continue
            t = frame_to_t[fno]
            for ti in by_frame[fno]:
                i = ti % n_i
                m = C.crop_matrix(centre[t, i], lengths[i])
                pending.append((t, i, C.cut(img, m), m))
            if len(pending) >= batch:
                flush()
            done += 1
            if progress and done % 100 == 0:
                progress(done, len(wanted))
        flush()

    sure = np.isfinite(scs) & (scs >= min_score)
    pts[~sure] = np.nan
    scs[~sure] = np.nan
    for k, p in enumerate(sk.points):
        targets = [names.index(out_name[p])]
        for vole_name, theirs in std.items():
            if theirs == p and vole_name in names and vole_name != BODY_CENTRE:
                targets.append(names.index(vole_name))
        for kk in targets:
            if kk < k0 and names[kk] in (NOSE, TAIL_BASE):
                have = np.isfinite(pts[:, :, k, 0])
                out.position[:, :, kk][have] = pts[:, :, k][have]
                out.confidence[:, :, kk][have] = scs[:, :, k][have]
            elif kk >= k0:
                out.position[:, :, kk] = pts[:, :, k]
                out.confidence[:, :, kk] = scs[:, :, k]
    # heading from the model's tail base to nose where it has both
    if NOSE in std and TAIL_BASE in std:
        nn_, tt = pts[:, :, sk.points.index(std[NOSE])], pts[:, :, sk.points.index(std[TAIL_BASE])]
        d = nn_ - tt
        ok = np.isfinite(d).all(-1)
        out.orientation[ok] = np.arctan2(d[..., 1], d[..., 0])[ok]
    out.position[out.state == FrameState.NOT_FOUND] = np.nan
    found = tracks.found(0)
    nose_k = sk.points.index(std[NOSE]) if NOSE in std else None
    nose_share = (float(np.isfinite(pts[found, 0, nose_k, 0]).mean()) if nose_k is not None and found.any()
                  else None)
    out.attrs["pose_model"] = {
        "file": model.path.name, "skeleton": sk.name, "points": sk.points,
        # where the model was not sure of the nose (or tail base), the tracker's own stays
        "nose_from_model_share": nose_share,
        "held_out_same_recordings": bool(model.card.get("trained", {}).get("held_out_same_recordings")),
        "held_out_error": model.card.get("held_out_error", {}).get("all"),
        "animal_length_px": lengths, "min_score": min_score,
        "trained_frames": model.card.get("trained", {}).get("frames"),
        "device": model.device,  # where it ran; the graphics card's network was checked against ONNX Runtime's
    }
    out.validate()
    return out
