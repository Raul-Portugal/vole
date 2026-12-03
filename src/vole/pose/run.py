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
    gpu: object = None  # vole.pose.gpu.TorchPose or DirectMLPose when the model runs on the graphics card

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
            from vole.pose.gpu import from_directml, from_onnx

            torch_model = from_onnx(onnx_path, len(skeleton.points), sess,
                                    architecture=card.get("trained", {}).get("architecture"))
            if torch_model is None:  # no PyTorch for a GPU (the installed program): DirectML on Windows
                torch_model = from_directml(onnx_path, sess)
        return cls(onnx_path, card, skeleton, sess, torch_model)

    @property
    def conditioned(self) -> bool:
        """True when the model also takes where this animal and the others are (P5's ellipses)."""
        return bool(self.card.get("input", {}).get("condition"))

    def predict_crops(self, crops: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(N, S, S)`` uint8 crops (``S`` = ``crop_size``), or ``(N, 3, S, S)`` with the condition channels for a
        conditioned model, to crop coordinates ``(N, K, 2)`` and scores ``(N, K)``."""
        if crops.ndim == 3 and self.conditioned:  # no tracker bodies given: empty condition channels
            crops = np.concatenate([crops[:, None], np.zeros((len(crops), 2, *crops.shape[1:]), crops.dtype)], 1)
        x = (crops[:, None] if crops.ndim == 3 else crops).astype(np.float32)
        hm = None
        if self.gpu is not None:
            try:
                hm = self.gpu.heatmaps(x)
            except Exception:  # noqa: BLE001 - out of memory, a driver error: the processor from here on
                self.gpu = None
        if hm is None:
            hm = self.session.run(None, {"crop": x})[0]
        return C.decode(hm)

    @property
    def body_lengths(self) -> float:
        """Crop side in animal lengths the model was trained with (2 before session 24's wider crops)."""
        return float(self.card.get("crop", {}).get("body_lengths", C.BODY_LENGTHS))

    @property
    def crop_size(self) -> int:
        """Crop side in pixels the model was trained with (256 before session 24's wider crops)."""
        return int(self.card.get("crop", {}).get("size", C.CROP))

    def crop_matrix(self, centre: np.ndarray, animal_length_px: float) -> np.ndarray:
        return C.crop_matrix(centre, animal_length_px, body_lengths=self.body_lengths, size=self.crop_size)

    def cut(self, img: np.ndarray, m: np.ndarray) -> np.ndarray:
        return C.cut(img, m, self.crop_size)

    def predict_image(self, img: np.ndarray, centre: np.ndarray, animal_length_px: float,
                      own: np.ndarray | None = None, others: list[np.ndarray] | None = None
                      ) -> tuple[np.ndarray, np.ndarray]:
        """Points ``(K, 2)`` in image pixels and their scores ``(K,)`` for one grey picture; a conditioned model
        also takes this animal's and the others' ellipses (``crops.ellipse_from_track``)."""
        m = self.crop_matrix(centre, animal_length_px)
        crop = self.crop_input(img, m, own, others or [])
        p, s = self.predict_crops(crop[None])
        return C.apply(C.invert(m), p[0]), s[0]

    def crop_input(self, img: np.ndarray, m: np.ndarray, own: np.ndarray | None, others: list[np.ndarray]
                   ) -> np.ndarray:
        """What the network takes for one animal: the crop, and for a conditioned model the two ellipses."""
        crop = self.cut(img, m)
        if not self.conditioned:
            return crop
        return np.concatenate([crop[None], C.condition_channels(m, own, others, self.crop_size)], 0)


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


ENDS_LINK_WEIGHT = 32.0  # as the tracker's head/tail decision (``tracking.classical.tracker``)
ENDS_TRACKER_WEIGHT = 1.0  # how much the tracker's own decided ends count on each frame
ENDS_MODEL_WEIGHT = 4.0  # how much the model's own answer counts on each frame (times its lower score of the two)


def ends_in_order(time_s: np.ndarray, nose: np.ndarray, tail: np.ndarray, tracker_nose: np.ndarray,
                  tracker_tail: np.ndarray, animal_length_px: float,
                  scores: np.ndarray | None = None) -> np.ndarray:
    """Frames on which a pose model's nose and tail base should be exchanged: decided over the whole video at once,
    from the ends staying where they were between neighbouring frames (strong) and agreeing with the tracker's
    decided head and tail on each frame (weak), against the model's own answer on each frame (stronger than the
    tracker's, weighted by the model's lower score of the two ends: ``scores`` (frames, 2)). The model sees one frame
    at a time and now and then gives the two ends the wrong way round for a frame or two; those are put right. A
    long stretch where the model and the tracker disagree keeps the model's ends (the tracker is wrong more often:
    review of 2026-11-24 found the tracker's mistakes copied onto a correct model). Only frames with both ends are
    decided."""
    from vole.tracking.classical.tracker import HEAD_POINT_SCALE, end_link

    ok = np.flatnonzero(np.isfinite(nose).all(1) & np.isfinite(tail).all(1))
    flip = np.zeros(len(time_s), bool)
    if len(ok) < 2:
        return flip
    scale = HEAD_POINT_SCALE * animal_length_px
    unary = np.zeros(len(ok))
    have = np.isfinite(tracker_nose[ok]).all(1) & np.isfinite(tracker_tail[ok]).all(1)
    for a in np.flatnonzero(have):
        i = ok[a]
        unary[a] = ENDS_TRACKER_WEIGHT * end_link(tracker_nose[i], tracker_tail[i], nose[i], tail[i], scale)
    own = np.ones(len(ok)) if scores is None else np.nan_to_num(np.nanmin(scores[ok], axis=1), nan=0.0)
    unary += ENDS_MODEL_WEIGHT * np.clip(own, 0.0, 1.0)
    link = np.zeros(len(ok))
    for a in range(1, len(ok)):
        if time_s[ok[a]] - time_s[ok[a - 1]] < 0.5:
            link[a] = ENDS_LINK_WEIGHT * end_link(nose[ok[a - 1]], tail[ok[a - 1]], nose[ok[a]], tail[ok[a]], scale)
    cost = np.zeros((len(ok), 2))
    back = np.zeros((len(ok), 2), np.int8)
    sign = np.array([1.0, -1.0])
    cost[0] = [-unary[0], unary[0]]
    for a in range(1, len(ok)):
        for s in (0, 1):
            trans = cost[a - 1] - link[a] * sign * sign[s]
            back[a, s] = int(np.argmin(trans))
            cost[a, s] = trans[back[a, s]] - sign[s] * unary[a]
    s = int(np.argmin(cost[-1]))
    for a in range(len(ok) - 1, -1, -1):
        flip[ok[a]] = bool(s)
        s = int(back[a, s])
    return flip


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

    def body(t: int, i: int) -> np.ndarray | None:  # the tracker's ellipse of animal i, for a conditioned model
        if not (tracks.found(i)[t] and np.isfinite(centre[t, i]).all()):
            return None
        ln = float(tracks.length[t, i]) if np.isfinite(tracks.length[t, i]) else lengths[i]
        wd = float(tracks.width[t, i]) if np.isfinite(tracks.width[t, i]) else 0.49 * lengths[i]
        hd = float(tracks.orientation[t, i]) if np.isfinite(tracks.orientation[t, i]) else 0.0
        return C.ellipse_from_track(centre[t, i], hd, ln, wd)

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
                m = model.crop_matrix(centre[t, i], lengths[i])
                if model.conditioned:
                    others = [e for j in range(n_i) if j != i and (e := body(t, j)) is not None]
                    pending.append((t, i, model.crop_input(img, m, body(t, i), others), m))
                else:
                    pending.append((t, i, model.cut(img, m), m))
            if len(pending) >= batch:
                flush()
            done += 1
            if progress and done % 100 == 0:
                progress(done, len(wanted))
        flush()

    sure = np.isfinite(scs) & (scs >= min_score)
    pts[~sure] = np.nan
    scs[~sure] = np.nan
    exchanged = 0
    if NOSE in std and TAIL_BASE in std:  # the model's two ends kept the right way round from frame to frame
        kn, kt = sk.points.index(std[NOSE]), sk.points.index(std[TAIL_BASE])
        tn, tt = tracks.keypoint_index(NOSE), tracks.keypoint_index(TAIL_BASE)
        for i in range(n_i):
            flip = ends_in_order(tracks.time_s, pts[:, i, kn], pts[:, i, kt], tracks.position[:, i, tn],
                                 tracks.position[:, i, tt], lengths[i], scores=scs[:, i, [kn, kt]])
            if flip.any():
                pts[flip, i, kn], pts[flip, i, kt] = pts[flip, i, kt].copy(), pts[flip, i, kn].copy()
                scs[flip, i, kn], scs[flip, i, kt] = scs[flip, i, kt].copy(), scs[flip, i, kn].copy()
                exchanged += int(flip.sum())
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
        # a general model trained on every lab has nothing kept aside: the error a model trained the same way
        # measured on labs it never saw
        "measured_error": model.card.get("measured_error"),
        "animal_length_px": lengths, "min_score": min_score,
        "trained_frames": model.card.get("trained", {}).get("frames"),
        "device": model.device,  # where it ran; the graphics card's network was checked against ONNX Runtime's
        "ends_exchanged": exchanged,  # frames whose nose and tail base were exchanged to agree with their neighbours
    }
    out.validate()
    return out
