"""A pose model conditioned on where this animal and the others are (docs/PARITY.md section 12, P5)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from vole.pose import crops as C
from vole.pose.labels import PRESETS, LabelledFrame, LabelStore
from vole.tracks.model import BODY_CENTRE, NOSE, TAIL_BASE, FrameState, Tracks


def _two_mice(rng: np.random.Generator, size: int = 240) -> tuple[np.ndarray, list[np.ndarray]]:
    img = np.full((size, size), 60, np.uint8)
    out = []
    for c in (rng.uniform(70, 110, 2), rng.uniform(130, 170, 2)):
        a = rng.uniform(0, 2 * np.pi)
        d = np.array([np.cos(a), np.sin(a)])
        side = np.array([-d[1], d[0]])
        cv2.ellipse(img, (int(c[0]), int(c[1])), (27, 12), np.degrees(a), 0, 360, 200, -1)
        out.append(np.array([c + 25 * d, c + 12 * d + 9 * side, c + 12 * d - 9 * side, c - 25 * d], np.float32))
    return img, out


def test_ellipses_land_where_the_animals_are() -> None:
    m = C.crop_matrix(np.array([100.0, 100.0]), 50.0)  # 2.56 crop px per image px
    own = C.ellipse_from_track(np.array([100.0, 100.0]), 0.0, 50.0, 24.0)
    other = C.ellipse_from_track(np.array([150.0, 100.0]), np.pi / 2, 50.0, 24.0)
    ch = C.condition_channels(m, own, [other])
    assert ch.shape == (2, 256, 256) and ch.dtype == np.uint8
    assert ch[0, 128, 128] == 255 and ch[1, 128, 128] == 0
    assert ch[0, 128, 128 + 60] == 255 and ch[0, 128 + 40, 128] == 0  # long along x, narrow along y
    assert ch[1, 128, 250] == 255 and ch[1, 128, 160] == 0  # the other: centre at the crop edge, across
    # mirrored crops mirror the ellipses
    mf = C.crop_matrix(np.array([100.0, 100.0]), 50.0, angle_deg=30, flip=True)
    chf = C.condition_channels(mf, own, [])
    assert chf[0].sum() == pytest.approx(ch[0].sum(), rel=0.03)
    # from labelled points: centred between nose and tail base, the tracker's proportions
    xy = np.array([[125.0, 100], [np.nan, np.nan], [np.nan, np.nan], [75.0, 100]])
    e = C.ellipse_from_points(xy, (0, 3), 50.0)
    assert np.allclose(e[:2], [100, 100]) and e[2] == pytest.approx(0.5 * 0.97 * 50) and abs(e[4]) < 1e-9
    assert C.ellipse_from_points(np.full((4, 2), np.nan), (0, 3), 50.0) is None


def test_conditioned_model_trains_and_runs_on_two_animals(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("onnx")
    from vole.pose.run import PoseModel, run_pose
    from vole.pose.train import TrainSettings, _regions, _sample, group_lengths, train_model

    rng = np.random.default_rng(5)
    frames = []
    for j in range(12):
        img, mice = _two_mice(rng)
        p = tmp_path / "rec" / f"{j}.png"
        p.parent.mkdir(exist_ok=True)
        cv2.imwrite(str(p), img)
        frames += [LabelledFrame(kp, image=str(p), animal=f"m{k}") for k, kp in enumerate(mice)]
    st = LabelStore(PRESETS["mouse_4"], frames)
    reg = _regions(st, [0], group_lengths(st))[0]
    assert len(reg.others) == 1  # the other mouse of the same picture
    crop, kp, m = _sample(reg, np.random.default_rng(0), False, [0, 2, 1, 3], False, condition=(0, 3))
    assert crop.shape == (3, 256, 256)
    own_mid = C.apply(m, ((reg.kp[0] + reg.kp[3]) / 2)[None])[0].astype(int)
    assert crop[1, own_mid[1], own_mid[0]] == 255  # this animal's body where its labels are
    assert crop[2].max() == 255  # the other's body is in the crop too

    plain = train_model(st, tmp_path / "a", "plain", TrainSettings(steps=1, batch=2, device="cpu"))
    r = train_model(st, tmp_path / "b", "cond", TrainSettings(steps=2, batch=2, device="cpu", condition=True,
                                                              init_from=str(tmp_path / "a" / "plain.pt")))
    assert r.card["input"]["condition"] == "ellipses" and len(r.card["input"]["channels"]) == 3
    # started from the picture-only model: its picture weights, zero for the new channels (before training)
    import torch

    w0 = plain.model.state_dict()["backbone.stem.0.conv.weight"]
    assert r.model.state_dict()["backbone.stem.0.conv.weight"].shape[1] == 3 and w0.shape[1] == 1
    model = PoseModel.load(r.onnx_path, threads=1, gpu=False)
    assert model.conditioned
    img = cv2.imread(frames[0].image, 0)
    pts, sc = model.predict_image(img, np.array([90.0, 90.0]), 50.0,
                                  own=C.ellipse_from_track(np.array([90.0, 90.0]), 0.0, 50, 24), others=[])
    assert pts.shape == (4, 2) and np.isfinite(pts).all()
    pts2, _ = model.predict_image(img, np.array([90.0, 90.0]), 50.0)  # no bodies given: empty channels
    assert pts2.shape == (4, 2)
    assert torch is not None

    # through run_pose on a two-animal video: each crop gets its own and the other's ellipse
    from fractions import Fraction

    import av

    from vole.video.index import load_or_build_index

    v = tmp_path / "v.mp4"
    with av.open(str(v), "w") as out:
        s = out.add_stream("mpeg4", rate=25)
        s.width, s.height, s.pix_fmt = 240, 240, "yuv420p"
        s.time_base = Fraction(1, 25)
        for i in range(4):
            f = av.VideoFrame.from_ndarray(np.dstack([img] * 3), format="rgb24")
            f.pts = i
            for pkt in s.encode(f):
                out.mux(pkt)
        for pkt in s.encode():
            out.mux(pkt)
    tr = Tracks.empty(load_or_build_index(v).time_s, individuals=("a", "b"))
    for i, kp in enumerate(_two_mice(np.random.default_rng(5))[1]):
        tr.position[:, i, tr.keypoint_index(BODY_CENTRE)] = (kp[0] + kp[3]) / 2
        tr.position[:, i, tr.keypoint_index(NOSE)] = kp[0]
        tr.position[:, i, tr.keypoint_index(TAIL_BASE)] = kp[3]
        tr.length[:, i], tr.width[:, i] = 50.0, 24.0
        tr.orientation[:, i] = np.arctan2(*(kp[0] - kp[3])[::-1])
    tr.state[:] = FrameState.GOOD
    seen: list[np.ndarray] = []
    orig = model.predict_crops
    model.predict_crops = lambda x: (seen.append(x), orig(x))[1]  # type: ignore[method-assign]
    out_tr = run_pose(model, v, tr)
    x = np.concatenate(seen)
    assert x.shape[1:] == (3, 256, 256) and len(x) == 8
    assert (x[:, 1, 128, 128] == 255).all() and (x[:, 2].reshape(8, -1).max(1) == 255).all()
    assert "left_ear" in out_tr.keypoints and out_tr.n_individuals == 2
