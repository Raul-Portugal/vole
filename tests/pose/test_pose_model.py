"""Crops, decoding, label files, a tiny training run and running a model over a video."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np
import pytest

from vole.pose import crops as C
from vole.pose.labels import PRESETS, LabelledFrame, LabelStore, Skeleton
from vole.tracks.model import BODY_CENTRE, NOSE, TAIL_BASE, FrameState, Tracks


def test_decode_recovers_a_gaussian_peak() -> None:
    kp = np.array([[100.3, 57.9], [13.0, 250.0]], np.float32)
    hm, w = C.gaussian_targets(kp)
    p, s = C.decode(hm[None])
    assert w.tolist() == [1.0, 1.0]
    assert np.abs(p[0] - kp).max() < 0.05 and s.min() > 0.9


def test_crop_matrix_round_trip() -> None:
    m = C.crop_matrix(np.array([300.0, 200.0]), 100.0, angle_deg=30, zoom=1.1, flip=True)
    pts = np.array([[300.0, 200.0], [350.0, 180.0]])
    back = C.apply(C.invert(m), C.apply(m, pts))
    assert np.allclose(back, pts, atol=1e-3)
    assert np.allclose(C.apply(m, pts[:1]), [[128, 128]], atol=1e-3)
    # an animal of 100 px becomes 128 crop px long (zoom 1)
    m1 = C.crop_matrix(np.array([0.0, 0.0]), 100.0)
    assert np.linalg.norm(C.apply(m1, np.array([[100.0, 0.0]])) - C.apply(m1, np.zeros((1, 2)))) \
        == pytest.approx(128.0)


def test_skeleton_checks_and_flip() -> None:
    sk = PRESETS["mouse_topview_8"]
    perm = sk.flip_permutation()
    assert sk.points[perm[sk.points.index("left_ear")]] == "right_ear"
    with pytest.raises(ValueError):
        Skeleton("bad", ["a"], [("a", "b")])


def test_label_store_round_trip(tmp_path: Path) -> None:
    sk = PRESETS["mouse_4"]
    xy = np.array([[1, 2], [np.nan, np.nan], [3, 4], [5, 6]], np.float32)
    st = LabelStore(sk, [LabelledFrame(xy, video="v.mp4", frame=7),
                         LabelledFrame(xy, image="d/x.png")])
    p = st.save(tmp_path / "labels.json")
    back = LabelStore.load(p)
    assert back.skeleton == sk and back.frames[0].frame == 7 and back.frames[0].group == "v"
    assert back.frames[1].group == "d"
    assert np.isnan(back.frames[0].xy[1]).all() and back.frames[0].xy[3].tolist() == [5, 6]
    with pytest.raises(ValueError):
        LabelledFrame(xy)


def _mouse_picture(rng: np.random.Generator, size: int = 200) -> tuple[np.ndarray, np.ndarray]:
    img = np.full((size, size), 60, np.uint8)
    c = rng.uniform(70, 130, 2)
    a = rng.uniform(0, 2 * np.pi)
    d = np.array([np.cos(a), np.sin(a)])
    nose, tail = c + 25 * d, c - 25 * d
    cv2.ellipse(img, (int(c[0]), int(c[1])), (27, 12), np.degrees(a), 0, 360, 200, -1)
    cv2.circle(img, (int(nose[0]), int(nose[1])), 3, 255, -1)
    ears = c + 12 * d + 9 * np.array([-d[1], d[0]]), c + 12 * d - 9 * np.array([-d[1], d[0]])
    return img, np.array([nose, ears[0], ears[1], tail], np.float32)


def test_tiny_training_run_writes_a_model(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("onnx")
    from vole.pose.run import PoseModel
    from vole.pose.train import TrainSettings, train_model

    rng = np.random.default_rng(1)
    frames = []
    for g in range(2):
        for j in range(10):
            img, kp = _mouse_picture(rng)
            p = tmp_path / f"rec{g}" / f"{j}.png"
            p.parent.mkdir(exist_ok=True)
            cv2.imwrite(str(p), img)
            frames.append(LabelledFrame(kp, image=str(p)))
    st = LabelStore(PRESETS["mouse_4"], frames)
    seen = []
    r = train_model(st, tmp_path / "m", "tiny", TrainSettings(steps=2, batch=2, device="cpu"),
                    progress=lambda s, n, loss: seen.append(s))
    assert r.onnx_path.exists() and r.card["trained"]["steps"] == 2 and seen[-1] == 2
    assert r.card["held_out_error"]["n_frames"] == 2  # a tenth of 20
    assert r.card["trained"]["held_out_same_recordings"] is True
    m = PoseModel.load(r.onnx_path, threads=1)
    pts, sc = m.predict_image(cv2.imread(str(frames[0].image), 0), np.array([100.0, 100.0]), 50)
    assert pts.shape == (4, 2) and sc.shape == (4,)
    assert m.body_lengths == 2.0


def test_a_wider_crop_is_on_the_card_and_used_when_running(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("onnx")
    from vole.pose.run import PoseModel
    from vole.pose.train import TrainSettings, _regions, _sample, group_lengths, train_model

    rng = np.random.default_rng(3)
    frames = []
    for j in range(20):
        img, kp = _mouse_picture(rng)
        p = tmp_path / "rec" / f"{j}.png"
        p.parent.mkdir(exist_ok=True)
        cv2.imwrite(str(p), img)
        frames.append(LabelledFrame(kp, image=str(p)))
    st = LabelStore(PRESETS["mouse_4"], frames)
    # the animal is two thirds as long in a three-length crop as in a two-length one
    lengths = group_lengths(st)
    spans = []
    for bl in (2.0, 3.0):
        reg = _regions(st, [0], lengths, body_lengths=bl)[0]
        _, kp, _ = _sample(reg, np.random.default_rng(0), False, [0, 2, 1, 3], False, bl)
        spans.append(np.linalg.norm(kp[0] - kp[3]))
    assert abs(spans[1] / spans[0] - 2 / 3) < 0.02
    r = train_model(st, tmp_path / "m", "wide", TrainSettings(steps=1, batch=2, device="cpu", body_lengths=3.0))
    assert r.card["crop"]["body_lengths"] == 3.0
    m = PoseModel.load(r.onnx_path, threads=1, gpu=False)
    a = m.crop_matrix(np.array([100.0, 100.0]), 50.0)
    assert abs(abs(np.linalg.det(a[:, :2])) ** 0.5 - 256 / 150) < 1e-4
    # a larger crop keeps the detail: 384 pixels over three lengths is 128 per length, as 256 over two
    r = train_model(st, tmp_path / "m", "wide384",
                    TrainSettings(steps=1, batch=2, device="cpu", body_lengths=3.0, crop_size=384))
    assert r.card["crop"]["size"] == 384
    m = PoseModel.load(r.onnx_path, threads=1, gpu=False)
    assert m.crop_size == 384
    a = m.crop_matrix(np.array([100.0, 100.0]), 50.0)
    assert abs(abs(np.linalg.det(a[:, :2])) ** 0.5 - 384 / 150) < 1e-4
    img, _ = _mouse_picture(rng)
    pts, sc = m.predict_image(img, np.array([100.0, 100.0]), 50.0)
    assert pts.shape == (4, 2) and np.isfinite(pts).all()


def test_training_starts_from_a_trained_model_by_point_name(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("onnx")
    import torch

    from vole.pose.labels import Skeleton
    from vole.pose.train import TrainSettings, train_model

    rng = np.random.default_rng(2)
    frames = []
    for j in range(20):
        img, kp = _mouse_picture(rng)
        p = tmp_path / f"rec{j % 4}" / f"{j}.png"
        p.parent.mkdir(exist_ok=True)
        cv2.imwrite(str(p), img)
        frames.append(LabelledFrame(kp, image=str(p)))
    first = train_model(LabelStore(PRESETS["mouse_4"], frames), tmp_path / "a", "first",
                        TrainSettings(steps=2, batch=2, device="cpu", widen=0.25, deepen=0.33))
    pt = tmp_path / "a" / "first.pt"
    assert pt.exists()
    # a user's skeleton: nose and tail base as before, a new point, no ears
    sk = Skeleton("mine", ["tail_base", "nose", "neck"], [], ("nose", "tail_base"))
    mine = [LabelledFrame(f.xy[[3, 0, 0]], image=f.image) for f in frames]
    second = train_model(LabelStore(sk, mine), tmp_path / "b", "second",
                         TrainSettings(steps=0, batch=2, device="cpu", init_from=str(pt)))
    init = second.card["trained"]["init_from"]
    assert init["points_carried"] == ["tail_base", "nose"] and init["points_new"] == ["neck"]
    assert init["architecture"]["widen"] == 0.25  # the trained model's size, whatever the settings say
    a, b = first.model.state_dict(), second.model.state_dict()
    assert torch.equal(a["out.weight"][3], b["out.weight"][0]) and torch.equal(a["out.weight"][0], b["out.weight"][1])
    assert torch.equal(a["backbone.stem.0.conv.weight"], b["backbone.stem.0.conv.weight"])


class _FakeSession:
    """Answers every crop with a peak at fixed crop coordinates."""

    def __init__(self, crop_pts: np.ndarray) -> None:
        self.hm = C.gaussian_targets(crop_pts)[0]

    def run(self, _names, feeds):  # noqa: ANN001, ANN201
        n = feeds["crop"].shape[0]
        return [np.repeat(self.hm[None], n, 0)]


def _video(path: Path, n: int = 6) -> None:
    with av.open(str(path), "w") as out:
        s = out.add_stream("mpeg4", rate=25)
        s.width, s.height, s.pix_fmt = 320, 240, "yuv420p"
        s.time_base = Fraction(1, 25)
        for i in range(n):
            f = av.VideoFrame.from_ndarray(np.full((240, 320, 3), 90, np.uint8), format="rgb24")
            f.pts = i
            for pkt in s.encode(f):
                out.mux(pkt)
        for pkt in s.encode():
            out.mux(pkt)


def test_run_pose_places_points_back_in_the_image(tmp_path: Path) -> None:
    from vole.pose.run import PoseModel, run_pose
    from vole.video.index import load_or_build_index

    v = tmp_path / "v.mp4"
    _video(v)
    idx = load_or_build_index(v)
    tr = Tracks.empty(idx.time_s)
    tr.position[:, 0, tr.keypoint_index(BODY_CENTRE)] = [160, 120]
    tr.position[:, 0, tr.keypoint_index(NOSE)] = [180, 120]
    tr.position[:, 0, tr.keypoint_index(TAIL_BASE)] = [140, 120]
    tr.state[:] = FrameState.GOOD
    tr.state[2] = FrameState.NOT_FOUND
    tr.position[2] = np.nan
    sk = PRESETS["mouse_4"]
    # crop side = 2 x 40 px, so 1 image px = 3.2 crop px; nose 25 image px right of the centre
    crop_pts = np.array([[128 + 80, 128], [128 + 32, 128 - 16], [128 + 32, 128 + 16],
                         [128 - 80, 128]], np.float32)
    model = PoseModel(tmp_path / "x.onnx", {"held_out_error": {}}, sk, _FakeSession(crop_pts))
    out = run_pose(model, v, tr)
    assert out.keypoints[:3] == tr.keypoints and out.keypoints[3:] == ["left_ear", "right_ear"]
    assert np.allclose(out.point(NOSE)[0], [185, 120], atol=0.1)  # replaced by the model's
    assert np.allclose(out.point("left_ear")[0], [170, 115], atol=0.1)
    assert np.allclose(out.point(BODY_CENTRE)[0], [160, 120])  # the tracker's, kept
    assert np.isnan(out.position[2]).all() and out.state[2, 0] == FrameState.NOT_FOUND
    assert tr.point(NOSE)[0].tolist() == [180, 120]  # the tracker's tracks untouched
    assert out.orientation[0, 0] == pytest.approx(0.0, abs=1e-3)


def test_pipeline_pose_run_records_the_model(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("onnx")
    from vole.pipeline import file_sha256, run_pose_model
    from vole.pose.train import TrainSettings, train_model
    from vole.video.index import load_or_build_index

    rng = np.random.default_rng(2)
    frames = []
    for j in range(20):
        img, kp = _mouse_picture(rng)
        p = tmp_path / "rec" / f"{j}.png"
        p.parent.mkdir(exist_ok=True)
        cv2.imwrite(str(p), img)
        frames.append(LabelledFrame(kp, image=str(p)))
    r = train_model(LabelStore(PRESETS["mouse_4"], frames), tmp_path / "m", "tiny",
                    TrainSettings(steps=1, batch=2, device="cpu"))
    v = tmp_path / "v.mp4"
    _video(v)
    tr = Tracks.empty(load_or_build_index(v).time_s)
    for k, p in ((BODY_CENTRE, [160, 120]), (NOSE, [180, 120]), (TAIL_BASE, [140, 120])):
        tr.position[:, 0, tr.keypoint_index(k)] = p
    tr.state[:] = FrameState.GOOD
    seen = []
    out = run_pose_model(v, tr, r.onnx_path, progress=lambda f: seen.append(f))
    pm = out.attrs["pose_model"]
    assert pm["sha256"] == file_sha256(r.onnx_path) and pm["path"].endswith("tiny.onnx")
    assert pm["skeleton"] == "mouse_4" and "left_ear" in out.keypoints


def test_model_body_centre_kept_beside_the_trackers(tmp_path: Path) -> None:
    from vole.pose.run import PoseModel, run_pose
    from vole.video.index import load_or_build_index

    v = tmp_path / "v.mp4"
    _video(v)
    tr = Tracks.empty(load_or_build_index(v).time_s)
    for k, p in ((BODY_CENTRE, [160, 120]), (NOSE, [180, 120]), (TAIL_BASE, [140, 120])):
        tr.position[:, 0, tr.keypoint_index(k)] = p
    tr.state[:] = FrameState.GOOD
    crop = np.array([[208, 128], [160, 112], [160, 144], [138, 128], [48, 128]], np.float32)
    model = PoseModel(tmp_path / "x.onnx", {}, PRESETS["mouse_5"], _FakeSession(crop))
    out = run_pose(model, v, tr)
    assert "pose_body_centre" in out.keypoints
    assert np.allclose(out.point("pose_body_centre")[0], [163.125, 120], atol=0.1)
    assert np.allclose(out.point(BODY_CENTRE)[0], [160, 120])


def test_general_model_when_built() -> None:
    from vole.pose.general import general_model_path

    p = general_model_path()
    if p is None:
        pytest.skip("the general model was not built here (eval/tools/pose_general.py --install)")
    from vole.pose.general import unseen_lab_words
    from vole.pose.run import PoseModel

    m = PoseModel.load(p)
    # session 24's general model: trained on many labs, some non-commercial, so its card must say so
    assert "CC BY 4.0" in m.card["data_credit"] and "non-commercial use only" in m.card["data_credit"]
    assert "non-commercial" in m.card["data_licence"]
    assert {"nose", "left_ear", "right_ear", "tail_base"} <= set(m.skeleton.points)
    assert m.skeleton.standard["body_centre"] in m.skeleton.points
    assert m.crop_size == 256 and m.body_lengths == 2.0
    # nothing was kept aside, so the error is the one measured on labs a model trained the same way never saw;
    # pixels of different labs' pictures are not comparable, so the bar is a share of the animal's length
    labs = m.card["measured_error"]["labs"]
    assert len(labs) >= 2 and all(v["nose"]["mean_pct_length"] < 8 for v in labs.values())
    assert "never saw" in unseen_lab_words(m.card["measured_error"])


def test_unseen_lab_words() -> None:
    from vole.pose.general import unseen_lab_words

    assert unseen_lab_words(None) == "" and unseen_lab_words({"labs": {}}) == ""
    m = {"labs": {"a": {"nose": {"mean_px": 3.27, "mean_pct_length": 6.2}},
                  "b": {"nose": {"mean_px": 7.3, "mean_pct_length": 5.3}}}}
    assert unseen_lab_words(m) == ("nose error 3.3 and 7.3 px on 2 labs that a model trained the same way never "
                                   "saw (6.2 and 5.3% of the animal's length)")


def test_pose_model_has_its_share_of_the_progress_bar(monkeypatch: pytest.MonkeyPatch) -> None:
    """The bar does not stop at the tracker's last report while the pose model runs, and a stop
    during tracking does not start the pose model."""
    import vole.pipeline as P

    seen: list[float] = []
    ran_pose: list[bool] = []

    def fake_track(video, arena, polarity, length, params, progress, n_animals=1):
        for f in (0.0, 0.5, 0.96):
            progress(f)
        tr = Tracks.empty(np.arange(3) / 30)
        tr.attrs["cancelled"] = len(seen) > 100
        return tr

    def fake_pose(video, tracks, model, progress=None):
        ran_pose.append(True)
        for f in (0.0, 0.5, 1.0):
            progress(f)
        return tracks

    monkeypatch.setattr(P, "track", fake_track)
    monkeypatch.setattr(P, "run_pose_model", fake_pose)
    P._track_then_pose("v.mp4", None, "dark", 9.0, None, seen.append, 1, "m.onnx")
    assert seen == pytest.approx([0.0, 0.25, 0.48, 0.5, 0.75, 1.0])
    assert ran_pose == [True]

    seen.extend([0.0] * 200)  # the fake tracker now says it was stopped
    ran_pose.clear()
    out = P._track_then_pose("v.mp4", None, "dark", 9.0, None, seen.append, 1, "m.onnx")
    assert out.attrs["cancelled"] and ran_pose == []


def test_the_graphics_card_gives_the_processors_answers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Where PyTorch and a GPU are there, the model runs on the GPU only after matching ONNX Runtime; with
    VOLE_DEVICE=cpu it stays on the processor."""
    from vole.pose.general import general_model_path
    from vole.pose.gpu import device_name
    from vole.pose.run import PoseModel

    path = general_model_path()
    if path is None or not device_name():
        pytest.skip("no general model, or no GPU PyTorch can use")
    model = PoseModel.load(path, threads=2)
    assert model.device in ("cuda", "mps")
    crops = (np.random.default_rng(3).random((5, 256, 256)) * 255).astype(np.uint8)
    p_gpu, s_gpu = model.predict_crops(crops)
    cpu = PoseModel.load(path, threads=2, gpu=False)
    p_cpu, s_cpu = cpu.predict_crops(crops)
    assert cpu.device == "cpu"
    assert np.allclose(p_gpu, p_cpu, atol=1e-3) and np.allclose(s_gpu, s_cpu, atol=1e-5)
    monkeypatch.setenv("VOLE_DEVICE", "cpu")
    assert PoseModel.load(path, threads=2).device == "cpu"


def test_a_card_failing_while_running_falls_back_to_the_processor() -> None:
    from vole.pose.general import general_model_path
    from vole.pose.run import PoseModel

    path = general_model_path()
    if path is None:
        pytest.skip("no general model")
    model = PoseModel.load(path, threads=2, gpu=False)

    class Broken:
        device = "cuda"

        def heatmaps(self, x):  # noqa: ANN001, ANN201
            raise RuntimeError("CUDA out of memory")

    crops = np.zeros((2, 256, 256), np.uint8)
    want = model.predict_crops(crops)
    model.gpu = Broken()
    got = model.predict_crops(crops)
    assert model.device == "cpu" and np.allclose(got[0], want[0], equal_nan=True)


def test_points_in_words() -> None:
    """The Run step says which points the general model finds, from its card (it said only "the ears and the tail
    base" while the model found 11 points, owner 2026-12-03)."""
    from vole.pose.general import general_model_path, general_points, points_in_words

    assert points_in_words(["nose", "left_ear", "right_ear", "body_centre", "tail_base"]) == (
        "5 points on each animal: the nose, both ears, the body centre and the tail base")
    assert points_in_words([]) == ""
    if general_model_path() is not None:
        words = points_in_words(general_points())
        assert words.startswith(f"{len(general_points())} points on each animal: the nose")


def test_directml_used_only_when_it_gives_the_processors_answers(monkeypatch: pytest.MonkeyPatch) -> None:
    """ONNX Runtime's DirectML build (the installed program on Windows) runs the model on the graphics card only
    after matching the processor; without it, or with VOLE_DEVICE=cpu, there is nothing to use."""
    import onnxruntime as ort

    from vole.pose import gpu
    from vole.pose.general import general_model_path

    monkeypatch.setenv("VOLE_DEVICE", "cpu")
    assert not gpu.directml_available()
    monkeypatch.delenv("VOLE_DEVICE")
    path = general_model_path()
    if path is None:
        pytest.skip("no general model")
    check = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    model = gpu.from_directml(path, check)
    if "DmlExecutionProvider" not in ort.get_available_providers():
        assert model is None
        return
    assert model is not None and model.device == "directml"

    class Wrong:  # a "card" whose answers differ is refused
        device = "directml"

        def heatmaps(self, x):  # noqa: ANN001, ANN202
            return model.heatmaps(x) + 1.0

    assert not gpu._agrees(Wrong(), check)
