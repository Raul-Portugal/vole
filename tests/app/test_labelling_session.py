"""Session interface for labelling frames and training a pose model. No screens."""

from __future__ import annotations

import queue
import threading

import numpy as np
import pytest

from vole.app.session import Session


def _session(video, out):  # noqa: ANN001, ANN202
    from vole.video import build_index

    s = Session()
    s.out_dir = out
    s.add_video(video)
    s.set_index(str(video), build_index(video))
    s.set_assay_choice("novel_object")
    return s, str(video)


def test_label_frames_save_and_reopen(qapp, numbered_video, tmp_path) -> None:  # noqa: ANN001
    from vole.app.saved_session import open_session, save_session

    video = numbered_video[0]
    s, key = _session(video, tmp_path)
    with pytest.raises(ValueError, match="choose the points"):
        s.set_frame_label(key, 3, np.zeros((5, 2)))
    s.start_labels("mouse_5")
    assert s.labels.skeleton.points[0] == "nose"
    xy = np.full((5, 2), np.nan)
    xy[0] = (10, 20)
    xy[4] = (40, 20)
    s.set_frame_label(key, 3, xy)
    s.set_frame_label(key, 3, xy + 1)  # replaced, not added
    assert len(s.labels.frames) == 1 and s.labelled_frame(key, 3).xy[0].tolist() == [11, 21]
    assert s.labels_path().is_file()
    with pytest.raises(ValueError, match="other points"):
        s.start_labels("mouse_4")
    t = Session()
    open_session(t, save_session(s))
    assert t.labels is not None and t.labelled_frame(key, 3) is not None
    s.remove_frame_label(key, 3)
    assert s.labels.frames == []


def test_proposals_are_varied_and_skip_labelled_frames(qapp, numbered_video, tmp_path) -> None:  # noqa: ANN001
    s, key = _session(numbered_video[0], tmp_path)
    s.start_labels("mouse_5")
    first = s.propose_frames(8)
    assert 1 <= len(first) <= 8 and len({p.frame for p in first}) == len(first)
    s.set_frame_label(key, first[0].frame, np.zeros((5, 2)))
    again = s.propose_frames(8)
    assert first[0].frame not in {p.frame for p in again}


def test_training_needs_enough_frames_and_runs_in_a_worker(qapp, numbered_video, tmp_path) -> None:  # noqa: ANN001
    pytest.importorskip("torch")
    pytest.importorskip("onnx")
    from vole.pose.train import train_job

    s, key = _session(numbered_video[0], tmp_path)
    s.start_labels("mouse_4")
    with pytest.raises(ValueError, match="label at least 20"):
        s.training_request()
    rng = np.random.default_rng(0)
    for f in range(20):
        c = rng.uniform(50, 110, 2)
        s.set_frame_label(key, f, np.array([c + [20, 0], c + [10, -6], c + [10, 6], c - [20, 0]]))
    req = s.training_request(steps=2, name="t")
    q: queue.Queue = queue.Queue()
    train_job(req, q, threading.Event())
    msgs = []
    while not q.empty():
        msgs.append(q.get())
    assert msgs[-1][0] == "done", msgs[-1]
    assert any(m[0] == "progress" for m in msgs)
    card = s.set_pose_model(msgs[-1][1])
    assert card["trained"]["frames"] >= 17 and s.job_points(key)["pose_model"]["path"].endswith("t.onnx")
