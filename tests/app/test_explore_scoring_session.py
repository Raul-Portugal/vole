"""Scoring exploration by hand and comparing it with the software (session interface, library)."""

from __future__ import annotations

import numpy as np
import pytest

from vole.scoring import NOT_EXPLORING, exploration_layer, exploration_scheme
from vole.tracks import IntervalLayer
from vole.tracks.model import FrameState, Tracks


def test_scheme_and_layer() -> None:
    s = exploration_scheme("object_box")
    assert s.label_for_key("1") == "object_1" and s.label_for_key("x") == NOT_EXPLORING
    with pytest.raises(ValueError):
        exploration_scheme("plus_maze")
    t = np.arange(10) / 10
    known = np.ones(10, bool)
    known[9] = False
    f1 = np.zeros(10, bool)
    f1[2:5] = True
    lay = exploration_layer(t, known, {"object_1": f1, "object_2": np.zeros(10, bool)}, (0.0, 1.0))
    assert lay.label == [NOT_EXPLORING, "object_1", NOT_EXPLORING]
    assert lay.stop_s.tolist() == pytest.approx([0.2, 0.5, 0.9])


def test_session_compares_a_hand_scoring(qapp, numbered_video, tmp_path) -> None:  # noqa: ANN001
    from vole.app.arena_fit_objects import ObjectBoxFit
    from vole.app.session import Session
    from vole.pipeline import measure
    from vole.video import build_index

    video = numbered_video[0]
    s = Session()
    s.out_dir = tmp_path
    s.add_video(video)
    idx = build_index(video)
    s.set_index(str(video), idx)
    s.set_assay_choice("novel_object")
    s.fit = ObjectBoxFit(corners=[(0, 0), (160, 0), (160, 120), (0, 120)],
                         objects=[(40, 60, 10), (120, 60, 10)], side_cm=16.0)
    key = str(video)
    assert s.explores() and s.exploration_scheme().label_for_key("2") == "object_2"
    tr = Tracks.empty(idx.time_s, keypoints=["body_centre", "nose", "tail_base"])
    tr.state[:] = FrameState.GOOD
    n = tr.n_frames
    tr.position[:, 0, 0] = (80, 100)
    tr.position[:, 0, 1] = (80, 90)
    tr.position[:, 0, 2] = (80, 110)
    half = n // 2  # first half: nose 1.5 cm right of object 1, facing it
    tr.position[:half, 0, 0] = (75, 60)
    tr.position[:half, 0, 1] = (65, 60)
    tr.position[:half, 0, 2] = (90, 60)
    r = s.result(key)
    r.status, r.analysis = "done", measure(video, tr, s.arena(key), s.definition(), start_s=0.0)
    auto = s.software_exploration(key)
    assert auto.label[0] == "object_1" and NOT_EXPLORING in auto.label
    end = float(idx.time_s[-1])
    mid = float(idx.time_s[half])
    hand = IntervalLayer("explore", "manual:me", [0.0, mid], [mid, end], ["object_1", NOT_EXPLORING], ["", ""])
    s.set_explore_score(key, hand)
    c = s.exploration_comparison(key)
    assert c["agreement_share"] > 0.95 and c["labels"]["object_1"]["manual_s"] == pytest.approx(mid, abs=0.05)
    import json

    from vole.app.saved_session import to_state

    state = json.dumps(to_state(s, tmp_path))
    assert '"explore_score"' in state and "object_1" in state
