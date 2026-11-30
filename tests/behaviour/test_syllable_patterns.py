"""Movement syllables as discovered patterns (vole.behaviour.syllable_patterns) on drawn animals."""

from __future__ import annotations

import numpy as np
from test_syllables import NAMES, _animal

from vole.behaviour.discover import adjusted_rand, compare_groups, pattern_examples, pattern_table
from vole.behaviour.syllable_patterns import (
    cannot_find_syllables,
    find_syllable_patterns,
    pose_points,
)
from vole.tracks import FrameState, Tracks


def _tracks(rng: np.random.Generator, n: int, pose: bool = True) -> tuple[Tracks, np.ndarray]:
    inp, regime = _animal(rng, n)
    tr = Tracks.empty(inp.time_s + 5.0, keypoints=["body_centre"] + NAMES,
                      attrs={"pose_model": {"file": "test.onnx"}} if pose else {})
    tr.state[:] = FrameState.GOOD
    tr.position[:, 0, 1:] = inp.points
    tr.position[:, 0, 0] = inp.points[:, NAMES.index("centre")]
    tr.confidence[:, 0, 1:] = inp.confidence
    return tr, regime


def test_which_points_and_when_not() -> None:
    rng = np.random.default_rng(1)
    tr, _ = _tracks(rng, 300)
    assert pose_points(tr) == NAMES
    plain, _ = _tracks(rng, 300, pose=False)
    assert pose_points(plain) == []
    assert "pose points on every video" in cannot_find_syllables({"a": tr, "b": plain})
    assert "at least two" in cannot_find_syllables({"a": tr})
    assert cannot_find_syllables({"a": tr, "b": tr}) == ""


def test_syllables_come_out_as_patterns() -> None:
    rng = np.random.default_rng(0)
    subjects, truth = {}, {}
    for i in range(4):
        tr, regime = _tracks(rng, 2400)
        subjects[f"m{i}"] = (tr, None, 0, (10.0, 90.0))  # a window: 10-90 s of the video's timestamps
        truth[f"m{i}"] = (tr.time_s, regime)
    res = find_syllable_patterns(subjects, n_states=8, n_fits=2,
                                 extra={"max_iter": 25, "stickiness": 16.0, "min_usage": 0.01, "max_dims": 6})
    assert res.settings["method"] == "syllables" and res.settings["points"] == NAMES
    assert sorted(res.subjects) == sorted(subjects)
    lab, tru = [], []
    for k in res.subjects:
        t = res.times[k]
        assert t.min() >= 10.0 and t.max() < 90.0
        tt, rg = truth[k]
        lab.append(res.labels[k])
        tru.append(rg[np.searchsorted(tt, t - 1e-6)])
    assert adjusted_rand(np.concatenate(lab), np.concatenate(tru)) > 0.5
    assert len(res.stability["stable"]) == res.n_patterns and res.stability["runs"] == 2
    rows = pattern_table(res)
    assert len(rows) == res.n_patterns and abs(sum(r["share"] for r in rows) - 1) < 1e-6
    main = [r for r in rows if r["share"] > 0.2]  # the three drawn regimes (0.5-1.5 s each)
    assert len(main) == 3 and all(r["median_bout_s"] > 0.3 for r in main)
    assert pattern_examples(res, 0)
    c = compare_groups(res, {"m0": "a", "m1": "a", "m2": "b", "m3": "b"}, permutations=50)
    assert 0 < c["overall"]["p"] <= 1
