"""Worked examples for object exploration (novel object, object location, three-chamber, hole-board)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from vole.arena import hole_board, object_box, three_chamber
from vole.measures.definitions import hole_board as hole_board_def
from vole.measures.definitions import novel_object, three_chamber_sociability
from vole.measures.engine import compute_assay
from vole.measures.exploration import ExplorationRule, exploration_measures, exploring
from vole.tracks.model import FrameState, Tracks

OBJ = np.array([[100 + 20 * math.cos(a), 100 + 20 * math.sin(a)]
                for a in np.linspace(0, 2 * math.pi, 64, endpoint=False)])
FPS = 10


def _tracks(n: int, with_ears: bool = True) -> Tracks:
    kps = ["body_centre", "nose", "tail_base"] + (["left_ear", "right_ear"] if with_ears else [])
    tr = Tracks.empty(np.arange(n) / FPS, keypoints=kps)
    tr.state[:] = FrameState.GOOD
    return tr


def _put(tr: Tracks, frames: slice, nose, head, centre, tail) -> None:  # noqa: ANN001
    for name, p in (("nose", nose), ("body_centre", centre), ("tail_base", tail)):
        tr.position[frames, 0, tr.keypoint_index(name)] = p
    if tr.has_keypoint("left_ear"):
        h = np.asarray(head, float)
        tr.position[frames, 0, tr.keypoint_index("left_ear")] = h + [0, -5]
        tr.position[frames, 0, tr.keypoint_index("right_ear")] = h + [0, 5]


def _script() -> Tracks:
    """10 frames a second; the object is a 2 cm-radius disc at (100, 100), 10 px per cm."""
    tr = _tracks(55)
    _put(tr, slice(0, 10), (135, 100), (150, 100), (170, 100), (190, 100))  # 1.5 cm off, facing it
    _put(tr, slice(10, 20), (135, 100), (120, 100), (110, 140), (100, 160))  # 1.5 cm off, facing away
    _put(tr, slice(20, 30), (150, 100), (165, 100), (185, 100), (205, 100))  # 3 cm off, facing it
    _put(tr, slice(30, 40), (115, 100), (110, 100), (100, 100), (80, 100))  # on top of the object
    _put(tr, slice(40, 50), (np.nan, np.nan), (150, 100), (170, 100), (190, 100))  # nose not seen
    _put(tr, slice(50, 55), (118, 100), (133, 100), (153, 100), (173, 100))  # 0.2 cm off, facing it
    return tr


def test_rule_on_a_scripted_path() -> None:
    tr = _script()
    ex = exploring(tr, OBJ, 10.0, ExplorationRule())
    assert ex.frames[:10].all() and not ex.frames[10:50].any() and ex.frames[50:].all()
    m = exploration_measures(ex, tr.time_s, 0.0, 5.5)
    assert m["explore_time"] == pytest.approx(1.5)
    assert m["explore_bouts"] == 2 and m["explore_latency"] == 0.0
    assert m["nose_unknown"] == pytest.approx(1.0)
    # the window opening in the middle of a bout counts it once, from the window's start
    m2 = exploration_measures(ex, tr.time_s, 0.5, 5.5)
    assert m2["explore_bouts"] == 2 and m2["explore_time"] == pytest.approx(1.0) and m2["explore_latency"] == 0.0


def test_minimum_bout_and_three_cm() -> None:
    tr = _script()
    ex = exploring(tr, OBJ, 10.0, ExplorationRule(min_bout_s=0.6))
    assert exploration_measures(ex, tr.time_s, 0, 5.5)["explore_time"] == pytest.approx(1.0)
    ex3 = exploring(tr, OBJ, 10.0, ExplorationRule(distance_cm=3.0))
    assert ex3.frames[20:30].all()  # 3 cm away now counts


def test_nose_only_ignores_heading_and_climbing() -> None:
    tr = _script()
    ex = exploring(tr, OBJ, 10.0, ExplorationRule(), nose_only=True)
    assert ex.frames[10:20].all() and ex.frames[30:40].all()  # facing away / on top: nose is near


def test_heading_without_ears_uses_body_centre() -> None:
    tr = _tracks(10, with_ears=False)
    _put(tr, slice(0, 10), (135, 100), None, (155, 100), (175, 100))
    assert exploring(tr, OBJ, 10.0, ExplorationRule()).frames.all()


def test_needs_nose_and_scale() -> None:
    tr = Tracks.empty(np.arange(3) / FPS, keypoints=["body_centre"])
    with pytest.raises(ValueError, match="nose"):
        exploring(tr, OBJ, 10.0, ExplorationRule())
    with pytest.raises(ValueError, match="scale"):
        exploring(_script(), OBJ, None, ExplorationRule())


def _box(roles: dict | None) -> object:
    return object_box([[0, 0], [400, 0], [400, 400], [0, 400]],
                      {"object_1": ((100, 100), 20), "object_2": ((300, 300), 20)}, side_cm=40, roles=roles)


def test_novel_object_assay() -> None:
    tr = _tracks(100)
    _put(tr, slice(0, 30), (135, 100), (150, 100), (170, 100), (190, 100))  # object 1 for 3 s
    _put(tr, slice(30, 100), (265, 300), (250, 300), (230, 300), (210, 300))  # object 2 for 7 s
    r = compute_assay(tr, _box({"novel": ["object_2"], "familiar": ["object_1"]}), novel_object(), start_s=0)
    v = r.values
    assert v["explore_novel"] == pytest.approx(7.0) and v["explore_familiar"] == pytest.approx(3.0)
    assert v["discrimination_index"] == pytest.approx(0.4) and v["recognition_index"] == pytest.approx(70.0)
    assert v["explore_total"] == pytest.approx(10.0) and v["bouts_novel"] == 1
    assert v["latency_novel"] == pytest.approx(3.0)
    assert any("fewer than 20" in w for w in r.warnings)
    assert any("outline of the body" in w for w in r.warnings)  # nose not from a pose model
    assert r.settings["exploration_rule"]["distance_cm"] == 2.0
    # roles not given yet: those measures are empty, the per-object ones are not
    r2 = compute_assay(tr, _box(None), novel_object(), start_s=0)
    assert math.isnan(r2.values["explore_novel"]) and r2.values["explore_object_2"] == pytest.approx(7.0)
    tr.attrs["pose_model"] = {"file": "m.onnx"}
    r3 = compute_assay(tr, _box({"novel": ["object_2"], "familiar": ["object_1"]}), novel_object(), start_s=0)
    assert not any("outline of the body" in w for w in r3.warnings)


def test_three_chamber_roles_and_sniffing() -> None:
    a = three_chamber([[0, 0], [600, 0], [600, 300], [0, 300]], length_cm=60, stranger_side="left")
    cup = a.layers["cups"]["cup_left"]
    cx, cy = cup.mean(0)
    r_px = np.ptp(cup[:, 0]) / 2
    tr = _tracks(60)
    # 2 s with the nose 2 cm from the stranger cup, then 4 s in the right chamber far from its cup
    _put(tr, slice(0, 20), (cx + r_px + 20, cy), (cx + r_px + 35, cy), (cx + r_px + 50, cy), (cx + r_px + 70, cy))
    _put(tr, slice(20, 60), (520, 40), (530, 40), (540, 40), (560, 40))
    r = compute_assay(tr, a, three_chamber_sociability(), start_s=0)
    assert r.values["sniff_a"] == pytest.approx(2.0) and r.values["sniff_b"] == 0
    assert r.values["chamber_a_time"] == pytest.approx(2.0) and r.values["chamber_b_time"] == pytest.approx(4.0)
    assert r.values["sniff_index"] == pytest.approx(1.0)


def test_hole_board_head_dips() -> None:
    a = hole_board([[0, 0], [400, 0], [400, 400], [0, 400]], side_cm=40)
    h1 = a.layers["holes"]["hole_1"].mean(0)
    tr = _tracks(50)
    away = (200, 200)
    _put(tr, slice(0, 50), away, (210, 200), (220, 200), (240, 200))
    _put(tr, slice(5, 10), h1, h1 + [10, 0], h1 + [20, 0], h1 + [40, 0])  # 0.5 s dip
    _put(tr, slice(20, 21), h1, h1 + [10, 0], h1 + [20, 0], h1 + [40, 0])  # 0.1 s: too short
    r = compute_assay(tr, a, hole_board_def(), start_s=0)
    assert r.values["head_dips"] == 1 and r.values["head_dip_time"] == pytest.approx(0.5)
    assert r.values["head_dip_latency"] == pytest.approx(0.5)


def test_barnes_hole_visits_worked_example() -> None:
    from vole.arena import barnes_maze
    from vole.measures.definitions import barnes_maze as barnes_def

    # a 100 cm table at 4 px per cm, 20 holes on the circle through the target (to the right)
    a = barnes_maze((300, 300), 200, (470, 300), diameter_cm=100, holes=20)
    holes = a.layers["holes"]
    assert len(holes) == 20 and np.allclose(holes["hole_1"].mean(0), (470, 300), atol=0.5)
    h = {k: v.mean(0) for k, v in holes.items()}
    tr = _tracks(100)
    far = (300, 300)
    _put(tr, slice(0, 100), far, (310, 300), (320, 300), (340, 300))
    for name, frames in (("hole_6", slice(10, 15)), ("hole_7", slice(20, 25)), ("hole_6", slice(30, 31)),
                         ("hole_1", slice(50, 55)), ("hole_11", slice(70, 75))):
        p = h[name]
        _put(tr, frames, p, p + [0, 8], p + [0, 16], p + [0, 30])
    r = compute_assay(tr, a, barnes_def(), start_s=0)
    v = r.values
    # hole_6 then hole_7 before the target (the 0.1 s touch of hole_6 is too short), hole_11 after it
    assert v["primary_errors"] == 2 and v["wrong_hole_visits"] == 3
    assert v["primary_hole_distance"] == 5  # hole_6 is 5 holes from the target
    # without holes laid out the errors are empty
    b = barnes_maze((300, 300), 200, (470, 300), diameter_cm=100)
    assert math.isnan(compute_assay(tr, b, barnes_def(), start_s=0).values["primary_errors"])


def test_nose_source_warning_for_a_pose_model() -> None:
    from vole.measures.engine import nose_source_warning

    tr = _tracks(3)
    assert "outline of the body" in nose_source_warning(tr)
    tr.attrs["pose_model"] = {"file": "m.onnx", "held_out_error": {"mean_px": 3.4}, "nose_from_model_share": 0.8,
                              "held_out_same_recordings": True}
    w = nose_source_warning(tr)
    assert "m.onnx" in w and "3.4 px" in w and "too kind" in w and "80%" in w and "person" in w
    # a general model trained on every lab: the error measured on labs a model trained the same way never saw
    tr.attrs["pose_model"] = {"file": "g.onnx", "held_out_error": None, "measured_error": {
        "labs": {"a": {"nose": {"mean_px": 3.3, "mean_pct_length": 6.3}}}}}
    w = nose_source_warning(tr)
    assert "g.onnx, nose error 3.3 px on a lab that a model trained the same way never saw (6.3%" in w
    tr.attrs["tracker"] = "import:DeepLabCut"
    assert nose_source_warning(tr) == ""
