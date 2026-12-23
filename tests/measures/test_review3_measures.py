"""The faults of the third review (docs/REVIEW-3.md) in the measures: C7, C8 and C9."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from vole.arena import object_box
from vole.corrections import apply_corrections, interpolate, not_visible, set_point
from vole.measures import compute_assay, y_maze_alternation
from vole.measures.definitions import novel_object, social_interaction
from vole.measures.exploration import ExplorationRule, exploration_measures, exploring
from vole.tracks import FrameState, Outlines, Tracks

from .test_exploration import OBJ
from .test_y_maze import DIRECTION, C, maze, path

FPS = 10
LONG, WIDE = 36.0, 14.0  # the drawn mouse: 3.6 by 1.4 cm in a toy maze with 10 cm arms


def _oval(centre: np.ndarray, heading: float) -> np.ndarray:
    a = np.linspace(0, 2 * math.pi, 40, endpoint=False)
    p = np.stack([LONG / 2 * np.cos(a), WIDE / 2 * np.sin(a)], 1)
    c, s = math.cos(heading), math.sin(heading)
    return p @ np.array([[c, s], [-s, c]]) + centre


def _walk(stops: list[tuple[str, float]]) -> Tracks:
    """A mouse walking the toy Y-maze (one point per frame, 10 frames a second) with its outline."""
    xy = path(stops, step=4.0)
    tr = Tracks.empty(np.arange(len(xy)) / FPS)
    tr.position[:, 0, 0] = xy
    tr.state[:, 0] = FrameState.GOOD
    d = np.gradient(xy, axis=0)
    heading = np.arctan2(d[:, 1], d[:, 0])
    tr.orientation[:, 0], tr.length[:, 0], tr.width[:, 0] = heading, LONG, WIDE
    tr.area[:, 0] = math.pi / 4 * LONG * WIDE
    tr.outlines = Outlines.from_polygons([[_oval(p, h)] for p, h in zip(xy, heading, strict=True)])
    return tr


STOPS = [("a", 90.0), ("b", 90.0), ("c", 90.0), ("a", 90.0), ("b", 90.0), ("c", 90.0)]


def _y(tr: Tracks):  # noqa: ANN202
    return compute_assay(tr, maze(), replace(y_maze_alternation(), duration_s=None))


def test_c7_positions_put_right_by_hand_count_as_arm_entries() -> None:
    truth = _walk(STOPS)
    assert _y(truth).texts["arm_sequence"] == "BCABC"
    # the tracker's body centre stuck in arm A on every frame of the visit to B; a person puts each one right
    wrong = _walk(STOPS)
    in_b = np.flatnonzero(((truth.point("body_centre") - C) @ DIRECTION["b"]) > 0)
    first = in_b[: np.flatnonzero(np.diff(in_b) > 1)[0] + 1]
    stuck = C + 60 * DIRECTION["a"]
    polys = [[_oval(stuck, math.pi / 2) if t in first else truth.outlines.get(t, 0)] for t in range(truth.n_frames)]
    wrong.position[first, 0, 0] = stuck
    wrong.outlines = Outlines.from_polygons(polys)
    assert _y(wrong).texts["arm_sequence"] != "BCABC"  # the visit to B is lost
    fixed = apply_corrections(wrong, [set_point(int(wrong.frame[t]), *truth.point("body_centre")[t]) for t in first])
    r = _y(fixed)
    assert r.texts["arm_sequence"] == "BCABC"
    assert r.values["arm_b_time"] == pytest.approx(_y(truth).values["arm_b_time"], abs=0.3)
    assert any("outline" in w for w in r.warnings)  # it says the outline rule had to be stood in for


def test_c7_a_straight_line_over_a_lost_stretch_counts_too() -> None:
    truth = _walk(STOPS)
    r = (truth.point("body_centre") - C) @ DIRECTION["b"]
    lost = np.flatnonzero(r > 20)
    lost = lost[: np.flatnonzero(np.diff(lost) > 1)[0] + 1]
    top = lost[np.argmax(r[lost])]
    f = [int(truth.frame[t]) for t in (lost[0], top, lost[-1])]
    pos = truth.point("body_centre")
    fixed = apply_corrections(truth, [
        not_visible(f[0], f[2]), *[set_point(int(truth.frame[t]), *pos[t]) for t in (lost[0], top, lost[-1])],
        interpolate(f[0], f[1]), interpolate(f[1], f[2])])
    assert _y(fixed).texts["arm_sequence"] == "BCABC"


def test_c7_imported_points_without_outlines_give_the_same_entries() -> None:
    truth = _walk(STOPS)
    points = Tracks.empty(truth.time_s)  # what an imported file gives: points, no outline, no size
    points.position[:], points.state[:] = truth.position, FrameState.GOOD
    r = _y(points)
    assert r.texts["arm_sequence"] == "BCABC"
    assert any("outline" in w for w in r.warnings)


def test_c7_turning_back_at_the_mouth_is_not_an_entry_without_outlines_either() -> None:
    stops = [("a", 90.0), ("a", 20.0), ("a", 90.0), ("b", 90.0), ("c", 90.0)]
    truth = _walk(stops)
    points = Tracks.empty(truth.time_s)
    points.position[:], points.state[:] = truth.position, FrameState.GOOD
    assert _y(truth).texts["arm_sequence"] == _y(points).texts["arm_sequence"] == "BC"


def test_c7_tracked_frames_are_judged_by_their_own_outline_alone() -> None:
    r = _y(_walk(STOPS))
    assert not any("outline" in w for w in r.warnings)


# ---------------------------------------------------------------------------- C8
def _facing(time_s: np.ndarray, at: np.ndarray) -> Tracks:
    """The nose 1 cm from the object and facing it where ``at`` is True, far away elsewhere (10 px per cm)."""
    tr = Tracks.empty(time_s, keypoints=["body_centre", "nose", "tail_base"])
    tr.state[:] = FrameState.GOOD
    for name, near, far in (("nose", 130, 400), ("body_centre", 160, 430), ("tail_base", 190, 460)):
        k = tr.keypoint_index(name)
        tr.position[:, 0, k] = np.where(at[:, None], [near, 100], [far, 100])
    return tr


def test_c8_exploration_time_comes_from_the_timestamps() -> None:
    # 60 s at 15 frames a second beside the object, then 60 s at 30 frames a second away from it, and back
    t = np.concatenate([np.arange(0, 60, 1 / 15), np.arange(60, 180, 1 / 30)])
    tr = _facing(t, t < 60)
    ex = exploring(tr, OBJ, 10.0, ExplorationRule())
    m = exploration_measures(ex, t, 0.0, 180.0)
    assert m["explore_time"] == pytest.approx(60.0, abs=0.1)
    assert m["explore_bouts"] == 1 and ex.bouts[0][1] == pytest.approx(60.0, abs=0.1)


def test_c8_dropped_frames_lose_no_time_and_make_no_bouts() -> None:
    rng = np.random.default_rng(3)
    t = np.arange(0, 60, 1 / 30)
    t = t[np.sort(rng.choice(len(t), int(0.8 * len(t)), replace=False))]
    tr = _facing(t, t < 30)
    ex = exploring(tr, OBJ, 10.0, ExplorationRule(min_bout_s=0.25))
    m = exploration_measures(ex, t, 0.0, 60.0)
    assert m["explore_time"] == pytest.approx(30.0, abs=0.2) and m["explore_bouts"] == 1


# ---------------------------------------------------------------------------- C9
def test_c9_time_without_a_nose_is_shown_and_warned_about() -> None:
    arena = object_box([[0, 0], [600, 0], [600, 400], [0, 400]],
                       {"object_1": ((150, 200), 20), "object_2": ((450, 200), 20)}, side_cm=60,
                       roles={"novel": ["object_2"], "familiar": ["object_1"]})
    n = 1200
    tr = Tracks.empty(np.arange(n) / FPS, keypoints=["body_centre", "nose", "tail_base"])
    tr.state[:] = FrameState.GOOD
    first = np.arange(n) < n // 2  # 60 s at each object
    for name, off in (("nose", 30), ("body_centre", 60), ("tail_base", 90)):
        tr.position[:, 0, tr.keypoint_index(name)] = np.where(first[:, None], [150 + off, 200], [450 - off, 200])
    lost = np.arange(n // 2, n // 2 + 400)  # the nose lost for 40 of the 60 s beside the second object
    tr.position[lost, 0, tr.keypoint_index("nose")] = np.nan
    r = compute_assay(tr, arena, novel_object(), start_s=0.0, duration_s=120.0)
    assert r.values["nose_unknown_time"] == pytest.approx(40.0, abs=0.2)
    words = [w for w in r.warnings if "nose was not found" in w]
    assert len(words) == 1 and "40 s" in words[0] and "object 2" in words[0] and "object 1" not in words[0]
    # a nose lost far from both objects is time without a nose, but no reason to doubt the exploration
    away = tr.point("body_centre").copy()
    away[lost] = (300, 380)
    tr.position[:, 0, tr.keypoint_index("body_centre")] = away
    r = compute_assay(tr, arena, novel_object(), start_s=0.0, duration_s=120.0)
    assert r.values["nose_unknown_time"] == pytest.approx(40.0, abs=0.2)
    assert not any("nose was not found" in w for w in r.warnings)


def test_c9_the_social_test_shows_it_too() -> None:
    assert "nose_unknown_time" in [m.id for m in social_interaction().measures]
