"""Social measures (animals sharing an arena) against a hand-worked example.

Animal A walks along the x axis towards animal B, which stands still facing away from it, and stops
with its nose just behind B's tail base. 10 frames per second, 10 px per cm, bodies 9 cm long and 3 cm
wide (rectangles), 4 s.

* A's centre: x = -105 + 10 f px until frame 11, then 5; B's centre: x = 100. Both on y = 0.
* A's front edge is x + 45, B's back edge 55: gap 15 px (1.5 cm) on frame 10, 5 px (0.5 cm) from frame 11.
  Contact (gap <= 1 cm): frames 11-39, 29 frames = 2.9 s; one contact.
* A's nose (x + 45) to B's tail base (55): 2.5 cm on frame 9, 1.5 cm on frame 10, 0.5 cm after. Nose to tail
  base (<= 2 cm): frames 10-39 = 3.0 s. Nose to body: never (near the tail base is not counted again).
* Approach: 3 s before the contact (frame 11) the centres were at least 10 cm apart, last on frame 10
  (105 px); from frame 10 to 11, A moved 10 px towards B and B not at all: A made it, B was approached.
* Time apart: frames 0-10, 1.1 s. Mean distance between centres: frames 0-10 at 205 - 10 f px, frames
  11-39 at 95 px: (sum_{f=0}^{10} (205 - 10 f) + 29 x 95) / 40 frames / 10 px per cm.
"""

from __future__ import annotations

import numpy as np
import pytest

from vole.arena.model import open_field
from vole.measures.definitions import social_interaction
from vole.measures.engine import AssayDefinition, compute_assay
from vole.measures.social import SocialRule, social_frames, social_measures
from vole.tracks import CLASSICAL_KEYPOINTS, FrameState, Outlines, Tracks

T = 40


def _body(cx: float) -> np.ndarray:
    return np.array([[cx - 45, -15], [cx + 45, -15], [cx + 45, 15], [cx - 45, 15]], float) + [0, 300]


def _tracks() -> Tracks:
    tr = Tracks.empty(np.arange(T) / 10.0, individuals=["A", "B"], keypoints=CLASSICAL_KEYPOINTS)
    xa = np.where(np.arange(T) <= 10, -105 + 10 * np.arange(T), 5).astype(float)
    xb = np.full(T, 100.0)
    polys = []
    for f in range(T):
        for i, x in enumerate((xa[f], xb[f])):
            tr.position[f, i, 0] = (x, 300)
            tr.position[f, i, 1] = (x + 45, 300)  # nose: both face +x
            tr.position[f, i, 2] = (x - 45, 300)
        polys.append([_body(xa[f]), _body(xb[f])])
    tr.outlines = Outlines.from_polygons(polys)
    tr.state[:] = FrameState.GOOD
    tr.length[:] = 90
    tr.width[:] = 30
    return tr


def test_hand_worked_pair():
    tr = _tracks()
    rule = SocialRule()
    sf = social_frames(tr, 10.0, rule)
    a = social_measures(tr, 0, 10.0, rule, 0.0, 4.0, sf)
    b = social_measures(tr, 1, 10.0, rule, 0.0, 4.0, sf)
    assert a["contact_time"] == pytest.approx(2.9) and b["contact_time"] == pytest.approx(2.9)
    assert a["contact_time_own"] == pytest.approx(2.9)
    assert a["contact_bouts"] == 1
    assert a["apart_time"] == pytest.approx(1.1)
    assert a["nose_tail_time"] == pytest.approx(3.0) and b["nose_tail_time"] == 0
    assert a["nose_nose_time"] == 0 and a["nose_body_time"] == 0 and b["nose_body_time"] == 0
    assert (a["approaches"], a["approached"], b["approaches"], b["approached"]) == (1, 0, 0, 1)
    mean = (sum(205 - 10 * f for f in range(11)) + 29 * 95) / 40 / 10
    assert a["mean_distance_between"] == pytest.approx(mean)


def test_through_the_assay_definition_and_window():
    tr = _tracks()
    arena = open_field([(-300, 0), (300, 0), (300, 600), (-300, 600)], side_cm=60.0)
    d = social_interaction()
    assert AssayDefinition.from_dict(d.to_dict()).social_rule == d.social_rule
    res = compute_assay(tr, arena, d, start_s=0.0, duration_s=2.0)
    # window 0-2 s: contact frames 11-19 (0.9 s), nose to tail base frames 10-19 (1.0 s)
    assert res.values["contact_time"] == pytest.approx(0.9)
    assert res.values["contact_time_pct"] == pytest.approx(45.0)
    assert res.values["nose_tail_time"] == pytest.approx(1.0)
    assert res.values["approaches"] == 1
    assert res.settings["social_rule"]["contact_cm"] == 1.0
    res_b = compute_assay(tr, arena, d, start_s=0.0, duration_s=2.0, individual=1)
    assert res_b.values["approached"] == 1 and res_b.values["nose_tail_time"] == 0


def test_one_animal_gives_empty_social_measures():
    tr = Tracks.empty(np.arange(5) / 10.0, keypoints=CLASSICAL_KEYPOINTS)
    out = social_measures(tr, 0, 10.0, SocialRule(), 0.0, 1.0)
    assert all(np.isnan(v) for v in out.values())


def test_a_nose_inside_the_other_mouse_is_left_out_and_counted():
    tr = _tracks()
    # from frame 20 on, A's nose point jumps 20 px into B's body (as a pose point on the neighbour would)
    tr.position[20:, 0, 1] = (75.0, 300.0)
    rule = SocialRule()
    sf = social_frames(tr, 10.0, rule)
    a = social_measures(tr, 0, 10.0, rule, 0.0, 4.0, sf)
    b = social_measures(tr, 1, 10.0, rule, 0.0, 4.0, sf)
    assert a["nose_doubtful_time"] == pytest.approx(2.0)  # frames 20-39
    assert a["nose_tail_time"] == pytest.approx(1.0)  # frames 10-19 only
    assert a["nose_body_time"] == 0.0  # the nose inside B's body is not counted as touching its body
    assert b["nose_doubtful_time"] == 0.0
    assert a["contact_time"] == pytest.approx(2.9)  # contact does not use the nose
