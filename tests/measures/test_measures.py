"""Zone rules, distance and the plus-maze measures, checked against answers worked out by hand.

The toy maze: centre square 6 cm wide at (200, 200), arms 10 cm long, 10 pixels per cm.
Open arms are left (open_1) and right (open_2); closed arms are up (closed_1) and down.
In pixels: centre x,y in [170, 230]; right arm x in [230, 330]; up arm y in [70, 170].
"""

import math
from dataclasses import replace

import numpy as np
import pytest

from vole.arena import Arena, plus_maze
from vole.measures import (
    MotionRule,
    ZoneRule,
    assign_zones,
    compute_assay,
    elevated_plus_maze,
    evaluate_formula,
    motion,
)
from vole.measures.engine import AssayDefinition
from vole.tracks import FrameState, Outlines, Tracks


def maze() -> Arena:
    return plus_maze((200, 200), arm_length_px=100, arm_width_px=60, arm_length_cm=10.0)


def scripted_path() -> np.ndarray:
    """60 positions at 10 per second: rest in the centre, out along the right (open) arm, rest,
    back to the centre, up the top (closed) arm, rest."""
    pts = [(200, 200)] * 10  # frames 0-9
    pts += [(x, 200) for x in range(210, 321, 10)]  # 10-21: x = 210 ... 320
    pts += [(320, 200)] * 10  # 22-31
    pts += [(x, 200) for x in range(310, 199, -10)]  # 32-43: x = 310 ... 200
    pts += [(200, y) for y in range(190, 79, -10)]  # 44-55: y = 190 ... 80
    pts += [(200, 80)] * 4  # 56-59
    return np.array(pts, float)


def make_tracks(xy: np.ndarray, fps: float = 10.0, time_s: np.ndarray | None = None) -> Tracks:
    t = np.arange(len(xy)) / fps if time_s is None else time_s
    tr = Tracks.empty(t)
    ok = np.isfinite(xy[:, 0])
    tr.position[:, 0, 0] = xy
    tr.state[:, 0] = np.where(ok, FrameState.GOOD, FrameState.NOT_FOUND)
    return tr


def exact() -> AssayDefinition:
    """The plus-maze definition with no smoothing, so distances can be checked exactly."""
    return replace(elevated_plus_maze(), duration_s=None,
                   motion_rule=MotionRule(smoothing_window_s=0.0, min_step_cm=0.0))


# ---------------------------------------------------------------- arena
def test_plus_maze_geometry_and_calibration():
    arena = maze()
    assert arena.px_per_cm == pytest.approx(10.0)
    np.testing.assert_allclose(arena.zones["centre"], [[170, 170], [230, 170], [230, 230], [170, 230]])
    xs, ys = arena.zones["open_2"][:, 0], arena.zones["open_2"][:, 1]
    assert (xs.min(), xs.max(), ys.min(), ys.max()) == (230, 330, 170, 230)  # the right arm
    ys = arena.zones["closed_1"][:, 1]
    assert (ys.min(), ys.max()) == (70, 170)  # the top arm
    assert arena.groups["open"] == ["open_1", "open_2"]
    # signed distance: positive inside, negative outside
    d = arena.signed_distance("centre", np.array([[200, 200], [250, 200], [np.nan, np.nan]]))
    assert d[0] == pytest.approx(30) and d[1] == pytest.approx(-20) and np.isnan(d[2])


def test_arena_rotation_and_round_trip():
    turned = plus_maze((200, 200), 100, 60, rotation_deg=90)
    # after a quarter turn the "right" arm points down
    assert turned.zones["open_2"][:, 1].max() == pytest.approx(330)
    again = Arena.from_dict(maze().to_dict())
    assert again.zone_names == maze().zone_names and again.px_per_cm == pytest.approx(10.0)
    for name in again.zones:
        np.testing.assert_allclose(again.zones[name], maze().zones[name])
    with pytest.raises(ValueError, match="scale"):
        plus_maze((0, 0), 10, 4).cm(5)


# ---------------------------------------------------------------- zones and the plus maze
def test_plus_maze_measures_match_hand_calculation():
    r = compute_assay(make_tracks(scripted_path()), maze(), exact(), start_s=0.0)
    v = r.values
    # Entry depth 2 cm = 20 px. The right arm starts at x = 230, so the entry is at x = 250
    # (frame 14, t = 1.4 s). Coming back, the centre is entered at x = 210 (frame 42, t = 4.2 s).
    # The top arm starts at y = 170, entered at y = 150 (frame 48, t = 4.8 s).
    assert v["centre_time"] == pytest.approx(1.4 + 0.6)
    assert v["open_time"] == pytest.approx(2.8)
    assert v["closed_time"] == pytest.approx(1.2)
    assert v["unknown_time"] == 0.0
    assert v["open_time"] + v["closed_time"] + v["centre_time"] == pytest.approx(6.0)
    assert v["open_entries"] == 1 and v["closed_entries"] == 1 and v["total_entries"] == 2
    assert v["latency_open"] == pytest.approx(1.4)
    assert v["open_time_pct_of_arms"] == pytest.approx(70.0)
    assert v["open_time_pct_of_test"] == pytest.approx(100 * 2.8 / 6.0)
    assert v["open_entries_pct"] == pytest.approx(50.0)
    # 120 px out, 120 px back, 120 px up = 360 px = 36 cm
    assert v["distance_total"] == pytest.approx(36.0)
    assert v["mean_speed"] == pytest.approx(36.0 / 6.0)
    visits = [(x.zone, round(x.start_s, 1), round(x.stop_s, 1)) for x in r.occupancy.visits]
    assert visits == [("centre", 0.0, 1.4), ("open_2", 1.4, 4.2), ("centre", 4.2, 4.8), ("closed_1", 4.8, 6.0)]


def test_analysis_window_clips_time_and_entries():
    r = compute_assay(make_tracks(scripted_path()), maze(), exact(), start_s=2.0, duration_s=2.5)
    v = r.values  # window 2.0 - 4.5 s: open arm until 4.2, then centre
    assert v["open_time"] == pytest.approx(2.2)
    assert v["centre_time"] == pytest.approx(0.3)
    assert v["closed_time"] == 0.0
    assert v["open_entries"] == 0  # the entry at 1.4 s happened before the window
    assert math.isnan(v["latency_open"])
    assert math.isnan(v["open_entries_pct"])  # 0 / 0 is undefined, not zero


def test_dropped_frames_do_not_lose_time():
    xy = scripted_path()
    keep = np.r_[0:24, 29:60]  # frames 24-28 were never recorded, while the animal rests in the open arm
    t = np.arange(60)[keep] / 10.0
    v = compute_assay(make_tracks(xy[keep], time_s=t), maze(), exact(), start_s=0.0).values
    assert v["open_time"] == pytest.approx(2.8)  # same as with every frame present
    assert v["open_time"] + v["closed_time"] + v["centre_time"] == pytest.approx(6.0)


def test_long_gap_is_reported_as_unknown_and_is_not_a_new_entry():
    xy = scripted_path()
    xy[24:34] = np.nan  # not found for 1.0 s while in the open arm
    v = compute_assay(make_tracks(xy), maze(), exact(), start_s=0.0).values
    # last seen at 2.3 s; the zone is kept for 0.5 s (frames 24-28), then unknown for frames 29-33
    assert v["unknown_time"] == pytest.approx(0.5)
    assert v["open_time"] == pytest.approx(2.8 - 0.5)
    assert v["open_entries"] == 1  # reappearing in the same arm is not a second entry


def test_entry_depth_stops_a_line_sitter_generating_entries():
    # the animal trembles across the border between centre and right arm (x = 230) for 4 s
    x = 230 + 4 * np.where(np.arange(40) % 2 == 0, 1.0, -1.0)
    xy = np.c_[np.r_[[200.0] * 5, x], np.full(45, 200.0)]
    tr = make_tracks(xy)
    with_depth = assign_zones(tr, maze(), ZoneRule(entry_depth_cm=2.0))
    without = assign_zones(tr, maze(), ZoneRule(entry_depth_cm=0.0))
    assert [v.zone for v in with_depth.visits] == ["centre"]
    assert sum(v.zone == "open_2" for v in without.visits) == 20


def test_minimum_visit_duration():
    xy = scripted_path()[:22]  # centre, then out to x = 320
    xy = np.r_[xy[:17], [[200.0, 200.0]] * 10]  # in the arm for only 0.3 s (frames 14-16), then back
    tr = make_tracks(xy)
    assert [v.zone for v in assign_zones(tr, maze(), ZoneRule(min_visit_s=0.0)).visits] == ["centre", "open_2", "centre"]
    assert [v.zone for v in assign_zones(tr, maze(), ZoneRule(min_visit_s=0.5)).visits] == ["centre"]


def test_share_of_body_rule():
    xy = scripted_path()[:22]
    tr = make_tracks(xy)
    # a body 40 px long and 20 px wide, lying along the direction of travel
    polys = [[np.array([[x - 20, y - 10], [x + 20, y - 10], [x + 20, y + 10], [x - 20, y + 10]], float)] for x, y in xy]
    tr.outlines = Outlines.from_polygons(polys)
    occ = assign_zones(tr, maze(), ZoneRule(point="body_share", body_share=0.8))
    # 80% of the 40 px body is past x = 230 when its centre is at x = 242 or more: first at x = 250.
    # Between leaving the centre (centre x > 218) and that, the body straddles and keeps its zone.
    assert [(v.zone, round(v.start_s, 1)) for v in occ.visits] == [("centre", 0.0), ("open_2", 1.4)]


def test_entry_depth_needs_a_scale():
    with pytest.raises(ValueError, match="calibrated"):
        assign_zones(make_tracks(scripted_path()), plus_maze((200, 200), 100, 60), ZoneRule(entry_depth_cm=2.0))


# ---------------------------------------------------------------- distance
def test_jitter_is_not_counted_as_walking():
    n = 300  # 30 s at 10 per second, the animal perfectly still but tracked with +-1 px tremble
    rng = np.random.default_rng(0)
    xy = np.c_[200 + rng.uniform(-1, 1, n), 200 + rng.uniform(-1, 1, n)]
    m = motion(make_tracks(xy), px_per_cm=10.0)
    assert m.raw_distance_px() > 200  # the raw sum says the animal walked more than 20 cm
    assert m.distance_px() == 0.0  # the filtered distance says it stayed put


def test_filtered_distance_matches_a_real_walk():
    # 200 frames at 30 per second, walking 4 px per frame in a straight line, with tremble
    n = 200
    rng = np.random.default_rng(1)
    xy = np.c_[100 + 4.0 * np.arange(n) + rng.normal(0, 0.4, n), 200 + rng.normal(0, 0.4, n)]
    m = motion(make_tracks(xy, fps=30.0), px_per_cm=10.0)
    true = 4.0 * (n - 1)
    assert m.distance_px() == pytest.approx(true, rel=0.02)
    assert m.raw_distance_px() > 1.005 * true  # the raw sum overshoots


def test_no_distance_is_credited_across_a_long_gap():
    xy = np.c_[np.r_[[100.0] * 10, [np.nan] * 20, [400.0] * 10], np.full(40, 200.0)]
    m = motion(make_tracks(xy), px_per_cm=10.0)  # gone for 2 s, reappears 30 cm away
    assert m.distance_px() == 0.0


# ---------------------------------------------------------------- formulas and definitions
def test_formulas():
    assert evaluate_formula("100 * a / (a + b)", {"a": 1.0, "b": 3.0}) == pytest.approx(25.0)
    assert evaluate_formula("-(a - b) / (a + b)", {"a": 1.0, "b": 3.0}) == pytest.approx(0.5)
    assert math.isnan(evaluate_formula("a / b", {"a": 1.0, "b": 0.0}))
    assert math.isnan(evaluate_formula("a + b", {"a": 1.0, "b": math.nan}))
    with pytest.raises(ValueError, match="not a measure"):
        evaluate_formula("a + c", {"a": 1.0})
    for bad in ("__import__('os')", "a ** 2", "a if a else 1", "a +"):
        with pytest.raises(ValueError):
            evaluate_formula(bad, {"a": 1.0})


def test_definition_round_trip_and_every_measure_is_documented():
    d = elevated_plus_maze()
    again = AssayDefinition.from_dict(d.to_dict())
    assert again.to_dict() == d.to_dict()
    assert d.duration_s == 300.0 and d.zone_rule.point == "body_centre"
    for m in d.measures:
        assert len(m.definition) > 20, f"{m.id} needs a plain-language definition"
    r = compute_assay(make_tracks(scripted_path()), maze(), d, start_s=0.0)
    assert any("ends" in w for w in r.warnings)  # a 6 s video cannot fill a 300 s window
    assert {row["measure"] for row in r.rows()} == {m.id for m in d.measures}


def test_plus_maze_arms_can_have_their_own_lengths():
    arena = plus_maze((500, 400), arm_length_px=200, arm_width_px=40, open_axis="horizontal",
                      arm_length_cm=25.0, arm_lengths_px={"up": 260, "down": 250, "right": 220})
    assert arena.zones["closed_1"][:, 1].min() == pytest.approx(400 - 20 - 260)  # up
    assert arena.zones["closed_2"][:, 1].max() == pytest.approx(400 + 20 + 250)  # down
    assert arena.zones["open_2"][:, 0].max() == pytest.approx(500 + 20 + 220)  # right
    assert arena.zones["open_1"][:, 0].min() == pytest.approx(500 - 20 - 200)  # left: the default
    assert arena.px_per_cm == pytest.approx((200 + 220) / 2 / 25.0)  # scale from the open arms
    with pytest.raises(ValueError):
        plus_maze((0, 0), 100, 20, arm_lengths_px={"north": 5})


def test_shift_sensitivity_shows_how_much_rests_on_where_the_arena_was_drawn():
    from vole.measures.sensitivity import shift_sensitivity, shifted

    arena = plus_maze((320, 240), 150, 30, arm_length_cm=30)  # centre square x 305-335
    time_s = np.arange(300) / 30.0
    tracks = Tracks.empty(time_s)
    # 5 s two pixels inside the centre square (next to the right arm), then 5 s deep in that arm
    tracks.position[:150, 0, 0] = [333.0, 240.0]
    tracks.position[150:, 0, 0] = [420.0, 240.0]
    tracks.state[:] = 1
    rule = ZoneRule(entry_depth_cm=0.0)
    definition = replace(elevated_plus_maze(), zone_rule=rule)
    moved = shifted(arena, -3.0, 0.0)
    assert moved.zones["centre"][:, 0].max() == pytest.approx(332.0) and moved.px_per_cm == arena.px_per_cm
    out = shift_sensitivity(tracks, arena, definition, start_s=0.0, duration_s=10.0, shift_px=3.0)
    assert out["centre_time"]["value"] == pytest.approx(5.0, abs=0.04)
    # moved 3 px to the left, the first position falls in the arm: no centre time at all
    assert out["centre_time"]["min"] == pytest.approx(0.0, abs=0.04)
    assert out["centre_time"]["max"] == pytest.approx(5.0, abs=0.04)
    assert out["open_time"]["max"] == pytest.approx(10.0, abs=0.04)
    assert out["open_entries"]["value"] == 1 and out["open_entries"]["min"] == 0
    assert out["closed_time"] == {"value": 0.0, "min": 0.0, "max": 0.0}


def test_centre_counted_with_the_body_centre_on_it_beside_the_entry_rule():
    """The entry rule keeps an animal 1.5 cm into an arm in the centre, and one 1 cm back on the square
    in the arm it came from; the second centre time counts the square frame by frame."""
    xy = np.array([(200, 200)] * 10 + [(245, 200)] * 10 + [(300, 200)] * 10 + [(220, 200)] * 20, float)
    res = compute_assay(make_tracks(xy), maze(), exact())
    assert res.value("centre_time") == pytest.approx(2.0)  # on the square, then 1.5 cm into the arm
    assert res.value("centre_time_on") == pytest.approx(3.0)  # on the square: first and last stretches
    assert res.value("open_time") == pytest.approx(3.0)
