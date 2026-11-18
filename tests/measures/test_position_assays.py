"""Open field, zero maze and light/dark box: arenas and measures checked against answers worked
out by hand on scripted paths (10 frames per second, 10 pixels per cm, no smoothing)."""

import math
from dataclasses import replace

import numpy as np
import pytest

from vole.arena import Arena, light_dark_box, open_field, zero_maze
from vole.measures import BUILT_IN, MotionRule, ZoneRule, assign_zones, compute_assay
from vole.measures import light_dark_box as ldb_definition
from vole.measures import open_field as of_definition
from vole.measures import zero_maze as zm_definition
from vole.measures.engine import AssayDefinition
from vole.tracks import FrameState, Tracks

EXACT = MotionRule(smoothing_window_s=0.0, min_step_cm=0.0)


def make_tracks(xy: np.ndarray, fps: float = 10.0) -> Tracks:
    tr = Tracks.empty(np.arange(len(xy)) / fps)
    ok = np.isfinite(xy[:, 0])
    tr.position[:, 0, 0] = xy
    tr.state[:, 0] = np.where(ok, FrameState.GOOD, FrameState.NOT_FOUND)
    return tr


def exact(defn: AssayDefinition) -> AssayDefinition:
    return replace(defn, duration_s=None, motion_rule=EXACT)


def zone_of(arena: Arena, x: float, y: float) -> str | None:
    tr = make_tracks(np.array([[x, y]], float))
    return assign_zones(tr, arena, ZoneRule(entry_depth_cm=0.0)).zone_name(0)


# ---------------------------------------------------------------- open field
def square_field(share: float = 0.25) -> Arena:
    return open_field([(100, 100), (500, 100), (500, 500), (100, 500)], centre_share=share, side_cm=40.0)


def test_open_field_zones_and_scale():
    a = square_field(0.25)
    assert a.px_per_cm == pytest.approx(10.0)
    np.testing.assert_allclose(a.zones["centre"].min(axis=0), [200, 200], atol=1e-6)
    np.testing.assert_allclose(a.zones["centre"].max(axis=0), [400, 400], atol=1e-6)
    assert zone_of(a, 300, 300) == "centre"
    for p in [(150, 300), (450, 450), (150, 150), (120, 120), (300, 480)]:  # incl. on the cut
        assert zone_of(a, *p) == "wall", p
    assert zone_of(a, 50, 50) is None


@pytest.mark.parametrize("share", [0.25, 0.5])
def test_open_field_centre_is_a_share_of_the_real_floor(share):
    a = square_field(share)
    from cv2 import contourArea
    centre = abs(contourArea(a.zones["centre"].astype(np.float32)))
    assert centre / 400.0**2 == pytest.approx(share, rel=1e-6)
    # the wall band covers the rest: sample a grid
    xs = np.arange(105, 500, 10.0)
    inside = sum(zone_of(a, x, y) == "centre" for x in xs for y in xs)
    assert inside / len(xs) ** 2 == pytest.approx(share, abs=0.03)


def test_open_field_perspective_keeps_the_centre_in_the_middle_of_the_real_floor():
    # a floor seen at an angle: the far (top) edge looks shorter
    a = open_field([(150, 100), (450, 100), (500, 400), (100, 400)], centre_share=0.25)
    c = a.zones["centre"]
    assert c[0, 1] > 100 and c[2, 1] < 400
    # perspective puts the centre's far edge closer to the far wall in the picture than a plain
    # scaling would: the far half of the floor looks smaller
    assert (c[0, 1] - 100) < (400 - c[2, 1])


def open_field_path() -> np.ndarray:
    pts = [(150, 300)] * 10  # 0-9 near the left wall
    pts += [(x, 300) for x in range(160, 351, 10)]  # 10-29: into the centre (boundary x=200)
    pts += [(350, 300)] * 10  # 30-39
    pts += [(x, 300) for x in range(360, 451, 10)]  # 40-49: out towards the right wall (x=400)
    pts += [(450, 300)] * 10  # 50-59
    return np.array(pts, float)


def test_open_field_measures_by_hand():
    r = compute_assay(make_tracks(open_field_path()), square_field(0.25), exact(of_definition()))
    v = r.values
    # entry 2 cm (20 px) past the edge: into the centre at x=220 (frame 16), back out at x=420 (frame 46)
    assert v["centre_entries"] == 1
    assert v["latency_centre"] == pytest.approx(1.6)
    assert v["centre_time"] == pytest.approx(3.0)
    assert v["wall_time"] == pytest.approx(3.0)
    assert v["centre_time_pct"] == pytest.approx(50.0)
    assert v["wall_time_pct"] == pytest.approx(50.0)
    assert v["distance_total"] == pytest.approx(30.0)  # 300 px
    assert v["distance_centre"] + v["distance_wall"] == pytest.approx(v["distance_total"], abs=1.0)
    assert v["distance_centre_pct"] == pytest.approx(100 * v["distance_centre"] / 30.0)
    assert v["unknown_time"] == 0
    assert v["mean_speed"] == pytest.approx(30.0 / 6.0)


def test_open_field_defaults():
    d = of_definition()
    assert d.duration_s == 600.0 and d.arena_kind == "open_field"
    assert all(m.definition for m in d.measures)
    assert BUILT_IN["open_field"]().id == "open_field"


# ---------------------------------------------------------------- zero maze
def ring() -> Arena:
    return zero_maze((300, 300), outer_radius_px=200, track_width_px=40, outer_diameter_cm=40.0)


def test_zero_maze_zones():
    a = ring()
    assert a.px_per_cm == pytest.approx(10.0)
    r = 180  # middle of the track
    for deg, name in [(0, "open_1"), (90, "closed_1"), (180, "open_2"), (270, "closed_2")]:
        t = np.radians(deg)
        assert zone_of(a, 300 + r * np.cos(t), 300 + r * np.sin(t)) == name
    assert zone_of(a, 300, 300) is None  # the middle of the ring is not floor
    assert set(a.groups["open"]) == {"open_1", "open_2"}


def test_zero_maze_measures_by_hand():
    deg = np.radians(np.arange(0, 91))  # 0..90 degrees, one per frame
    xy = np.stack([300 + 180 * np.cos(deg), 300 + 180 * np.sin(deg)], axis=1)
    r = compute_assay(make_tracks(xy), ring(), exact(zm_definition()))
    v = r.values
    # the boundary is the 45 degree diagonal; 20 px past it at radius 180 is 45 + asin(20/180) = 51.4 deg
    assert v["closed_entries"] == 1 and v["open_entries"] == 0
    assert v["open_time"] == pytest.approx(5.2)  # frames 0-51
    assert v["closed_time"] == pytest.approx(3.9)  # frames 52-90
    assert v["open_time_pct"] == pytest.approx(100 * 5.2 / 9.1)
    assert math.isnan(v["latency_open"])  # started in an open quarter and never re-entered one
    assert v["distance_total"] == pytest.approx(180 * np.pi / 2 / 10, rel=1e-3)


# ---------------------------------------------------------------- light/dark box
def box() -> Arena:
    return light_dark_box([(0, 0), (300, 0), (300, 100), (0, 100)], length_cm=30.0)


def test_light_dark_zones():
    a = box()
    assert a.px_per_cm == pytest.approx(10.0)
    assert zone_of(a, 100, 50) == "light" and zone_of(a, 250, 50) == "dark"
    left = light_dark_box([(0, 0), (300, 0), (300, 100), (0, 100)], dark_side="left")
    assert zone_of(left, 50, 50) == "dark" and zone_of(left, 150, 50) == "light"


def light_dark_path() -> np.ndarray:
    nan = (np.nan, np.nan)
    pts = [(100, 50)] * 10  # 0-9 in the light
    pts += [(x, 50) for x in range(110, 181, 10)]  # 10-17 to the doorway (x=180, 2 cm from it)
    pts += [nan] * 20  # 18-37: out of sight for 2 s
    pts += [(180, 50)] * 2  # 38-39: back at the doorway
    pts += [(x, 50) for x in range(170, 79, -10)]  # 40-49 away from the door
    pts += [(80, 50), (80, 50), nan, nan] + [(80, 50)] * 6  # 50-59: a short loss (0.2 s) keeps the zone
    pts += [nan] * 10  # 60-69: lost for 1 s far from the door: not the dark
    pts += [(80, 50)] * 10  # 70-79
    return np.array(pts, float)


def test_light_dark_measures_by_hand():
    r = compute_assay(make_tracks(light_dark_path()), box(), exact(ldb_definition()))
    v = r.values
    assert v["dark_time"] == pytest.approx(2.0)  # frames 18-37
    assert v["dark_entries"] == 1 and v["light_entries"] == 1 and v["transitions"] == 2
    assert v["latency_dark"] == pytest.approx(1.8)
    # the far loss: the zone is kept for the allowed 0.5 s, the rest is not accounted for
    assert 0.4 <= v["unknown_time"] <= 0.5 + 1e-9
    assert v["light_time"] + v["dark_time"] + v["unknown_time"] == pytest.approx(8.0)
    assert v["light_time_pct"] == pytest.approx(100 * v["light_time"] / 8.0)


def test_light_dark_vanishing_at_the_door_but_reappearing_far_is_not_the_dark():
    nan = (np.nan, np.nan)
    pts = [(180, 50)] * 10 + [nan] * 20 + [(50, 50)] * 10
    r = compute_assay(make_tracks(np.array(pts, float)), box(), exact(ldb_definition()))
    assert r.values["dark_time"] == 0 and r.values["dark_entries"] == 0
    assert r.values["unknown_time"] == pytest.approx(1.5)


def test_light_dark_video_ending_out_of_sight_counts_as_dark():
    nan = (np.nan, np.nan)
    pts = [(180, 50)] * 10 + [nan] * 20
    r = compute_assay(make_tracks(np.array(pts, float)), box(), exact(ldb_definition()))
    assert r.values["dark_time"] == pytest.approx(2.0)
    assert r.values["dark_entries"] == 1


def test_hidden_zone_rule_round_trips_and_needs_a_scale():
    d = ldb_definition()
    back = AssayDefinition.from_dict(d.to_dict())
    assert back.zone_rule.hidden_zone == "dark" and back.zone_rule.hidden_door_cm == 3.0
    unscaled = light_dark_box([(0, 0), (300, 0), (300, 100), (0, 100)])
    tr = make_tracks(np.array([(100, 50)] * 3, float))
    with pytest.raises(ValueError):
        assign_zones(tr, unscaled, ZoneRule(entry_depth_cm=0.0, hidden_zone="dark"))
    with pytest.raises(ValueError):
        assign_zones(tr, box(), ZoneRule(entry_depth_cm=0.0, hidden_zone="cellar"))


def test_light_dark_mostly_hidden_at_the_door_counts_as_dark():
    """Going under the cover the animal is seen shrinking at the door; once less than half of its
    usual body is visible it is mostly in the dark, as the body-centre rule means elsewhere.
    Frames 0-29 in the light, 30-32 at the door with 30% of the body visible, 33-52 out of sight,
    53-54 at the door with 40% visible, then 55-64 in the light at full size."""
    nan = (np.nan, np.nan)
    pts = [(100, 50)] * 30 + [(185, 50)] * 3 + [nan] * 20 + [(185, 50)] * 2 + [(100, 50)] * 10
    tr = make_tracks(np.array(pts, float))
    tr.area[:, 0] = 1000.0
    tr.area[30:33, 0] = 300.0
    tr.area[53:55, 0] = 400.0
    tr.area[33:53, 0] = np.nan
    r = compute_assay(tr, box(), exact(ldb_definition()))
    assert r.values["dark_time"] == pytest.approx(2.5)  # frames 30-54
    assert r.values["dark_entries"] == 1 and r.values["light_entries"] == 1
    # at the door at 60% of its size: not mostly hidden, so the dark starts only when it vanishes
    tr.area[30:33, 0] = 600.0
    tr.area[53:55, 0] = 600.0
    r = compute_assay(tr, box(), exact(ldb_definition()))
    assert r.values["dark_time"] == pytest.approx(2.0)


# ---------------------------------------------------------------- place preference
def cpp_box(paired: str | None = "right", cuts: tuple[float, float] = (0.4, 0.6)) -> Arena:
    from vole.arena import place_preference

    return place_preference([(0, 0), (300, 0), (300, 100), (0, 100)], cuts=cuts, length_cm=30.0,
                            paired_side=paired)


def cpp_path() -> np.ndarray:
    """10 frames a second: 2 s in the left compartment (placed there), 1 s in the centre, 4 s in
    the right, 1 s back in the left."""
    return np.array([(60, 50)] * 20 + [(150, 50)] * 10 + [(250, 50)] * 40 + [(60, 50)] * 10, float)


def test_place_preference_zones_and_roles():
    a = cpp_box()
    assert a.px_per_cm == pytest.approx(10.0)
    assert [zone_of(a, x, 50) for x in (60, 150, 250)] == ["left", "centre", "right"]
    assert a.roles == {"paired": ["right"], "unpaired": ["left"], "neutral": ["centre"]}
    two = cpp_box(cuts=(0.5, 0.5))
    assert two.zone_names == ["left", "right"] and two.roles["neutral"] == []
    assert Arena.from_dict(a.to_dict()).roles == a.roles
    with pytest.raises(ValueError):
        Arena(name="x", zones=a.zones, roles={"paired": ["kitchen"]})
    with pytest.raises(ValueError):
        cpp_box(cuts=(0.7, 0.3))


def test_place_preference_measures_by_hand():
    from vole.measures import place_preference as cpp_definition

    v = compute_assay(make_tracks(cpp_path()), cpp_box("right"), exact(cpp_definition())).values
    assert (v["left_time"], v["centre_time"], v["right_time"]) == pytest.approx((3.0, 1.0, 4.0))
    assert (v["paired_time"], v["unpaired_time"]) == pytest.approx((4.0, 3.0))
    assert v["paired_minus_unpaired"] == pytest.approx(1.0)
    assert v["paired_pct"] == pytest.approx(400.0 / 7.0)
    assert v["left_entries"] == 1 and v["right_entries"] == 1 and v["paired_entries"] == 1
    assert v["latency_paired"] == pytest.approx(3.0)
    # the other side paired: the same times, the score turned round
    w = compute_assay(make_tracks(cpp_path()), cpp_box("left"), exact(cpp_definition())).values
    assert w["paired_minus_unpaired"] == pytest.approx(-1.0) and w["latency_paired"] == pytest.approx(7.0)


def test_place_preference_without_a_paired_side_or_a_centre_leaves_those_empty():
    from vole.measures import place_preference as cpp_definition

    v = compute_assay(make_tracks(cpp_path()), cpp_box(None), exact(cpp_definition())).values
    for m in ("paired_time", "unpaired_time", "paired_minus_unpaired", "paired_pct", "paired_entries",
              "latency_paired"):
        assert math.isnan(v[m]), m
    assert v["left_time"] == pytest.approx(3.0)
    two = compute_assay(make_tracks(cpp_path()), cpp_box("right", cuts=(0.5, 0.5)), exact(cpp_definition())).values
    assert math.isnan(two["centre_time"])
    assert two["left_time"] + two["right_time"] == pytest.approx(8.0)


def test_moving_the_outline_keeps_the_paired_side():
    from vole.measures import place_preference as cpp_definition
    from vole.measures.sensitivity import shift_sensitivity, shifted

    a = cpp_box("left")
    assert shifted(a, 3, 0).roles == a.roles
    out = shift_sensitivity(make_tracks(cpp_path()), a, exact(cpp_definition()), measures=("paired_time",))
    assert out["paired_time"]["value"] == pytest.approx(3.0)


# ---------------------------------------------------------------- Barnes maze
def barnes_table():
    from vole.arena import barnes_maze

    # 100 cm across in 400 px: 4 px per cm; the target hole 45 cm right of the centre
    return barnes_maze((300, 300), 200, (480, 300), diameter_cm=100.0, target_zone_cm=5.0)


def barnes_path(escape: bool = True) -> np.ndarray:
    """10 frames a second: 2 s in the opposite quadrant, 2 s in the target quadrant away from the
    hole, 1 s at the hole, then 6 s out of sight (into the tunnel), or reappearing far away."""
    nan = (np.nan, np.nan)
    pts = [(250, 300)] * 20 + [(400, 300)] * 20 + [(470, 300)] * 10 + [nan] * 60
    if not escape:
        pts = pts[:60] + [(250, 300)] * 10  # 1 s out of sight, then seen far from the hole
    return np.array(pts, float)


def test_barnes_zones():
    a = barnes_table()
    assert a.px_per_cm == pytest.approx(4.0)
    assert zone_of(a, 400, 300) == "target" and zone_of(a, 200, 300) == "opposite"
    assert set(a.layers["target_hole"]) == {"target_hole", "away_from_target"}
    with pytest.raises(ValueError):
        from vole.arena import barnes_maze

        barnes_maze((300, 300), 200, (600, 300), diameter_cm=100.0)  # off the table


def test_barnes_measures_by_hand():
    from vole.measures import barnes_maze as barnes_definition

    v = compute_assay(make_tracks(barnes_path()), barnes_table(), exact(barnes_definition())).values
    assert v["primary_latency"] == pytest.approx(4.0)
    assert v["total_latency"] == pytest.approx(5.0)  # out of sight at the hole from 5 s to the end
    assert v["primary_path"] == pytest.approx(55.0)  # 150 + 70 px at 4 px per cm
    assert v["target_hole_time"] == pytest.approx(7.0)  # 1 s seen + 6 s in the tunnel
    assert v["target_hole_visits"] == 1
    # the quadrant is kept for the allowed 0.5 s gap after the animal vanishes, as everywhere
    assert v["target_time"] == pytest.approx(3.5) and v["opposite_time"] == pytest.approx(2.0)
    assert v["unknown_time"] == pytest.approx(5.5)
    assert v["mean_distance_target"] == pytest.approx((20 * 57.5 + 20 * 20 + 10 * 2.5) / 50)


def test_barnes_reappearing_far_from_the_hole_is_no_escape():
    from vole.measures import barnes_maze as barnes_definition

    tr = make_tracks(barnes_path(escape=False))
    v = compute_assay(tr, barnes_table(), exact(barnes_definition())).values
    assert v["total_latency"] == pytest.approx(float(tr.time_s[-1]) - 0.0)  # capped at the window
    assert v["primary_latency"] == pytest.approx(4.0)


# ---------------------------------------------------------------- T-maze
def t_arena():
    from vole.arena import t_maze

    # junction square 40 px at (300, 200); goal arms 100 px left and right, stem 150 px down; 4 px/cm
    return t_maze((300, 200), {"left": 100, "right": 100, "down": 150}, 40, arm_length_cm=25.0)


def test_t_maze_zones():
    a = t_arena()
    assert a.px_per_cm == pytest.approx(4.0)
    assert [zone_of(a, x, y) for x, y in ((300, 300), (300, 200), (230, 200), (370, 200))] == [
        "start", "centre", "arm_l", "arm_r"]
    from vole.arena import t_maze

    turned = t_maze((300, 200), {"left": 100, "right": 100, "down": 150}, 40, rotation_deg=180.0)
    assert zone_of(turned, 300, 100) == "start" and zone_of(turned, 370, 200) == "arm_l"


def t_definition():
    """The T-maze definition with the body-centre rule (no outline in these tracks)."""
    from vole.measures import t_maze_alternation

    d = exact(t_maze_alternation())
    return replace(d, zone_rule=ZoneRule(point="body_centre", entry_depth_cm=0.0, max_gap_s=0.5))


def t_path() -> np.ndarray:
    """10 frames a second: 1 s in the start arm, 1 s at the junction, 2 s in the right arm, back through the
    junction (1 s), 1 s in the left arm, 1 s at the junction, 1 s in the right arm."""
    return np.array([(300, 300)] * 10 + [(300, 200)] * 10 + [(380, 200)] * 20 + [(300, 200)] * 10
                    + [(220, 200)] * 10 + [(300, 200)] * 10 + [(380, 200)] * 10, float)


def test_t_maze_measures_by_hand():
    r = compute_assay(make_tracks(t_path()), t_arena(), t_definition())
    v = r.values
    assert r.texts["choice"] == "R" and r.texts["goal_sequence"] == "RLR"
    assert v["choice_latency"] == pytest.approx(2.0)
    assert v["goal_entries"] == 3 and v["goal_alternations"] == 2
    assert v["goal_alternation_pct"] == pytest.approx(100.0)
    assert (v["right_time"], v["left_time"], v["centre_time"], v["start_time"]) == pytest.approx((3.0, 1.0, 3.0, 1.0))


def test_t_maze_without_a_choice_leaves_it_empty():
    path = np.array([(300, 300)] * 10 + [(300, 200)] * 10, float)
    r = compute_assay(make_tracks(path), t_arena(), t_definition())
    assert r.texts["choice"] == "" and math.isnan(r.values["choice_latency"])


def test_alternation_over_trials():
    from vole.measures.trials import trial_alternation

    # d'Isa et al. (2021): a sample run, then six choice runs
    out = trial_alternation(["L", "R", "L", "L", "R", "L", "R"])
    assert out["scored"] == 6 and out["alternations"] == 5
    assert out["alternation_pct"] == pytest.approx(100 * 5 / 6) and out["choices"] == "L R L L R L R"
    gap = trial_alternation(["L", "", "R", "L"])  # a run without a choice breaks the chain
    assert gap["scored"] == 1 and gap["no_choice"] == 1 and gap["choices"] == "L - R L"
    assert math.isnan(trial_alternation(["L"])["alternation_pct"])


def test_a_choice_after_the_time_limit_counts_as_no_choice():
    from vole.measures.trials import trial_alternation

    # sample limit 60 s, choice limit 180 s (d'Isa et al. 2021)
    out = trial_alternation(["L", "R", "L", "R"], [61.0, 20.0, 179.0, 181.0])
    assert out["over_limit"] == 2 and out["choices"] == "- R L -" and out["no_choice"] == 2
    assert out["scored"] == 1 and out["alternations"] == 1 and math.isnan(out["alternation_pct_complete"])
    ok = trial_alternation(["L", "R"], [59.0, 180.0])
    assert ok["over_limit"] == 0 and ok["alternation_pct_complete"] == pytest.approx(100.0)
    free = trial_alternation(["L", "R"], [500.0, 500.0], sample_limit_s=None, choice_limit_s=None)
    assert free["over_limit"] == 0 and free["scored"] == 1
