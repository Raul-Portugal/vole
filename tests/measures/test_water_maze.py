"""Water maze: the pool, its quadrants and layers, and the measures, checked against answers worked
out by hand on a scripted swim (10 frames per second, 10 pixels per cm, no smoothing)."""

import math
from dataclasses import replace

import cv2
import numpy as np
import pytest

from vole.arena import Arena, water_maze
from vole.measures import (
    BUILT_IN,
    MotionRule,
    ZoneRule,
    assign_zones,
    compute_assay,
    frame_durations,
)
from vole.measures import water_maze as wm_definition
from vole.measures.engine import AssayDefinition, MeasureSpec
from vole.tracks import FrameState, Tracks

EXACT = MotionRule(smoothing_window_s=0.0, min_step_cm=0.0)
POOL = ((500.0, 500.0), 500.0)  # centre and radius in pixels: a 100 cm pool, 10 px per cm
PLATFORM = (750.0, 500.0)  # 25 cm right of the centre: the target quadrant is the right-hand one


def pool() -> Arena:
    return water_maze(*POOL, PLATFORM, pool_diameter_cm=100.0)


def make_tracks(xy: np.ndarray, fps: float = 10.0) -> Tracks:
    tr = Tracks.empty(np.arange(len(xy)) / fps)
    tr.position[:, 0, 0] = xy
    tr.state[:, 0] = np.where(np.isfinite(xy[:, 0]), FrameState.GOOD, FrameState.NOT_FOUND)
    return tr


def zone_of(arena: Arena, x: float, y: float) -> str | None:
    return assign_zones(make_tracks(np.array([[x, y]])), arena, ZoneRule(entry_depth_cm=0.0)).zone_name(0)


def test_quadrants_are_quarters_centred_on_the_platform():
    a = pool()
    assert a.px_per_cm == pytest.approx(10.0)
    areas = [abs(cv2.contourArea(a.zones[q].astype(np.float32))) for q in a.zone_names]
    assert np.allclose(areas, areas[0], rtol=1e-6)
    assert sum(areas) == pytest.approx(math.pi * 500**2, rel=1e-3)
    assert zone_of(a, *PLATFORM) == "target"
    assert zone_of(a, 500, 900) == "adjacent_1"  # below: next clockwise on screen
    assert zone_of(a, 150, 500) == "opposite"
    assert zone_of(a, 500, 100) == "adjacent_2"
    assert zone_of(a, 1100, 500) is None  # outside the pool
    # the target quadrant follows the platform
    b = water_maze(*POOL, (500.0, 300.0), pool_diameter_cm=100.0)
    assert zone_of(b, 500, 200) == "target" and zone_of(b, 500, 800) == "opposite"


def test_layers_overlap_the_quadrants_and_survive_a_file():
    a = pool()
    plat, wall = a.layer_arena("platform"), a.layer_arena("wall")
    assert zone_of(plat, 760, 500) == "platform" and zone_of(plat, 810, 500) == "away_from_platform"
    assert zone_of(wall, 500, 860) == "wall_band" and zone_of(wall, 500, 840) == "open_water"
    assert zone_of(wall, 500, 500) == "open_water" and zone_of(plat, 500, 500) == "away_from_platform"
    b = Arena.from_dict(a.to_dict())
    assert set(b.layers) == {"platform", "near_platform", "wall"}
    np.testing.assert_allclose(b.layers["platform"]["platform"], a.layers["platform"]["platform"], atol=0.01)
    assert b.layer_of("wall_band") == "wall" and b.layer_of("target") is None


def test_a_platform_near_the_wall_is_cut_to_the_pool_and_names_cannot_clash():
    a = water_maze(*POOL, (950.0, 500.0), pool_diameter_cm=100.0)  # 5 cm from the edge
    near = a.layers["near_platform"]["near_platform"]
    assert np.hypot(near[:, 0] - 500, near[:, 1] - 500).max() <= 500.0 + 1e-6
    with pytest.raises(ValueError):
        water_maze(*POOL, (1010.0, 500.0), pool_diameter_cm=100.0)
    with pytest.raises(ValueError):
        Arena(name="x", zones={"a": [(0, 0), (1, 0), (0, 1)]}, layers={"l": {"a": [(0, 0), (1, 0), (0, 1)]}})


def scripted_swim() -> np.ndarray:
    """Down the left of the target's edge, along the middle to the platform, a rest on it, then on
    to the wall beyond it:
    frames 0-40: (535, 900) up to (535, 500), 10 px a frame;
    41-61: (545, 500) to (745, 500); 62-81: still at (745, 500), on the platform;
    82-101: (755, 500) to (945, 500); 102-119: still at (945, 500), against the wall."""
    pts = [(535.0, 900.0 - 10 * k) for k in range(41)]
    pts += [(535.0 + 10 * j, 500.0) for j in range(1, 22)]
    pts += [(745.0, 500.0)] * 20
    pts += [(755.0 + 10 * m, 500.0) for m in range(20)]
    pts += [(945.0, 500.0)] * 18
    assert len(pts) == 120
    return np.array(pts)


def exact() -> AssayDefinition:
    return replace(wm_definition(), duration_s=None, motion_rule=EXACT)


def test_water_maze_measures_by_hand():
    xy = scripted_swim()
    tracks = make_tracks(xy)
    r = compute_assay(tracks, pool(), exact())
    v = r.values
    # quadrant: angle 45 degrees at y = 535, so frames 0-36 (y >= 540) are below the target's edge
    assert v["target_time"] == pytest.approx(8.3)
    assert v["adjacent_time"] == pytest.approx(3.7) and v["opposite_time"] == 0.0
    assert v["target_pct"] == pytest.approx(100 * 8.3 / 12.0)
    # the platform (5 cm radius round x = 750) is reached at x = 705, frame 57, and left at x = 805
    assert v["escape_latency"] == pytest.approx(5.7)
    assert v["path_to_platform"] == pytest.approx(57.0)  # 57 steps of 1 cm
    assert v["platform_crossings"] == 1
    # within 20 cm of the platform from x = 555 (frame 42) to the end
    assert v["near_platform_time"] == pytest.approx(7.8)
    # within 15 cm of the edge: frames 0-5 and from x = 855 (frame 92) on
    assert v["wall_time"] == pytest.approx(3.4) and v["wall_pct"] == pytest.approx(100 * 3.4 / 12.0)
    assert v["distance_total"] == pytest.approx(81.0)  # 40 + 21 + 20 steps of 1 cm
    assert v["mean_speed"] == pytest.approx(81.0 / 12.0)
    d = np.hypot(xy[:, 0] - 750.0, xy[:, 1] - 500.0) / 10.0
    dt = frame_durations(tracks.time_s)
    assert v["mean_distance_platform"] == pytest.approx(float((d * dt).sum() / dt.sum()), rel=1e-4)
    assert v["cumulative_distance_platform"] == pytest.approx(float((d * dt).sum()), rel=1e-4)
    assert v["unknown_time"] == 0.0


def test_a_mouse_that_never_finds_the_platform_gets_the_trials_length():
    xy = scripted_swim()[:50]  # stops at (625, 500), never on the platform
    r = compute_assay(make_tracks(xy), pool(), replace(wm_definition(), motion_rule=EXACT, duration_s=4.0))
    assert r.values["escape_latency"] == pytest.approx(4.0) and r.values["platform_crossings"] == 0
    assert r.values["path_to_platform"] == pytest.approx(r.values["distance_total"])
    # the probe's mean distance leaves out the frames without a position
    xy2 = xy.copy()
    xy2[10:20] = np.nan
    r2 = compute_assay(make_tracks(xy2), pool(), replace(wm_definition(), motion_rule=EXACT, duration_s=None,
                                                         zone_rule=replace(wm_definition().zone_rule, max_gap_s=0.0)))
    keep = np.isfinite(xy2[:, 0])
    d = np.hypot(xy2[keep, 0] - 750.0, xy2[keep, 1] - 500.0) / 10.0
    assert r2.values["mean_distance_platform"] == pytest.approx(float(d.mean()), rel=1e-4)


def test_the_definition_survives_a_file_and_rejects_nonsense():
    d = wm_definition()
    assert AssayDefinition.from_dict(d.to_dict()) == d and BUILT_IN["water_maze"]() == d
    assert all(m.definition for m in d.measures) and d.duration_s == 60.0
    with pytest.raises(ValueError):
        MeasureSpec("x", "x", "mean_distance", "cm", "x")  # about which place?
    with pytest.raises(ValueError):
        MeasureSpec("x", "x", "entries", "count", "x", ("platform",), options=("capped",))
    with pytest.raises(ValueError):  # zones of different layers in one measure
        compute_assay(make_tracks(scripted_swim()), pool(),
                      replace(d, measures=[MeasureSpec("x", "x", "time_in", "s", "x", ("platform", "wall_band"))]))


def test_moving_the_outline_moves_the_layers_too():
    from vole.measures.sensitivity import shift_sensitivity, shifted

    a = shifted(pool(), 3.0, -2.0)
    np.testing.assert_allclose(a.layers["platform"]["platform"], pool().layers["platform"]["platform"] + [3.0, -2.0])
    out = shift_sensitivity(make_tracks(scripted_swim()), pool(), exact(), measures=("escape_latency", "wall_time"))
    assert out["escape_latency"]["value"] == pytest.approx(5.7)
    assert out["escape_latency"]["min"] <= 5.7 <= out["escape_latency"]["max"]
