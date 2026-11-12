"""Tests for the synthetic video generator: the truth must describe exactly what was drawn."""

from __future__ import annotations

from dataclasses import replace

import av
import cv2
import numpy as np
import pytest

from vole.synth import (
    ArenaSpec,
    Conditions,
    Drift,
    Glare,
    Gradient,
    Hand,
    MouseSpec,
    Occluder,
    Reflection,
    Scenario,
    SceneRenderer,
    Shadow,
    Tether,
    load_scenario,
    render_scenario,
    standard_scenarios,
)
from vole.tracks import BODY_CENTRE, NOSE, TAIL_BASE, FrameState, load_tracks

SCENARIOS = standard_scenarios()


@pytest.fixture(scope="module")
def rendered(tmp_path_factory):
    """Render a handful of scenarios once for the whole module."""
    out = tmp_path_factory.mktemp("synth")
    names = ["standard_open_field", "standard_plus_maze", "standard_y_maze", "two_animals",
             "dropped_frames", "absent_with_hand", "occluders"]
    return {n: render_scenario(SCENARIOS[n], out / n) for n in names}


def decode(path):
    """Grey frames and their timestamps in seconds, read straight from the file."""
    frames, times = [], []
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        for f in c.decode(s):
            frames.append(f.to_ndarray(format="gray"))
            times.append(float(f.pts * s.time_base))
    return frames, np.array(times) - times[0]


def inside(poly: np.ndarray, x: float, y: float) -> bool:
    """Even-odd ray casting, independent of OpenCV."""
    n, hit = len(poly), False
    for i in range(n):
        (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            hit = not hit
    return hit


# ---------------------------------------------------------------------- truth
@pytest.mark.parametrize("name", ["standard_open_field", "standard_plus_maze",
                                  "standard_y_maze", "two_animals"])
def test_truth_is_valid_and_plausible(rendered, name):
    res = rendered[name]
    tr = res.truth
    tr.validate()
    assert load_tracks(res.truth_path).n_frames == tr.n_frames
    floor = SceneRenderer(SCENARIOS[name]).arena.floor
    for i in range(tr.n_individuals):
        c, nose, tail = (tr.point(k, i) for k in (BODY_CENTRE, NOSE, TAIL_BASE))
        assert np.all(tr.state[:, i] == FrameState.GOOD)
        assert all(any(inside(p, x, y) for p in floor) for x, y in c[::3])
        # nose and tail base lie on opposite sides of the body centre
        assert np.all(np.sum((nose - c) * (tail - c), axis=1) < 0)
        # heading changes smoothly between frames
        d = np.angle(np.exp(1j * np.diff(tr.orientation[:, i].astype(np.float64))))
        assert np.abs(d).max() < 0.6
        # body length in a plausible range for a 9 cm mouse
        assert np.all(np.hypot(*(nose - tail).T) / res.px_per_cm > 5)
        assert np.all(tr.area[:, i] > 0) and np.all(tr.width[:, i] < tr.length[:, i])
        m = cv2.moments(tr.outlines.get(5, i))
        assert np.allclose([m["m10"] / m["m00"], m["m01"] / m["m00"]], c[5], atol=1e-2)
        assert m["m00"] == pytest.approx(float(tr.area[5, i]), rel=1e-4)
    speed = res.extras["speed_cm_s"]
    assert np.nanmax(speed) > 5  # it does walk
    assert np.mean(speed < 0.5) > 0.05  # and it does pause


def test_maze_animal_visits_arms_through_the_centre(rendered):
    for name in ("standard_plus_maze", "standard_y_maze"):
        zones = rendered[name].extras["zone"][:, 0]
        centre = list(rendered[name].zones).index("centre")
        assert np.all(zones >= 0)  # always on the maze
        moved = zones[1:] != zones[:-1]
        # arms touch only the centre, so every zone change goes into or out of it
        assert np.all((zones[1:][moved] == centre) | (zones[:-1][moved] == centre))


def test_zone_extras_match_point_in_polygon(rendered):
    for res in rendered.values():
        polys = list(res.zones.values())
        c = res.truth.point(BODY_CENTRE, 0)
        for row in range(0, res.truth.n_frames, 7):
            x, y = c[row]
            want = -1 if np.isnan(x) else next(
                (k for k, p in enumerate(polys) if inside(p, x, y)), -1)
            assert res.extras["zone"][row, 0] == want


def test_preset_zone_names():
    assert list(SceneRenderer(SCENARIOS["standard_plus_maze"]).arena.zones) == [
        "open_north", "open_south", "closed_east", "closed_west", "centre"]
    assert list(SceneRenderer(SCENARIOS["standard_y_maze"]).arena.zones) == [
        "arm_a", "arm_b", "arm_c", "centre"]
    of = SceneRenderer(SCENARIOS["standard_open_field"]).arena
    assert list(of.zones) == ["centre", "periphery"]
    cx, cy = np.mean(of.zones["centre"], axis=0)
    assert of.zone_index(cx, cy) == 0 and not inside(of.zones["periphery"], cx, cy)
    # plus-maze closed arms are darker than open arms
    pm = SceneRenderer(SCENARIOS["standard_plus_maze"]).arena
    def mean_in(name):
        x, y = np.mean(pm.zones[name], axis=0).round().astype(int)
        return pm.background[y - 3 : y + 4, x - 3 : x + 4].mean()
    assert mean_in("closed_east") < mean_in("open_north") - 30


# ---------------------------------------------------------------------- determinism
def test_same_scenario_gives_identical_truth_and_frames(tmp_path):
    sc = replace(SCENARIOS["two_animals"], duration_s=3.0)
    a = render_scenario(sc, tmp_path / "a")
    b = render_scenario(sc, tmp_path / "b")
    for field in ("time_s", "position", "orientation", "area", "length", "width", "state"):
        assert np.array_equal(getattr(a.truth, field), getattr(b.truth, field), equal_nan=True)
    assert np.array_equal(a.truth.outlines.points, b.truth.outlines.points)
    r1, r2 = SceneRenderer(sc), SceneRenderer(sc)
    for k in (0, 1, 50):
        assert np.array_equal(r1.render(k).image, r2.render(k).image)
    other = SceneRenderer(replace(sc, seed=sc.seed + 1))
    assert not np.array_equal(r1.render(50).image, other.render(50).image)


def test_scenario_json_round_trip(rendered):
    for name, res in rendered.items():
        assert load_scenario(res.scenario_path) == SCENARIOS[name]


# ---------------------------------------------------------------------- what was drawn
def test_truth_centre_matches_drawn_body(rendered):
    """Centroid of the dark blob in the decoded video, tail removed, sits on the truth."""
    res = rendered["standard_open_field"]
    bg = cv2.imread(str(res.background_path), cv2.IMREAD_GRAYSCALE).astype(np.int16)
    frames, _ = decode(res.video_path)
    c = res.truth.point(BODY_CENTRE, 0)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    errors = []
    for t in range(0, len(frames), 5):
        mask = ((bg - frames[t].astype(np.int16)) > 45).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        n, labels, stats, cents = cv2.connectedComponentsWithStats(mask)
        big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        errors.append(np.hypot(*(cents[big] - c[t])))
    print(f"mean centre error {np.mean(errors):.3f} px")
    assert np.mean(errors) < 1.0, np.mean(errors)


def test_dropped_frames_leave_gaps_in_file_timestamps(rendered):
    res = rendered["dropped_frames"]
    frames, times = decode(res.video_path)
    assert len(frames) == res.truth.n_frames
    assert np.array_equal(times, res.truth.time_s)
    assert np.array_equal(res.truth.frame, np.arange(len(frames)))
    steps = np.round(np.diff(times) * 30).astype(int)
    assert steps.min() == 1 and steps.max() >= 2
    assert np.allclose(np.diff(times) * 30, steps)
    sc = SCENARIOS["dropped_frames"]
    assert len(frames) + int(np.sum(steps - 1)) == sc.n_nominal_frames
    # also true for a video with nothing dropped
    clean = rendered["standard_open_field"]
    assert np.array_equal(decode(clean.video_path)[1], clean.truth.time_s)


def test_absent_at_start_is_not_found(rendered):
    res = rendered["absent_with_hand"]
    tr = res.truth
    early = tr.time_s < SCENARIOS["absent_with_hand"].conditions.absent_s - 1e-9
    assert early.sum() > 100
    assert np.all(tr.state[early, 0] == FrameState.NOT_FOUND)
    assert np.all(np.isnan(tr.position[early]))
    assert np.all(tr.state[~early, 0] == FrameState.GOOD)
    assert np.all(res.extras["zone"][early, 0] == -1)
    assert np.all(res.extras["visible_fraction"][early, 0] == 0)


def test_occluders_lower_visible_fraction(rendered):
    vis = rendered["occluders"].extras["visible_fraction"][:, 0]
    assert vis.min() < 0.9 and vis.max() == pytest.approx(1.0, abs=1e-3)


def test_two_animals_overlap_extra(rendered):
    ov = rendered["two_animals"].extras["overlap"]
    assert ov.shape == (rendered["two_animals"].truth.n_frames, 2)
    assert np.all((ov >= 0) & (ov <= 1))


def test_crossing_animals_overlap():
    sc = Scenario(name="cross", duration_s=0.2, animals=(
        MouseSpec(name="a", start_px=(320, 240)), MouseSpec(name="b", start_px=(322, 242))))
    r = SceneRenderer(sc).render(0)
    assert np.all(r.overlap > 0.2)


# ---------------------------------------------------------------------- conditions
BASE = Scenario(name="base", duration_s=4.0, seed=5)
K = 60  # a frame two seconds in


def _pair(conditions: Conditions, k: int = K, **changes):
    plain = SceneRenderer(replace(BASE, **changes))
    hard = SceneRenderer(replace(BASE, conditions=conditions, **changes))
    return plain, hard, plain.render(k).image.astype(float), hard.render(k).image.astype(float)


def test_glare_brightens_its_patch_only():
    _, _, a, b = _pair(Conditions(glare=Glare(centre_px=(200, 150), radius_px=30, peak=80)))
    assert (b - a)[145:156, 195:206].mean() > 30
    assert np.abs(b - a)[400:, 500:].max() == 0


def test_low_contrast_has_requested_grey_difference():
    plain = SceneRenderer(replace(BASE, animals=(MouseSpec(contrast=-4.0),)))
    img = plain.render(K).image.astype(float)
    a = plain.animals[0]
    mask = np.zeros(img.shape, np.uint8)
    cv2.fillPoly(mask, [np.round(a.body.outline[K]).astype(np.int32)], 1)
    mask = cv2.erode(mask, np.ones((5, 5), np.uint8)).astype(bool)
    diff = (img - plain.arena.background)[mask].mean()
    assert diff == pytest.approx(-4.0, abs=1.0)


def test_light_on_dark_animal_is_brighter():
    sc = SCENARIOS["light_on_dark"]
    r = SceneRenderer(sc)
    img = r.render(K).image.astype(float)
    x, y = r.animals[0].body.centre[K].round().astype(int)
    assert img[y, x] > r.arena.background[y, x] + 80


def test_noise_has_requested_sigma():
    _, _, a, b = _pair(Conditions(noise_sigma=6.0))
    assert np.std(b - a) == pytest.approx(6.0, rel=0.1)


def test_drift_and_flicker_change_overall_brightness():
    _, _, a, b = _pair(Conditions(drift=Drift(amplitude=0.2, period_s=8.0)), k=60)
    assert b.mean() / a.mean() == pytest.approx(1.2, abs=0.02)  # t = 2 s: a quarter period
    _, hard, a, _ = _pair(Conditions(flicker_sigma=0.05))
    ratios = [hard.render(k).image.mean() / SceneRenderer(BASE).render(k).image.mean()
              for k in (10, 20, 30, 40)]
    assert np.std(ratios) > 0.01


def test_gradient_brightens_one_side():
    _, _, a, b = _pair(Conditions(gradient=Gradient(strength=0.3, angle_deg=0.0)))
    ratio = b / np.maximum(a, 1)
    assert ratio[:, 120:140].mean() < 0.85 and ratio[:, 500:520].mean() > 1.15


def test_shadow_darkens_beside_the_animal():
    plain, _, a, b = _pair(Conditions(shadow=Shadow(offset_cm=(1.5, 1.5), strength=0.5)))
    assert (b - a).min() < -40
    assert (b - a).max() <= 1
    ys, xs = np.nonzero(b - a < -20)
    c = plain.animals[0].body.centre[K]
    assert np.hypot(xs.mean() - c[0], ys.mean() - c[1]) < 6 * plain.arena.px_per_cm


def test_tether_draws_a_dark_line_to_the_anchor():
    _, _, a, b = _pair(Conditions(tether=Tether(anchor_px=(330, 12))))
    assert b[8:17, 325:336].min() < 35  # near the anchor
    assert (b - a).min() < -80  # over the floor
    assert (b - a).max() <= 1


def test_occluder_covers_its_polygon():
    occ = Occluder(polygon=((100, 100), (200, 100), (200, 200), (100, 200)), grey=33)
    _, hard, _, b = _pair(Conditions(occluders=(occ,)))
    assert np.all(b[110:190, 110:190] == 33)


def test_reflection_appears_beyond_the_wall():
    sc = replace(BASE, animals=(MouseSpec(start_px=(330, 52), motionless_fraction=0.9),))
    plain, hard, a, b = _pair(Conditions(reflection=Reflection(strength=0.5)), k=2,
                              animals=sc.animals)
    diff = np.abs(b - a)
    assert diff.max() > 5
    off_floor = plain.arena.floor_mask == 0
    assert diff[~off_floor].max() == 0 and diff[off_floor].max() > 5


def test_hand_enters_while_animal_absent():
    cond = Conditions(absent_s=3.0, hand=Hand())
    _, hard, a, b = _pair(cond, k=45)  # 1.5 s: the hand is fully in
    assert np.mean(np.abs(b - a) > 20) > 0.05
    before = hard.render(2).image - hard.arena.background  # the hand is not in yet
    assert np.abs(before).max() <= 0.5 + 1e-3


def test_long_still_bout():
    sc = replace(BASE, duration_s=10.0, animals=(MouseSpec(long_still_fraction=0.7),))
    r = SceneRenderer(sc)
    still = r.animals[0].speed_cm_s < 2.0  # the head still moves a little
    run = max(len(s) for s in "".join("1" if s else "0" for s in still).split("0"))
    assert run / sc.fps > 0.6 * sc.duration_s


def test_custom_arena_from_a_picture(tmp_path):
    bg = np.full((240, 320), 60, np.uint8)
    bg[40:200, 60:260] = 190
    floor = [((60, 40), (259, 40), (259, 199), (60, 199))]
    zones = {"left": ((60, 40), (160, 40), (160, 199), (60, 199)),
             "right": ((160, 40), (259, 40), (259, 199), (160, 199))}
    arena = ArenaSpec.custom(bg, floor, zones, px_per_cm=5.0)
    sc = Scenario(name="custom", width=320, height=240, duration_s=3.0, arena=arena)
    res = render_scenario(sc, tmp_path)
    res.truth.validate()
    assert set(np.unique(res.extras["zone"])) <= {0, 1}
    again = load_scenario(res.scenario_path)
    assert np.array_equal(cv2.imread(again.arena.background, 0), bg)
