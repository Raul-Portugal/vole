"""The open field, light/dark box and zero maze fits, and the session with those tests chosen."""

from __future__ import annotations

import math

import numpy as np
import pytest

from vole.app.arena_fit import (
    FIT_CLASSES,
    LightDarkFit,
    OpenFieldFit,
    WaterMazeFit,
    ZeroMazeFit,
    default_fit,
    fit_from_dict,
    load_fit,
)
from vole.app.assays import ASSAYS
from vole.arena import light_dark_box, open_field, water_maze, zero_maze
from vole.measures import BUILT_IN

SKEWED = [(110.0, 80.0), (520.0, 95.0), (560.0, 430.0), (90.0, 410.0)]


@pytest.mark.parametrize("kind", ["open_field", "light_dark", "zero_maze", "water_maze"])
def test_default_fit_is_inside_the_picture_and_has_no_scale(kind):
    fit = default_fit(kind, 640, 480)
    arena = fit.to_arena()
    for poly in arena.zones.values():
        assert poly[:, 0].min() >= 0 and poly[:, 0].max() <= 640
        assert poly[:, 1].min() >= 0 and poly[:, 1].max() <= 480
    assert fit.px_per_cm is None


@pytest.mark.parametrize("kind", ["open_field", "light_dark", "zero_maze", "water_maze"])
def test_every_new_test_is_offered_with_a_fit_of_its_kind(kind):
    assay = next(a for a in ASSAYS.values() if a.kind == kind)
    assert BUILT_IN[assay.id]().arena_kind == kind
    assert kind in FIT_CLASSES
    zones = default_fit(kind, 640, 480).to_arena().groups
    assert set(assay.zone_words) == set(zones)  # every place scored by hand is a zone group
    measure_ids = {m.id for m in BUILT_IN[assay.id]().measures}
    assert set(assay.shift_measures) <= measure_ids
    assert set(assay.rule_measures) <= measure_ids and len(assay.rule_measures) == 3


def test_open_field_fit_gives_the_template_arena():
    fit = OpenFieldFit(corners=SKEWED, centre_share=0.25, side_cm=40.0)
    a, b = fit.to_arena(), open_field(SKEWED, centre_share=0.25, side_cm=40.0)
    for name in b.zones:
        np.testing.assert_allclose(a.zones[name], b.zones[name])
    assert a.px_per_cm == pytest.approx(b.px_per_cm)
    assert fit.px_per_cm == pytest.approx(b.px_per_cm)


def test_light_dark_fit_gives_the_template_arena_and_the_door_sits_on_the_wall():
    fit = LightDarkFit(corners=SKEWED, dark_share=0.4, dark_side="left", length_cm=45.0)
    a, b = fit.to_arena(), light_dark_box(SKEWED, dark_share=0.4, dark_side="left", length_cm=45.0)
    for name in b.zones:
        np.testing.assert_allclose(a.zones[name], b.zones[name])
    door = np.array(fit.handles()["door"])
    # the door handle is on the shared edge of the two compartments
    assert abs(a.signed_distance("light", door[None])[0]) < 1e-3
    assert abs(a.signed_distance("dark", door[None])[0]) < 1e-3


def test_dragging_the_door_sets_the_dark_share_and_swapping_keeps_the_wall():
    fit = LightDarkFit(corners=[(0, 0), (300, 0), (300, 200), (0, 200)])
    fit.drag("door", 150.0, 37.0)  # half way along: dark takes half
    assert fit.dark_share == pytest.approx(0.5)
    fit.drag("door", 240.0, 100.0)
    assert fit.dark_share == pytest.approx(0.2)
    before = fit.door_line()
    fit.swap_sides()
    assert fit.dark_side == "left" and fit.dark_share == pytest.approx(0.8)
    np.testing.assert_allclose(fit.door_line(), before)
    dark = fit.to_arena().zones["dark"]
    assert dark[:, 0].min() == pytest.approx(0.0)  # the dark compartment is now on the left
    fit.drag("door", 1000.0, 100.0)  # far beyond the floor: held inside it
    assert 0.05 <= fit.dark_share <= 0.95


def test_a_corner_moves_alone_and_a_folding_drag_is_refused():
    fit = OpenFieldFit(corners=[(100, 100), (300, 100), (300, 300), (100, 300)])
    fit.drag("tr", 320.0, 90.0)
    assert fit.corners == [(100, 100), (320.0, 90.0), (300, 300), (100, 300)]
    fit.drag("tl", 400.0, 400.0)  # across the floor: it would fold over itself
    assert fit.corners[0] == (100, 100)
    fit.drag("centre", fit.centre[0] + 10, fit.centre[1] - 5)
    assert fit.corners[0] == pytest.approx((110, 95))


@pytest.mark.parametrize("fit", [
    OpenFieldFit(corners=SKEWED, centre_share=0.3, side_cm=40.0),
    LightDarkFit(corners=SKEWED, dark_share=0.3, dark_side="left", length_cm=45.0),
    ZeroMazeFit(centre=(320, 240), outer_radius_px=200, track_width_px=30, rotation_deg=12.0, y_scale=0.9,
                open_axis="vertical", diameter_cm=50.0),
])
def test_json_round_trip_and_load_refuses_another_kind(fit, tmp_path):
    path = fit.save(tmp_path / "fit.json")
    again = load_fit(path, fit.kind)
    assert again.to_dict() == fit.to_dict()
    assert fit_from_dict(fit.to_dict()).to_dict() == fit.to_dict()
    with pytest.raises(ValueError, match="plus maze"):
        load_fit(path, "plus_maze")


def test_zero_maze_fit_gives_the_template_arena_and_which_quarters_are_open():
    fit = ZeroMazeFit(centre=(320, 240), outer_radius_px=200, track_width_px=30, rotation_deg=10.0,
                      diameter_cm=50.0)
    a = fit.to_arena()
    b = zero_maze((320, 240), 200, 30, rotation_deg=10.0, outer_diameter_cm=50.0)
    for name in b.zones:
        np.testing.assert_allclose(a.zones[name], b.zones[name])
    assert fit.px_per_cm == pytest.approx(400 / 50.0)
    right_of_ring = np.array([[320 + 185, 240.0]])
    assert a.signed_distance("open_1", right_of_ring)[0] > 0
    fit.swap_open()
    a = fit.to_arena()
    assert a.signed_distance("closed_2", right_of_ring)[0] > 0 or a.signed_distance("closed_1", right_of_ring)[0] > 0
    # the boundaries between quarters do not move when the open pair changes
    assert fit.boundaries() == ZeroMazeFit(centre=(320, 240), outer_radius_px=200, track_width_px=30,
                                           rotation_deg=10.0).boundaries()


def test_zero_maze_handles_change_only_their_own_number():
    fit = ZeroMazeFit(centre=(320, 240), outer_radius_px=200, track_width_px=30, y_scale=0.8)
    for name, (x, y) in fit.handles().items():  # dragging a handle onto itself changes nothing
        before = fit.to_dict()
        fit.drag(name, x, y)
        after = fit.to_dict()
        for k in before:
            if isinstance(before[k], float):
                assert after[k] == pytest.approx(before[k], abs=1e-6), (name, k)
            else:
                assert after[k] == before[k], (name, k)
    fit.drag("outer", 320 + 250, 240)
    assert fit.outer_radius_px == pytest.approx(250) and fit.track_width_px == 30
    fit.drag("inner", 320 + 200, 240)
    assert fit.track_width_px == pytest.approx(50) and fit.outer_radius_px == pytest.approx(250)
    fit.drag("squash", 320, 240 + 200)
    assert fit.y_scale == pytest.approx(0.8)
    fit.drag("squash", 320, 240 + 1000)
    assert fit.y_scale == pytest.approx(1.5)  # held to a sensible range
    fit.y_scale = 1.0
    hx, hy = fit.ring_point(45.0 + 30.0, 300)
    fit.drag("rotation", hx, hy)
    assert fit.rotation_deg == pytest.approx(30.0)
    hx, hy = fit.ring_point(45.0 + 120.0, 300)  # quarters repeat every 180 degrees
    fit.drag("rotation", hx, hy)
    assert fit.rotation_deg == pytest.approx(-60.0)


def test_open_field_outline_has_no_cut():
    arena = open_field(SKEWED)
    lines = arena.outlines("wall")
    assert len(lines) == 1 and len(lines[0]) == 4
    np.testing.assert_allclose(lines[0], np.array(SKEWED))
    assert arena.outlines("centre")[0] is arena.zones["centre"]


def test_drawing_an_open_field_draws_no_cut_line():
    from vole.plots import draw_zones

    arena = open_field([(20, 20), (180, 20), (180, 180), (20, 180)])
    img = draw_zones(np.zeros((200, 200, 3), np.uint8), arena, fill_alpha=0.0)
    # the cut runs from the outer top-left corner to the centre's top-left corner (60, 60)
    # (centre share 0.5: margin (1 - sqrt(0.5)) / 2 of 160 = 23.4 px): its middle stays dark
    mid = (int(round((20 + 43.4) / 2)), int(round((20 + 43.4) / 2)))
    assert img[mid[1], mid[0]].sum() == 0
    assert img[20, 100].sum() > 0  # the outer edge is drawn


# ---------------------------------------------------------------------------- the session
@pytest.fixture
def session(qapp):  # noqa: ARG001
    from vole.app.session import Session

    return Session()


@pytest.mark.parametrize("assay_id", ["open_field", "zero_maze", "light_dark_box", "water_maze"])
def test_session_with_each_new_test(session, assay_id):
    from vole.app.session import ARENA, ENTRY_DEPTH

    session.set_assay_choice(assay_id)
    assert session.arena_kind == ASSAYS[assay_id].kind
    assert session.entry_rule == ENTRY_DEPTH  # these tests count entries by the body centre
    assert session.entry_depth_cm == (0.0 if assay_id == "water_maze" else 2.0)
    assert session.duration_min == pytest.approx(BUILT_IN[assay_id]().duration_s / 60.0)
    assert {b.label for b in session.scoring_scheme().behaviours} == set(session.zone_words())
    assert ASSAYS[assay_id].place in session.entry_rule_words()
    assert "arm" not in session.entry_rule_words()
    fit = default_fit(session.arena_kind, 640, 480)
    session.set_fit(fit)
    session.confirm(ARENA)
    assert not session.is_complete(ARENA)  # no real size yet
    if assay_id == "open_field":
        fit.side_cm = 40.0
    elif assay_id == "light_dark_box":
        fit.length_cm = 45.0
    else:
        fit.diameter_cm = 50.0
    session.set_fit(fit)
    session.confirm(ARENA)
    assert session.is_complete(ARENA)
    definition = session.definition()
    assert definition.id == assay_id
    if assay_id == "light_dark_box":  # the covered compartment rule survives the user's entry rule
        assert definition.zone_rule.hidden_zone == "dark"
        session.set_assay(session.duration_min, "share", 2.0)
        assert session.definition().zone_rule.hidden_zone == "dark"
        assert session.definition().zone_rule.point == "body_share"


def test_a_fit_of_another_kind_is_refused(session):
    session.set_assay_choice("open_field")
    with pytest.raises(ValueError):
        session.set_fit(ZeroMazeFit.default_for(640, 480))


def test_rule_comparison_for_a_light_dark_box_keeps_the_hidden_compartment():
    """Three entry rules on the same tracks; the time out of sight beside the door counts as
    dark under every rule, as it does under the user's own."""
    from vole.app.page_results import RULE_HEADERS, RULE_MEASURES, rule_comparison
    from vole.tracks import FrameState, Tracks

    arena = light_dark_box([(0, 0), (300, 0), (300, 200), (0, 200)], length_cm=30.0)  # 10 px per cm
    t = np.arange(300) / 10.0
    x = np.where(t < 10, 100.0, np.nan)  # in the light, then gone at the door ...
    x[(t >= 10) & (t < 12)] = 195.0
    x[t >= 20] = 195.0  # ... and back at the door after 8 s out of sight
    tracks = Tracks.empty(t)
    tracks.position[:, 0, 0] = np.stack([x, np.full_like(x, 100.0)], axis=1)
    tracks.state[:, 0] = np.where(np.isfinite(x), FrameState.GOOD, FrameState.NOT_FOUND)
    definition = BUILT_IN["light_dark_box"]()
    rows = rule_comparison(tracks, arena, definition, start_s=0.0)
    assert len(RULE_HEADERS["light_dark"]) == 1 + len(RULE_MEASURES["light_dark"])
    assert [name for name, _ in rows][1:] == ["Body centre at least 2 cm into the compartment",
                                              "At least 80% of the body in the compartment"]
    for _, values in rows[:2]:  # the body-share rule needs outlines, which these tracks lack
        assert values["dark_entries"] == 1
    assert math.isfinite(rows[0][1]["light_time"])


def test_scale_words_name_the_real_size():
    from vole.app.page_results import scale_source

    assert scale_source(OpenFieldFit(corners=SKEWED, side_cm=40.0)) == "from a 40 cm side"
    assert scale_source(ZeroMazeFit(centre=(0, 0), outer_radius_px=100, track_width_px=20)) == "no real size given"


def test_methods_text_says_how_the_covered_compartment_and_the_centre_were_counted():
    from vole.methods import _note, _zone_rule_words

    words = _zone_rule_words(BUILT_IN["light_dark_box"]().zone_rule.to_dict())
    assert "dark compartment" in words and "3 cm" in words and words.endswith(".")
    assert _note("centre_share=0.25", "centre_share") == "0.25"
    assert _note("dark_share=0.333; dark_side=right", "dark_side") == "right"
    assert _note("", "centre_share") is None


def test_water_maze_fit_gives_the_template_arena_and_keeps_the_platform_in_the_pool(tmp_path):
    fit = WaterMazeFit(centre=(320, 240), radius_px=200, platform=(420, 240), diameter_cm=120.0)
    a, b = fit.to_arena(), water_maze((320, 240), 200, (420, 240), pool_diameter_cm=120.0)
    assert a.px_per_cm == pytest.approx(b.px_per_cm) and set(a.layers) == set(b.layers)
    for name in b.zones:
        np.testing.assert_allclose(a.zones[name], b.zones[name])
    fit.drag("centre", 330, 250)  # the platform moves with the pool
    assert fit.platform == pytest.approx((430, 250))
    fit.drag("platform", 2000, 250)  # not beyond the edge
    assert math.hypot(fit.platform[0] - 330, fit.platform[1] - 250) <= 0.95 * 200 + 1e-6
    fit.drag("edge", 330 + 100, 250)  # a smaller pool pulls the platform in
    assert math.hypot(fit.platform[0] - 330, fit.platform[1] - 250) <= 0.95 * 100 + 1e-6
    assert load_fit(fit.save(tmp_path / "w.json")) == fit
    fit.diameter_cm = None  # no real size yet: drawn, but no scale
    assert fit.px_per_cm is None and fit.to_arena().px_per_cm is None
