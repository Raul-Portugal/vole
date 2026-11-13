"""The maze fit the user drags, and its conversion to an arena."""

import numpy as np
import pytest

from vole.app.arena_fit import HANDLES, PlusMazeFit
from vole.arena import plus_maze

LENGTHS = {"left": 268.0, "right": 270.0, "up": 320.0, "down": 316.0}


def owner_fit(rotation: float = 0.0) -> PlusMazeFit:
    return PlusMazeFit(centre=(585, 360), arm_width_px=52, arm_lengths_px=dict(LENGTHS),
                       rotation_deg=rotation, open_axis="horizontal", arm_length_cm=30.0)


@pytest.mark.parametrize("rotation", [0.0, 17.0, -90.0])
def test_fit_gives_the_same_arena_as_the_template(rotation):
    got = owner_fit(rotation).to_arena()
    want = plus_maze((585, 360), 269.0, 52, rotation, "horizontal", 30.0, arm_lengths_px=LENGTHS)
    assert got.zone_names == want.zone_names
    for name in want.zones:
        np.testing.assert_allclose(got.zones[name], want.zones[name], atol=1e-9)
    assert got.px_per_cm == pytest.approx((268 + 270) / 2 / 30.0)
    assert got.groups["open"] == ["open_1", "open_2"]


def test_individual_arm_lengths_reach_the_arena():
    arena = owner_fit().to_arena()
    # closed arms are up and down: their far ends are at y = 360 - 26 - 320 and 360 + 26 + 316
    assert arena.zones["closed_1"][:, 1].min() == pytest.approx(14.0)
    assert arena.zones["closed_2"][:, 1].max() == pytest.approx(702.0)
    assert arena.zones["open_1"][:, 0].min() == pytest.approx(585 - 26 - 268)


def test_no_scale_until_the_real_length_is_given():
    fit = owner_fit()
    fit.arm_length_cm = None
    assert fit.px_per_cm is None and fit.to_arena().px_per_cm is None


def test_json_round_trip(tmp_path):
    fit = owner_fit(12.5)
    fit.open_axis = "vertical"
    path = fit.save(tmp_path / "fit.json")
    back = PlusMazeFit.load(path)
    assert back == fit
    for name in fit.to_arena().zones:
        np.testing.assert_allclose(back.to_arena().zones[name], fit.to_arena().zones[name])


def test_loading_something_else_says_so(tmp_path):
    p = tmp_path / "x.json"
    p.write_text('{"format": "vole-arena"}', encoding="utf-8")
    with pytest.raises(ValueError, match="not a saved plus-maze fit"):
        PlusMazeFit.load(p)


@pytest.mark.parametrize("rotation", [0.0, 30.0])
def test_each_handle_changes_only_its_own_parameter(rotation):
    for handle in HANDLES:
        fit = owner_fit(rotation)
        before = fit.to_dict()
        x, y = fit.handles()[handle]
        fit.drag(handle, x + 7.0, y + 11.0)
        after = fit.to_dict()
        changed = {k for k in before if before[k] != after[k]}
        if handle in LENGTHS:
            changed_arms = {a for a in LENGTHS if before["arm_lengths_px"][a] != after["arm_lengths_px"][a]}
            assert changed == {"arm_lengths_px"} and changed_arms == {handle}, handle
        else:
            expected = {"centre": "centre", "width": "arm_width_px", "rotation": "rotation_deg"}[handle]
            assert changed == {expected}, handle


def test_dragging_a_handle_to_where_it_already_is_changes_nothing():
    fit = owner_fit(23.0)
    for handle, (x, y) in fit.handles().items():
        before = fit.to_dict()
        fit.drag(handle, x, y)
        after = fit.to_dict()
        np.testing.assert_allclose(after["arm_lengths_px"]["up"], before["arm_lengths_px"]["up"])
        assert after["rotation_deg"] == pytest.approx(before["rotation_deg"]), handle
        assert after["arm_width_px"] == pytest.approx(before["arm_width_px"]), handle


def test_arm_handle_sets_length_along_the_arm():
    fit = owner_fit()
    fit.drag("right", 585 + 26 + 300, 999)  # sideways movement is ignored
    assert fit.arm_lengths_px["right"] == pytest.approx(300)
    fit.drag("up", 0, 360 - 26 - 100)
    assert fit.arm_lengths_px["up"] == pytest.approx(100)
    fit.drag("left", 2000, 360)  # past the centre: clamped, never negative
    assert fit.arm_lengths_px["left"] > 0
