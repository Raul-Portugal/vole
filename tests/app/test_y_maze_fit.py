"""The Y-maze fit the user drags, its conversion to an arena, and loading fits of either maze."""

import math

import numpy as np
import pytest

from vole.app.arena_fit import (
    Y_HANDLES,
    PlusMazeFit,
    YMazeFit,
    default_fit,
    load_fit,
)
from vole.arena import y_maze

LENGTHS = {"a": 400.0, "b": 380.0, "c": 410.0}


def owner_fit(rotation: float = 180.0, clockwise: bool = False) -> YMazeFit:
    return YMazeFit(centre=(632, 302), arm_width_px=116, arm_lengths_px=dict(LENGTHS),
                    rotation_deg=rotation, clockwise=clockwise, arm_length_cm=50.0)


def assert_same_zones(a, b) -> None:  # noqa: ANN001
    assert a.zone_names == b.zone_names
    for name in b.zones:
        np.testing.assert_allclose(a.zones[name], b.zones[name], atol=1e-9)


def outline(arena) -> list:  # noqa: ANN001
    """Every corner of the maze regardless of which arm it belongs to, sorted (rounded to 1/1000 px)."""
    return sorted(map(tuple, np.round(np.concatenate(list(arena.zones.values())), 3).tolist()))


@pytest.mark.parametrize("rotation,clockwise", [(0.0, True), (180.0, False), (-37.0, True)])
def test_fit_gives_the_same_arena_as_the_template(rotation, clockwise):
    fit = owner_fit(rotation, clockwise)
    got = fit.to_arena()
    want = y_maze((632, 302), sum(LENGTHS.values()) / 3, 116, rotation, clockwise, 50.0, arm_lengths_px=LENGTHS)
    assert_same_zones(got, want)
    assert got.kind == "y_maze" and fit.kind == "y_maze" and PlusMazeFit.kind == "plus_maze"
    assert got.px_per_cm == pytest.approx(sum(LENGTHS.values()) / 3 / 50.0) == fit.px_per_cm


def test_rotation_zero_puts_arm_a_up_and_b_clockwise():
    fit = YMazeFit(centre=(300, 300), arm_width_px=40, arm_lengths_px={k: 100 for k in "abc"})
    h = fit.handles()
    assert h["a"][0] == pytest.approx(300) and h["a"][1] < 300 - 100
    assert h["b"][0] > 300 and h["b"][1] > 300  # lower right
    assert h["c"][0] < 300 and h["c"][1] > 300  # lower left
    fit.clockwise = False
    h = fit.handles()
    assert h["b"][0] < 300 and h["c"][0] > 300


def test_no_scale_until_the_real_length_is_given():
    fit = owner_fit()
    fit.arm_length_cm = None
    assert fit.px_per_cm is None and fit.to_arena().px_per_cm is None


def test_json_round_trip_and_loading_either_kind(tmp_path):
    fit = owner_fit(12.5, True)
    path = fit.save(tmp_path / "y.json")
    assert YMazeFit.load(path) == fit
    assert load_fit(path) == fit and load_fit(path, "y_maze") == fit
    plus = PlusMazeFit(centre=(10, 10), arm_width_px=5, arm_lengths_px={})
    ppath = plus.save(tmp_path / "plus.json")
    assert load_fit(ppath, "plus_maze") == plus
    with pytest.raises(ValueError, match="saved plus-maze fit, but the test chosen .* is the Y-maze"):
        load_fit(ppath, "y_maze")
    with pytest.raises(ValueError, match="saved Y-maze fit, but the test chosen .* is the elevated plus maze"):
        load_fit(path, "plus_maze")
    with pytest.raises(ValueError, match="Y-maze fit, not a saved plus-maze fit"):
        PlusMazeFit.load(path)
    with pytest.raises(ValueError, match="plus-maze fit, not a saved Y-maze fit"):
        YMazeFit.load(ppath)
    other = tmp_path / "x.json"
    other.write_text('{"format": "vole-arena"}', encoding="utf-8")
    with pytest.raises(ValueError, match="not a saved maze fit"):
        load_fit(other)
    broken = tmp_path / "b.json"
    broken.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="could not be read"):
        load_fit(broken)


def test_default_fit_lies_inside_the_picture():
    for kind in ("plus_maze", "y_maze"):
        fit = default_fit(kind, 1280, 720)
        pts = np.concatenate(list(fit.to_arena().zones.values()))
        assert pts.min() >= 0 and pts[:, 0].max() <= 1280 and pts[:, 1].max() <= 720, kind


@pytest.mark.parametrize("rotation,clockwise", [(0.0, True), (30.0, False), (180.0, False)])
def test_each_handle_changes_only_its_own_parameter(rotation, clockwise):
    for handle in Y_HANDLES:
        fit = owner_fit(rotation, clockwise)
        before = fit.to_dict()
        x, y = fit.handles()[handle]
        fit.drag(handle, x + 7.0, y + 11.0)
        after = fit.to_dict()
        changed = {k for k in before if before[k] != after[k]}
        if handle in LENGTHS:
            arms = {a for a in LENGTHS if before["arm_lengths_px"][a] != after["arm_lengths_px"][a]}
            assert changed == {"arm_lengths_px"} and arms == {handle}, handle
        else:
            expected = {"centre": "centre", "width": "arm_width_px", "rotation": "rotation_deg"}[handle]
            assert changed == {expected}, handle


@pytest.mark.parametrize("clockwise", [True, False])
def test_dragging_a_handle_to_where_it_already_is_changes_nothing(clockwise):
    fit = owner_fit(23.0, clockwise)
    for handle, (x, y) in fit.handles().items():
        before = fit.to_dict()
        fit.drag(handle, x, y)
        after = fit.to_dict()
        for k in "abc":
            assert after["arm_lengths_px"][k] == pytest.approx(before["arm_lengths_px"][k]), handle
        assert after["rotation_deg"] == pytest.approx(before["rotation_deg"]), handle
        assert after["arm_width_px"] == pytest.approx(before["arm_width_px"]), handle
        assert after["centre"] == pytest.approx(before["centre"]), handle


def test_arm_handle_sets_length_along_the_arm_and_rotation_turns_the_maze():
    fit = YMazeFit(centre=(300, 300), arm_width_px=40, arm_lengths_px={k: 100 for k in "abc"})
    inner = 20 / math.sqrt(3)
    fit.drag("a", 999, 300 - inner - 150)  # sideways movement is ignored
    assert fit.arm_lengths_px["a"] == pytest.approx(150)
    fit.drag("b", 0, 0)  # behind the middle: clamped, never negative
    assert fit.arm_lengths_px["b"] > 0
    x, y = fit.handles()["rotation"]
    r = math.hypot(x - 300, y - 300)
    a = math.radians(60 + 90)  # turn the handle (at 60 degrees, between A and B) on by 90 degrees
    fit.drag("rotation", 300 + r * math.sin(a), 300 - r * math.cos(a))
    assert fit.rotation_deg == pytest.approx(90.0)
    ax, ay = fit.handles()["a"]
    assert ax > 300 and ay == pytest.approx(300)  # arm A now points right


@pytest.mark.parametrize("clockwise", [True, False])
def test_moving_or_reversing_the_letters_keeps_the_outline(clockwise):
    fit = owner_fit(10.0, clockwise)
    arena = fit.to_arena()
    ends = fit.handles()
    fit.move_letters()
    moved = fit.to_arena()
    assert outline(moved) == outline(arena)
    new = fit.handles()
    # A is now where B was, B where C was, C where A was
    for now, was in (("a", "b"), ("b", "c"), ("c", "a")):
        assert new[now] == pytest.approx(ends[was])
        np.testing.assert_allclose(moved.zones[f"arm_{now}"], arena.zones[f"arm_{was}"], atol=1e-6)
    fit.move_letters()
    fit.move_letters()
    assert fit.handles()["a"] == pytest.approx(ends["a"])  # three moves: back where it started
    fit.reverse_letters()
    rev = fit.handles()
    assert fit.clockwise is (not clockwise)
    assert rev["a"] == pytest.approx(ends["a"])
    assert rev["b"] == pytest.approx(ends["c"]) and rev["c"] == pytest.approx(ends["b"])
    assert outline(fit.to_arena()) == outline(arena)
    assert fit.px_per_cm == pytest.approx(owner_fit().px_per_cm)


def test_letter_points_lie_on_their_arms():
    fit = owner_fit()
    arena = fit.to_arena()
    for k, (x, y) in fit.letter_points().items():
        assert arena.signed_distance(f"arm_{k}", np.array([[x, y]]))[0] > 0
