"""Session interface for the nose-based tests: fits, per-video choice, test choices. No screens."""

from __future__ import annotations

import math

import numpy as np
import pytest

from vole.app.arena_fit import FIT_CLASSES, default_fit, fit_from_dict, load_fit
from vole.app.arena_fit_objects import HoleBoardFit, ObjectBoxFit, ThreeChamberFit
from vole.app.assays import ASSAYS
from vole.measures.definitions import BUILT_IN


@pytest.mark.parametrize("kind", ["object_box", "three_chamber", "hole_board"])
def test_fit_round_trip_and_arena(kind: str, tmp_path) -> None:  # noqa: ANN001
    fit = default_fit(kind, 640, 480)
    assert isinstance(fit, FIT_CLASSES[kind])
    back = fit_from_dict(fit.to_dict())
    assert back.to_dict() == fit.to_dict()
    p = fit.save(tmp_path / "fit.json")
    assert load_fit(p, expected_kind=kind).to_dict() == fit.to_dict()
    with pytest.raises(ValueError, match="test chosen"):
        load_fit(p, expected_kind="plus_maze")
    arena = fit.to_arena()
    assert arena.kind == kind
    for h in fit.handle_names:
        assert h in fit.handles()


def test_object_box_handles_and_roles() -> None:
    fit = ObjectBoxFit.default_for(640, 480)
    fit.drag("object_1", 200, 150)
    fit.drag("object_1_size", 230, 150)
    assert fit.objects[0] == (200.0, 150.0, 30.0)
    x2, y2, _ = fit.objects[1]
    fit.drag("centre", fit.centre[0] + 10, fit.centre[1])
    assert fit.objects[0][0] == 210.0 and fit.objects[1][0] == pytest.approx(x2 + 10)
    fit.side_cm = 40.0
    a = fit.to_arena(chosen="object_2")
    assert a.roles["novel"] == ["object_2"] and a.roles["unmoved"] == ["object_1"]
    assert a.px_per_cm == pytest.approx(fit.edge_px / 40.0)
    assert fit.to_arena().roles["novel"] == []


def test_three_chamber_cups_stay_in_their_chambers() -> None:
    fit = ThreeChamberFit.default_for(640, 480)
    fit.drag("cup_left", 630, 240)  # dragged far right: stays in the left chamber
    assert fit.cups[0][0] < 1 / 3
    a = fit.to_arena(chosen="right")
    assert a.roles["stranger"] == ["cup_right"] and a.roles["empty_chamber"] == ["left"]
    left = a.layers["cups"]["cup_left"].mean(0)
    assert left[0] < np.asarray(fit.corners)[:, 0].min() + fit.edge_px / 3


def test_hole_board_grid() -> None:
    fit = HoleBoardFit.default_for(640, 480)
    fit.holes = 5
    assert len(fit.to_arena().layers["holes"]) == 25
    with pytest.raises(ValueError):
        HoleBoardFit(corners=fit.corners, holes=0)


def test_choices_exist_for_every_new_test() -> None:
    for tid in ("novel_object", "object_location", "three_chamber_sociability", "three_chamber_novelty",
                "hole_board"):
        c = ASSAYS[tid]
        d = BUILT_IN[tid]()
        assert c.kind == d.arena_kind
        ids = {m.id for m in d.measures}
        assert set(c.shift_measures) <= ids and set(c.rule_measures) <= ids


def test_session_per_video_choice(qapp, tmp_path) -> None:  # noqa: ANN001
    from tests.conftest import write_numbered_video
    from vole.app.session import Session
    from vole.video import build_index

    v = tmp_path / "a.mp4"
    write_numbered_video(v, 10)
    s = Session()
    s.out_dir = tmp_path
    s.add_video(v)
    s.set_index(str(v), build_index(v))
    s.set_assay_choice("novel_object")
    assert s.arena_kind == "object_box"
    key = str(v)
    s.set_fit(default_fit("object_box", 160, 120))
    with pytest.raises(ValueError):
        s.set_paired_side(key, "left")
    s.set_paired_side(key, "object_1")
    assert s.arena(key).roles["novel"] == ["object_1"]
    assert s.arena().roles["novel"] == []
    assert s.paired_sides_given() == 1
    assert math.isfinite(s.arena(key).px_per_cm or 1.0)


def test_barnes_fit_lays_out_holes(tmp_path) -> None:  # noqa: ANN001
    from vole.app.arena_fit import BarnesFit

    fit = BarnesFit.default_for(640, 480)
    fit.diameter_cm = 100.0
    assert "holes" not in fit.to_arena().layers and fit.to_arena().roles["all_holes"] == []
    fit.holes, fit.hole_diameter_cm = 40, 50.0  # far too big: made to fit
    a = fit.to_arena()
    assert len(a.layers["holes"]) == 40 and a.roles["all_holes"][0] == "hole_1"
    assert fit_from_dict(fit.to_dict()).holes == 40
