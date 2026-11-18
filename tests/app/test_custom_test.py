"""A test built in the builder, in the session (no windows): drawn zones, the scale line, gating of
the Arena step, measuring, the entry-rule table, and the saved session."""

from __future__ import annotations

import numpy as np
import pytest

from vole.app.arena_fit import CustomFit, fit_from_dict
from vole.app.session import ARENA, Session, VideoEntry
from vole.measures.builder import BuilderError, BuiltTest
from vole.tracks import FrameState, Tracks


def objects() -> BuiltTest:
    return BuiltTest(name="Object test", zones=["novel", "familiar"], duration_s=None, entry_depth_cm=0.0,
                     measures=[("time_in", {"zones": ("novel",), "id": "novel_time", "label": "Novel time"}),
                               ("time_in", {"zones": ("familiar",), "id": "familiar_time", "label": "Familiar"}),
                               ("entries", {"zones": ("novel",), "id": "novel_entries", "label": "Novel entries"}),
                               ("formula", {"label": "DI", "id": "di",
                                            "expression": "(novel_time - familiar_time) / (novel_time + familiar_time)"})])


def drawn() -> CustomFit:
    sq = lambda x, w=100: [(x, 0), (x + w, 0), (x + w, 100), (x, 100)]  # noqa: E731
    return CustomFit(floor=sq(0, 300), zone_names=["novel", "familiar"],
                     zones={"novel": sq(0), "familiar": sq(200)}, scale_a=(0, -10), scale_b=(300, -10), scale_cm=30.0)


def test_drawing_zones_corner_by_corner():
    fit = CustomFit.default_for(640, 480, ["novel", "familiar"])
    assert fit.missing() == ["novel", "familiar"] and fit.selected == "novel" and fit.px_per_cm is None
    for p in ((10, 10), (60, 10), (60, 60)):
        assert fit.click(*p)
    fit.undo_point()
    fit.click(10, 60)
    assert fit.missing() == ["familiar"]
    fit.selected = "familiar"
    for p in ((200, 10), (250, 10), (250, 60), (200, 60)):
        fit.click(*p)
    fit.scale_cm = 51.2
    assert fit.px_per_cm == pytest.approx(fit.scale_px / 51.2)
    arena = fit.to_arena()
    assert set(arena.zone_names) == {"novel", "familiar", "elsewhere"} and arena.background == "elsewhere"
    fit.drag("novel:0", 12, 12)
    assert fit.zones["novel"][0] == (12, 12)
    cx, cy = fit.handles()["centre"]
    fit.drag("centre", cx + 5, cy)
    assert fit.zones["novel"][0] == pytest.approx((17, 12))
    back = fit_from_dict(fit.to_dict())
    assert back.zones == fit.zones and back.scale_cm == 51.2
    kept = fit.for_zones(["familiar", "nest"])
    assert kept.zones["familiar"] == fit.zones["familiar"] and kept.zones["nest"] == []


def test_a_built_test_in_the_session(qapp, tmp_path):
    s = Session()
    with pytest.raises(BuilderError):
        s.set_custom_test(BuiltTest(name="", zones=["a"], measures=[("time_in", {"zones": ("a",)})]))
    s.set_custom_test(objects())
    assert s.assay_id == "custom" and s.arena_kind == "custom" and s.assay.title == "Object test"
    assert s.definition().id == "custom:object_test"
    assert set(s.assay.zone_words) == {"novel", "familiar", "elsewhere"}
    scheme = s.scoring_scheme()
    assert [(b.key, b.label) for b in scheme.behaviours] == [("1", "novel"), ("2", "familiar"), ("3", "elsewhere")]
    s.set_fit(CustomFit(floor=drawn().floor, zone_names=["novel", "familiar"], zones={"novel": drawn().zones["novel"]},
                        scale_a=(0, 0), scale_b=(300, 0), scale_cm=30.0))
    s.confirm(ARENA)
    assert not s.is_complete(ARENA)  # the familiar object is not drawn yet
    s.set_fit(drawn())
    s.confirm(ARENA)
    assert s.is_complete(ARENA)

    v = VideoEntry(path=tmp_path / "a.mp4")
    s.videos.append(v)
    xy = np.array([(50, 50)] * 30 + [(150, 50)] * 10 + [(250, 50)] * 10, float)
    t = Tracks.empty(np.arange(len(xy)) / 10.0)
    t.position[:, 0, 0] = xy
    t.state[:, 0] = FrameState.GOOD
    s.set_tracks(v.key, t)
    values = s.results[v.key].analysis.result.values
    assert values["novel_time"] == pytest.approx(3.0) and values["di"] == pytest.approx(0.5)

    from vole.app.page_results import rule_comparison, rule_spec

    ids, headers, units = rule_spec("custom", s.definition())
    assert ids == ("novel_entries", "novel_time", "familiar_time") and headers[1] == "Novel entries (count)"
    rows = rule_comparison(t, s.arena(), s.definition(), 0.0)
    assert len(rows) == 3 and rows[0][1]["novel_time"] == pytest.approx(3.0)


def test_the_built_test_and_its_drawing_are_saved_with_the_session(qapp, tmp_path):
    from vole.app.saved_session import open_session, save_session

    s = Session()
    s.out_dir = tmp_path
    s.set_custom_test(objects())
    s.fit = drawn()
    path = save_session(s)
    t = Session()
    open_session(t, path)
    assert t.assay_id == "custom" and t.custom_test.to_dict() == objects().to_dict()
    assert t.fit.to_dict() == drawn().to_dict()


def test_the_whole_video_and_the_settings_reach_the_built_test(qapp):
    from vole.app.session import ASSAY, ENTRY_DEPTH

    s = Session()
    s.set_assay_choice("custom")
    s.confirm(ASSAY)
    assert not s.is_complete(ASSAY)  # nothing built yet
    s.set_custom_test(objects())  # duration_s None: the whole video
    assert s.duration_min == 0 and s.duration_s is None and s.definition().duration_s is None
    assert "whole video" in s.duration_words()
    s.confirm(ASSAY)
    assert s.is_complete(ASSAY)
    s.set_assay(4.0, ENTRY_DEPTH, 1.5)
    assert s.definition().duration_s == 240.0
    assert s.custom_test.duration_s == 240.0 and s.custom_test.entry_depth_cm == 1.5
    assert "4 min" in s.duration_words()


def test_review_fixes_for_built_tests(qapp):
    from vole.app.session import ENTRY_SHARE
    from vole.measures.builder import BuiltTest

    # a name Vole uses itself is refused
    t = objects()
    t.measures.append(("time_in", {"zones": ("novel",), "label": "Unknown time"}))
    with pytest.raises(BuilderError, match="Vole uses itself"):
        t.definition()
    # the share-of-body rule chosen on the Assay step goes into the test (and its file)
    s = Session()
    s.set_custom_test(objects())
    s.set_assay(5.0, ENTRY_SHARE, 0.0)
    assert s.custom_test.entry_share == pytest.approx(0.8)
    back = BuiltTest.from_dict(s.custom_test.to_dict())
    assert back.definition().zone_rule.point == "body_share"
    s2 = Session()
    s2.set_custom_test(back)
    assert s2.entry_rule == ENTRY_SHARE
    assert BuiltTest("x", ["a"], [("time_in", {"zones": ("a",)})]).entry_depth_cm == 0.0


def test_a_zone_partly_off_the_floor_is_noticed():
    fit = drawn()
    assert fit.outside_floor() == {}
    fit.zones["novel"] = [(-50, 0), (50, 0), (50, 100), (-50, 100)]  # half of it left of the floor
    off = fit.outside_floor()
    assert set(off) == {"novel"} and abs(off["novel"] - 0.5) < 0.03
