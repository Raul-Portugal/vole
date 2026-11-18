"""Building a test without code: measures from the list, a formula over them, the file, and the
numbers on hand-worked tracks."""

from __future__ import annotations

import numpy as np
import pytest

from vole.arena import Arena
from vole.measures import compute_assay
from vole.measures.builder import BuilderError, BuiltTest, load_test, save_test
from vole.tracks import FrameState, Tracks


def two_objects() -> BuiltTest:
    return BuiltTest(
        name="Object test", zones=["novel", "familiar"], duration_s=None, entry_depth_cm=0.0,
        measures=[
            ("time_in", {"zones": ("novel",), "label": "Novel time", "id": "novel_time"}),
            ("time_in", {"zones": ("familiar",), "label": "Familiar time", "id": "familiar_time"}),
            ("time_pct", {"zones": ("novel", "familiar"), "label": "Object time %", "id": "object_pct"}),
            ("entries", {"zones": ("novel",), "id": "novel_entries", "label": "Novel entries"}),
            ("latency", {"zones": ("familiar",), "id": "familiar_latency", "label": "To familiar", "capped": True}),
            ("formula", {"label": "Discrimination index", "id": "di",
                         "expression": "(novel_time - familiar_time) / (novel_time + familiar_time)"}),
            ("distance_total", {}),
            ("time_in", {"zones": ("elsewhere",), "id": "between", "label": "Between"}),
        ])


def arena() -> Arena:
    # two 100 x 100 px squares on a 300 x 100 px floor, 10 px per cm
    sq = lambda x, w=100: [(x, 0), (x + w, 0), (x + w, 100), (x, 100)]  # noqa: E731
    return Arena("drawn", {"novel": sq(0), "familiar": sq(200), "elsewhere": sq(0, 300)}, px_per_cm=10.0,
                 kind="custom", background="elsewhere")


def tracks() -> Tracks:
    """10 frames a second: 3 s at the novel object, 1 s between, 1 s at the familiar one."""
    xy = np.array([(50, 50)] * 30 + [(150, 50)] * 10 + [(250, 50)] * 10, float)
    t = Tracks.empty(np.arange(len(xy)) / 10.0)
    t.position[:, 0, 0] = xy
    t.state[:, 0] = FrameState.GOOD
    return t


def test_a_built_test_gives_its_measures_by_hand():
    d = two_objects().definition()
    assert d.id == "custom:object_test" and d.arena_kind == "custom"
    v = compute_assay(tracks(), arena(), d).values
    assert v["novel_time"] == pytest.approx(3.0) and v["familiar_time"] == pytest.approx(1.0)
    assert v["between"] == pytest.approx(1.0)  # the rest of the floor, between the objects
    assert v["di"] == pytest.approx(0.5)
    assert v["object_pct"] == pytest.approx(100 * 4.0 / 5.0)
    assert v["novel_entries"] == 0  # placed at the novel object: not an entry
    assert v["familiar_latency"] == pytest.approx(4.0)
    assert v["distance_travelled_whole_test"] == pytest.approx(20.0)
    labels = {m.id: m.label for m in d.measures}
    assert labels["di"] == "Discrimination index" and "unknown_time" in labels


def test_the_file_round_trips_and_refuses_what_it_should(tmp_path):
    t = two_objects()
    path = save_test(tmp_path / "objects.vole-assay.json", t)
    back = load_test(path)
    assert back.definition() == t.definition()
    (tmp_path / "x.json").write_text("{}", encoding="utf-8")
    with pytest.raises(BuilderError):
        load_test(tmp_path / "x.json")


@pytest.mark.parametrize("change, words", [
    (lambda t: setattr(t, "name", " "), "name"),
    (lambda t: setattr(t, "zones", ["novel", "novel"]), "same name"),
    (lambda t: setattr(t, "zones", ["Novel Object"]), "lower-case"),
    (lambda t: setattr(t, "zones", ["novel", "elsewhere"]), "rest of the floor"),
    (lambda t: t.measures.append(("time_in", {"zones": ("kitchen",)})), "kitchen"),
    (lambda t: t.measures.append(("formula", {"label": "Bad", "expression": "novel_time / sofa"})), "Bad"),
    (lambda t: t.measures.append(("time_in", {"zones": ("novel",), "id": "novel_time"})), "same name"),
    (lambda t: t.measures.append(("alternation_pct", {"zones": ("novel",)})), "two zones"),
])
def test_mistakes_are_refused_in_words(change, words):
    t = two_objects()
    change(t)
    with pytest.raises(BuilderError, match=words):
        t.definition()


def test_a_formula_may_use_only_measures_above_it():
    t = two_objects()
    t.measures.insert(0, ("formula", {"label": "Early", "expression": "novel_time * 2"}))
    with pytest.raises(BuilderError, match="Early"):
        t.definition()


def test_coming_from_the_rest_of_the_floor_the_depth_counts_into_the_zone():
    from vole.measures import ZoneRule, assign_zones

    xy = np.array([(150, 50)] * 5 + [(95, 50)] * 5 + [(70, 50)] * 5 + [(150, 50)] * 5, float)
    t = Tracks.empty(np.arange(len(xy)) / 10.0)
    t.position[:, 0, 0] = xy
    t.state[:, 0] = FrameState.GOOD
    occ = assign_zones(t, arena(), ZoneRule(entry_depth_cm=2.0))  # 20 px
    names = [occ.zone_name(i) for i in range(len(xy))]
    assert names[:10] == ["elsewhere"] * 10  # 5 px into the object: not yet in
    assert names[10:15] == ["novel"] * 5  # 30 px in
    assert names[15:] == ["elsewhere"] * 5  # 50 px out of the object
    mask = arena().zone_mask("elsewhere", 300, 100)
    assert not mask[50, 50] and mask[50, 150] and not mask[50, 250]


@pytest.mark.parametrize("change, words", [
    ({"duration_s": -5.0}, "length"), ({"duration_s": float("nan")}, "length"),
    ({"entry_depth_cm": -1.0}, "entry depth"), ({"entry_share": 5.0}, "share of the body"),
])
def test_impossible_numbers_are_refused(change, words):
    from dataclasses import replace

    with pytest.raises(BuilderError, match=words):
        replace(two_objects(), **change).definition()


@pytest.mark.parametrize("content", [
    '{"format": "vole-assay", "builder": {"name": "x", "zones": ["a"], "measures": [{"nokind": 1}]}}',
    '{"format": "vole-assay", "format_version": "abc", "builder": {}}',
    '{"format": "vole-assay", "builder": {"name": "x", "zones": "a", "measures": []}}',
    '{"format": "vole-assay", "builder": ["not", "a", "test"]}',
])
def test_a_damaged_file_is_refused_in_words(tmp_path, content):
    path = tmp_path / "bad.vole-assay.json"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(BuilderError):
        load_test(path)
