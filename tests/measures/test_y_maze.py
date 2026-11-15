"""The Y-maze template and the alternation measures, checked against answers worked out by hand.

The toy maze: middle of the centre triangle at (300, 300), arms 60 pixels wide and 100 long,
10 pixels per cm. The triangle's sides are 17.3 pixels from its middle, so a point at distance r
from the middle along an arm's axis is in the triangle for r < 17.3 and in the arm up to 117.3.
With the default entry depth of 2 cm (20 pixels) an arm is entered at r >= 37.3, and it is left
once the point is 20 pixels outside it.
"""

import math
from dataclasses import replace

import numpy as np
import pytest

from vole.arena import Arena, y_maze
from vole.measures import AssayDefinition, MeasureSpec, ZoneRule, compute_assay, y_maze_alternation
from vole.measures.engine import count_alternations, entry_sequence
from vole.tracks import FrameState, Tracks

C = np.array([300.0, 300.0])
DIRECTION = {"a": np.array([0.0, -1.0]),
             "b": np.array([math.sin(math.radians(120)), -math.cos(math.radians(120))]),
             "c": np.array([math.sin(math.radians(240)), -math.cos(math.radians(240))])}


def maze(**kw) -> Arena:
    return y_maze((300, 300), arm_length_px=100, arm_width_px=60, arm_length_cm=10.0, **kw)


def path(stops: list[tuple[str, float]], step: float = 10.0) -> np.ndarray:
    """Positions along the arms' axes: from each stop ``(arm, r)`` straight back to the middle and
    out to the next, ``step`` pixels per frame."""
    pts = []
    arm, r = stops[0]
    pts.append(C + r * DIRECTION[arm])
    for nxt, r_next in stops[1:]:
        if nxt == arm:
            rs = np.arange(r, r_next, step if r_next > r else -step)[1:]
            pts += [C + x * DIRECTION[arm] for x in rs]
        else:
            pts += [C + x * DIRECTION[arm] for x in np.arange(r - step, -1e-9, -step)]
            pts += [C + x * DIRECTION[nxt] for x in np.arange(step, r_next, step)]
        pts.append(C + r_next * DIRECTION[nxt])
        arm, r = nxt, r_next
    return np.array(pts)


def make_tracks(xy: np.ndarray, fps: float = 10.0) -> Tracks:
    tr = Tracks.empty(np.arange(len(xy)) / fps)
    ok = np.isfinite(xy[:, 0])
    tr.position[:, 0, 0] = xy
    tr.state[:, 0] = np.where(ok, FrameState.GOOD, FrameState.NOT_FOUND)
    return tr


def whole_video() -> AssayDefinition:
    # these paths are body-centre points without outlines, so they exercise the body-centre rule
    return replace(y_maze_alternation(), duration_s=None, zone_rule=ZoneRule(entry_depth_cm=2.0))


# ---------------------------------------------------------------- the template
def test_y_maze_geometry_scale_and_letters():
    a = maze()
    assert a.zone_names == ["arm_a", "arm_b", "arm_c", "centre"] and a.kind == "y_maze"
    assert a.groups["arms"] == ["arm_a", "arm_b", "arm_c"]
    assert a.px_per_cm == pytest.approx(10.0)
    inner = 30 / math.sqrt(3)
    np.testing.assert_allclose(sorted(a.zones["arm_a"][:, 1]), [300 - inner - 100] * 2 + [300 - inner] * 2)
    np.testing.assert_allclose(sorted(a.zones["arm_a"][:, 0]), [270, 270, 330, 330])
    # the centre is the triangle between the arms: its corners are the arms' inner corners
    assert len(a.zones["centre"]) == 3
    np.testing.assert_allclose(sorted(a.zones["centre"][:, 1]), [300 - inner, 300 - inner, 300 + 2 * inner])
    # B is clockwise from A on screen (lower right), C lower left; the other way round on request
    assert a.signed_distance("arm_b", np.array([[300 + 60, 300 + 35]]))[0] > 0
    assert a.signed_distance("arm_c", np.array([[300 - 60, 300 + 35]]))[0] > 0
    m = maze(clockwise=False)
    assert m.signed_distance("arm_c", np.array([[300 + 60, 300 + 35]]))[0] > 0
    # a point on each arm's axis is in that arm, the middle is in the centre, and no zones overlap
    for k, d in DIRECTION.items():
        p = (C + 60 * d)[None]
        inside = [z for z in a.zone_names if a.signed_distance(z, p)[0] > 0]
        assert inside == [f"arm_{k}"]
    assert a.signed_distance("centre", C[None])[0] == pytest.approx(inner, abs=1e-4)
    # turning the whole maze by 120 degrees puts arm A where arm B was
    turned = maze(rotation_deg=120)
    np.testing.assert_allclose(turned.zones["arm_a"], a.zones["arm_b"], atol=1e-9)


def test_y_maze_arms_can_differ_in_length_and_angle_and_it_survives_a_file():
    a = maze(arm_lengths_px={"a": 120, "b": 90}, arm_angles_deg={"c": 6.0})
    assert a.px_per_cm == pytest.approx((120 + 90 + 100) / 3 / 10.0)
    assert a.zones["arm_a"][:, 1].min() == pytest.approx(300 - 30 / math.sqrt(3) - 120)
    assert len(a.zones["centre"]) == 5  # arm C no longer meets its two neighbours corner to corner
    back = Arena.from_dict(a.to_dict())
    assert back.kind == "y_maze" and back.groups == a.groups
    np.testing.assert_allclose(back.zones["arm_c"], a.zones["arm_c"], atol=0.01)
    with pytest.raises(ValueError):
        maze(arm_lengths_px={"left": 10})
    with pytest.raises(ValueError):
        maze(arm_angles_deg={"a": 40})


# ---------------------------------------------------------------- counting alternations
def test_alternations_are_counted_over_overlapping_triplets():
    assert count_alternations(list("ABCA"), 3) == 2
    assert count_alternations(list("ABCACB"), 3) == 3  # ABC, BCA, (CAC no), ACB
    assert count_alternations(list("ABAB"), 3) == 0
    assert count_alternations(list("AB"), 3) == 0
    assert count_alternations([], 3) == 0


STOPS = [("a", 80), ("b", 80), ("c", 80), ("a", 80), ("b", 80), ("a", 80), ("b", 10), ("a", 80)]
# the last two stops: out of A through the middle, 1 cm along B (2.2 cm outside A, so A is left;
# still inside the triangle, so B is not entered), and back into A


def scripted() -> np.ndarray:
    return path(STOPS)


def test_alternation_measures_match_hand_calculation():
    """Starts in A, then enters B C A B A A: triplets BCA and CAB alternate, ABA and BAA do not."""
    r = compute_assay(make_tracks(scripted()), maze(), whole_video())
    v = r.values
    assert r.texts["arm_sequence"] == "BCABAA" and r.texts["start_arm"] == "A"
    assert v["arm_entries"] == 6 and v["alternations"] == 2
    assert v["alternation_pct"] == pytest.approx(100 * 2 / 4)
    assert v["same_arm_returns"] == 1 and v["alternate_arm_returns"] == 1
    assert v["alternation_pct_per_entry"] == pytest.approx(100 * 2 / 6)
    assert v["arm_entries_without_returns"] == 5  # B C A B A
    assert v["alternation_pct_without_returns"] == pytest.approx(100 * 2 / 3)
    assert v["arm_entries_with_start"] == 7  # A B C A B A A: ABC, BCA, CAB alternate
    assert v["alternation_pct_with_start"] == pytest.approx(100 * 3 / 5)
    assert (v["arm_a_entries"], v["arm_b_entries"], v["arm_c_entries"]) == (3, 2, 1)
    assert v["arm_a_entries"] + v["arm_b_entries"] + v["arm_c_entries"] == v["arm_entries"]
    total = v["arm_a_time"] + v["arm_b_time"] + v["arm_c_time"] + v["centre_time"] + v["unknown_time"]
    assert total == pytest.approx(v["window_duration"])
    assert any("Arm entries: 6, fewer than 8" in w for w in r.warnings)
    rows = {row["measure"]: row["value"] for row in r.rows()}
    assert rows["arm_sequence"] == "BCABAA" and rows["alternations"] == 2


def test_leaning_into_an_arm_is_not_an_entry_but_leaving_and_returning_is():
    # from A to the middle, 3 cm into B (1.3 cm past the triangle's edge: not 2), back into A
    xy = path([("a", 80), ("b", 30), ("a", 80)])
    r = compute_assay(make_tracks(xy), maze(), whole_video())
    assert r.texts["arm_sequence"] == "A" and r.values["arm_b_entries"] == 0
    assert r.values["same_arm_returns"] == 0  # the start arm is not an entry, so A is the first
    assert r.values["arm_entries_with_start"] == 2
    assert math.isnan(r.values["alternation_pct"])  # fewer than three entries: not defined, not zero
    assert math.isnan(r.values["alternation_pct_per_entry"])  # one entry: not 0%, not defined
    assert math.isnan(r.values["alternation_pct_with_start"])  # two entries with the start arm
    # stepping only to the triangle's edge and back never leaves A at all
    xy = path([("a", 80), ("a", 10), ("a", 80)])
    r = compute_assay(make_tracks(xy), maze(), whole_video())
    assert r.texts["arm_sequence"] == "" and r.values["arm_entries"] == 0
    assert math.isnan(r.values["alternation_pct_per_entry"])


def test_the_window_decides_the_start_arm_and_which_entries_count():
    tr = make_tracks(scripted())
    arena = maze()
    full = compute_assay(tr, arena, whole_video())
    start_zone, entries = entry_sequence(full.occupancy, {0, 1, 2}, 0.0, math.inf)
    assert start_zone == "arm_a" and [z for z, _ in entries] == ["arm_b", "arm_c", "arm_a", "arm_b", "arm_a",
                                                                 "arm_a"]
    t_c = entries[1][1]  # the moment arm C was entered
    late = compute_assay(tr, arena, whole_video(), start_s=t_c + 0.35)  # while it sits in C
    assert late.texts["start_arm"] == "C" and late.texts["arm_sequence"] == "ABAA"
    assert late.values["arm_entries_with_start"] == 5
    short = compute_assay(tr, arena, whole_video(), start_s=0.0, duration_s=t_c - 0.05)
    assert short.texts["arm_sequence"] == "B"


def test_reappearing_in_the_same_arm_is_not_an_entry_and_a_start_in_the_centre_has_no_start_arm():
    xy = path([("a", 80), ("b", 80)])
    xy = np.vstack([np.tile(xy[-1], (5, 1)), np.full((10, 2), np.nan), np.tile(xy[-1], (5, 1))])
    r = compute_assay(make_tracks(xy), maze(), whole_video())
    assert r.texts["start_arm"] == "B" and r.values["arm_entries"] == 0 and r.values["unknown_time"] > 0
    xy = np.vstack([np.tile(C, (5, 1)), path([("b", 10), ("b", 80)])])
    r = compute_assay(make_tracks(xy), maze(), whole_video())
    assert r.texts["start_arm"] == "" and r.texts["arm_sequence"] == "B"
    assert r.values["arm_entries_with_start"] == 1


def test_the_definition_is_data_and_survives_a_file():
    d = y_maze_alternation()
    assert d.duration_s == 480.0 and d.arena_kind == "y_maze"
    back = AssayDefinition.from_dict(d.to_dict())
    assert back == d
    assert all(m.definition for m in d.measures)
    with pytest.raises(ValueError, match="name the zones"):
        MeasureSpec("x", "x", "alternations", "count", "x")
    with pytest.raises(ValueError, match="unknown options"):
        MeasureSpec("x", "x", "alternations", "count", "x", ("arms",), options=("backwards",))


def test_the_tables_show_the_sequence_as_text(tmp_path):
    from vole.export import write_long_csv, write_wide_csv

    r = compute_assay(make_tracks(scripted()), maze(), whole_video())
    long = write_long_csv(tmp_path / "long.csv", {"v.mp4": r}).read_text(encoding="utf-8-sig")
    wide = write_wide_csv(tmp_path / "wide.csv", {"v.mp4": r}).read_text(encoding="utf-8-sig")
    assert "arm_sequence,Order of arm entries,BCABAA" in long
    assert "BCABAA" in wide and "Order of arm entries" in wide.splitlines()[0]
