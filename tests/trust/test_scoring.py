"""Scoring by hand with keys, and the comparison of a hand scoring with the automatic one."""

import numpy as np
import pytest

from vole.arena import plus_maze
from vole.measures import compute_assay, elevated_plus_maze
from vole.scoring import (
    Behaviour,
    ManualScore,
    ScoringScheme,
    compare_layers,
    layer_onsets,
    layer_seconds,
    plus_maze_scheme,
    zone_group_layer,
)
from vole.tracks import FrameState, Tracks


def test_states_run_from_one_key_press_to_the_next():
    s = ManualScore(plus_maze_scheme(), scorer="AB")
    s.press("centre", 2.0)
    s.press("closed", 5.0)
    s.press("closed", 6.0)  # the same key again changes nothing
    s.press("open", 20.0)
    layer = s.to_layer(end_s=30.0)
    assert layer.label == ["centre", "closed", "open"]
    np.testing.assert_allclose(layer.start_s, [2.0, 5.0, 20.0])
    np.testing.assert_allclose(layer.stop_s, [5.0, 20.0, 30.0])
    assert layer.source == "manual:AB" and s.current() == "open"
    assert layer_seconds(layer, 0.0, 30.0) == {"centre": 3.0, "closed": 15.0, "open": 10.0}
    assert layer_seconds(layer, 10.0, 25.0) == {"centre": 0.0, "closed": 10.0, "open": 5.0}


def test_undo_and_going_back_to_score_a_stretch_again():
    s = ManualScore(plus_maze_scheme())
    for label, t in (("centre", 1.0), ("open", 4.0), ("closed", 9.0)):
        s.press(label, t)
    s.undo()
    assert s.to_layer(12.0).label == ["centre", "open"]
    s.press("closed", 9.0)
    s.truncate(4.0)  # the user rewound to 4 s: what was scored from there on is forgotten
    assert s.to_layer(12.0).label == ["centre"]
    with pytest.raises(ValueError):
        s.press("grooming", 1.0)


def test_behaviours_start_and_stop_by_press_and_release_or_by_a_second_press():
    scheme = ScoringScheme("two behaviours", (Behaviour("G", "grooming"), Behaviour("R", "rearing")),
                           exclusive=False)
    s = ManualScore(scheme)
    s.press("grooming", 1.0)
    s.press("rearing", 2.0)  # both at once is allowed
    s.release("grooming", 4.0)
    s.press("rearing", 5.0)  # second press: off
    s.press("grooming", 8.0)  # still on at the end
    layer = s.to_layer(end_s=10.0)
    got = sorted(zip(layer.label, layer.start_s.tolist(), layer.stop_s.tolist(), strict=True))
    assert got == [("grooming", 1.0, 4.0), ("grooming", 8.0, 10.0), ("rearing", 2.0, 5.0)]


def _sitting_then_walking_tracks():
    """Centre for 4 s, right open arm for 6 s, centre 2 s, a closed arm for 8 s (30 frames/s)."""
    time_s = np.arange(600) / 30.0
    t = Tracks.empty(time_s)
    xy = np.zeros((600, 2))
    xy[:120] = [320, 240]
    xy[120:300] = [420, 240]
    xy[300:360] = [320, 240]
    xy[360:] = [320, 340]
    t.position[:, 0, 0] = xy
    t.state[:] = FrameState.GOOD
    return t


ARENA = plus_maze((320, 240), 150, 30, arm_length_cm=30)


def test_the_automatic_zones_become_a_layer_with_group_labels():
    result = compute_assay(_sitting_then_walking_tracks(), ARENA, elevated_plus_maze(), start_s=0.0, duration_s=20.0)
    layer = zone_group_layer(result, ARENA)
    assert layer.label == ["centre", "open", "centre", "closed"] and layer.source == "auto:zones"
    np.testing.assert_allclose(layer.start_s, [0.0, 4.0, 10.0, 12.0], atol=1e-9)
    assert layer_onsets(layer, "open", 0.0, 20.0) == [pytest.approx(4.0)]
    assert layer_onsets(layer, "centre", 0.0, 20.0) == [pytest.approx(10.0)]  # the opening state is not an entry
    secs = layer_seconds(layer, 0.0, 20.0)
    assert secs["open"] == pytest.approx(result.values["open_time"])
    assert secs["closed"] == pytest.approx(result.values["closed_time"])


def test_comparison_of_a_hand_scoring_with_the_automatic_one_by_hand():
    result = compute_assay(_sitting_then_walking_tracks(), ARENA, elevated_plus_maze(), start_s=0.0, duration_s=20.0)
    auto = zone_group_layer(result, ARENA)  # centre 0-4, open 4-10, centre 10-12, closed 12-20
    s = ManualScore(plus_maze_scheme())
    for label, t in (("centre", 0.0), ("open", 4.5), ("centre", 10.0), ("closed", 12.5)):
        s.press(label, t)  # the person is half a second late twice
    c = compare_layers(s.to_layer(20.0), auto, 0.0, 20.0, tolerance_s=1.0)
    assert c["labels"]["open"]["manual_s"] == pytest.approx(5.5)
    assert c["labels"]["open"]["automatic_s"] == pytest.approx(6.0)
    assert c["labels"]["open"]["difference_s"] == pytest.approx(0.5)
    assert c["labels"]["open"]["overlap_share"] == pytest.approx(5.5 / 6.0)
    assert (c["labels"]["open"]["manual_events"], c["labels"]["open"]["automatic_events"],
            c["labels"]["open"]["matched_events"]) == (1, 1, 1)
    assert c["labels"]["closed"]["recall"] == 1.0 and c["labels"]["closed"]["precision"] == 1.0
    assert c["agreement_share"] == pytest.approx(19.0 / 20.0)
    # manual: centre 7, closed 7.5, open 5.5; automatic: centre 6, closed 8, open 6
    chance = (7 * 6 + 7.5 * 8 + 5.5 * 6) / 400.0
    assert c["kappa"] == pytest.approx((0.95 - chance) / (1 - chance))
    assert c["unscored_manual_s"] == 0.0
    # with a tolerance tighter than the person's delay nothing matches
    tight = compare_layers(s.to_layer(20.0), auto, 0.0, 20.0, tolerance_s=0.2)
    assert tight["labels"]["open"]["matched_events"] == 0 and tight["labels"]["open"]["recall"] == 0.0


def _comparison(open_m, open_a, n_m, n_a):
    return {"labels": {"open": {"manual_s": open_m, "automatic_s": open_a, "manual_events": n_m,
                                "automatic_events": n_a}}}


def test_agreement_across_videos_matches_hand_calculation():
    from vole.agreement import compare_totals
    from vole.scoring import agreement_across, agreement_across_words

    comps = [_comparison(10.0, 11.0, 2, 2), _comparison(20.0, 22.0, 4, 3), _comparison(30.0, 30.0, 5, 5),
             _comparison(5.0, 7.0, 1, 1)]
    a = agreement_across(comps)
    s = a["labels"]["open"]["seconds"]
    assert a["n_videos"] == 4 and s["manual"] == [10.0, 20.0, 30.0, 5.0]
    d = np.array([1.0, 2.0, 0.0, 2.0])  # software minus hand
    assert s["bias"] == pytest.approx(d.mean())
    assert s["sd"] == pytest.approx(d.std(ddof=1))
    assert s["lower"] == pytest.approx(d.mean() - 1.96 * d.std(ddof=1))
    assert s["icc_a1"] == pytest.approx(compare_totals([11.0, 22.0, 30.0, 7.0], [10.0, 20.0, 30.0, 5.0])["icc_a1"])
    assert 0.95 < s["icc_a1"] < 1.0
    assert a["labels"]["open"]["entries"]["bias"] == pytest.approx(-0.25)
    words = agreement_across_words(a, {"open": "open arms"})
    assert "Open arms, time" in words and "+1.2 s" in words and "rough" in words
    # a label one video never mentions counts as zero there by both
    comps.append({"labels": {"closed": {"manual_s": 3.0, "automatic_s": 3.0, "manual_events": 1,
                                        "automatic_events": 1}}})
    b = agreement_across(comps)
    assert b["labels"]["open"]["seconds"]["manual"][-1] == 0.0
    assert b["labels"]["closed"]["seconds"]["automatic"] == [0.0, 0.0, 0.0, 0.0, 3.0]
    assert "needs at least 3" in agreement_across_words(agreement_across(comps[:2]))


def _layer(spans):
    from vole.tracks import IntervalLayer

    return IntervalLayer(name="x", source="test", start_s=np.array([a for a, _, _ in spans], float),
                         stop_s=np.array([b for _, b, _ in spans], float), label=[lab for _, _, lab in spans],
                         individual=[""] * len(spans))


def test_orders_of_arm_entries_are_compared_by_hand():
    from vole.agreement import edit_distance
    from vole.scoring import (
        compare_sequences,
        layer_sequence,
        scheme_for,
        sequence_words,
        y_maze_scheme,
    )

    arms = ["arm_a", "arm_b", "arm_c"]
    # by hand: starts in A, then B, C, the middle, C again (a same-arm return), A
    manual = _layer([(0, 10, "arm_a"), (10, 20, "arm_b"), (20, 30, "arm_c"), (30, 32, "centre"),
                     (32, 40, "arm_c"), (40, 50, "arm_a")])
    # the software: the same without the return, and with every visit to the middle
    auto = _layer([(0, 9, "arm_a"), (9, 11, "centre"), (11, 19, "arm_b"), (19, 21, "centre"),
                   (21, 39, "arm_c"), (39, 41, "centre"), (41, 50, "arm_a")])
    assert layer_sequence(manual, arms, 0, 50) == ["arm_b", "arm_c", "arm_c", "arm_a"]
    assert layer_sequence(auto, arms, 0, 50) == ["arm_b", "arm_c", "arm_a"]
    assert layer_sequence(manual, arms, 15, 50) == ["arm_c", "arm_c", "arm_a"]  # B is where it was at 15 s
    assert layer_sequence(manual, arms, 0, 35) == ["arm_b", "arm_c", "arm_c"]
    c = compare_sequences(manual, auto, arms, 0, 50)
    assert (c["manual"], c["automatic"], c["differences"]) == ("BCCA", "BCA", 1)
    assert c["manual_alternation_pct"] == pytest.approx(0.0)  # BCC and CCA: neither alternates
    assert c["automatic_alternation_pct"] == pytest.approx(100.0)
    assert "you BCCA; software BCA" in sequence_words(c) and "1 entry" in sequence_words(c)
    same = compare_sequences(auto, auto, arms, 0, 50)
    assert same["differences"] == 0 and "same order of arm entries: BCA" in sequence_words(same)
    # the same label again after an unscored gap is not an entry
    gap = _layer([(0, 10, "arm_a"), (12, 20, "arm_a"), (20, 30, "arm_b")])
    assert layer_sequence(gap, arms, 0, 30) == ["arm_b"]
    assert "not defined" in sequence_words(compare_sequences(gap, gap, arms, 0, 30))
    assert edit_distance(list("ABCA"), list("ABA")) == 1 and edit_distance([], list("AB")) == 2
    assert edit_distance(list("ABC"), list("ACB")) == 2
    assert scheme_for("y_maze") == y_maze_scheme() and scheme_for("plus_maze").label_for_key("o") == "open"
    assert y_maze_scheme().label_for_key("b") == "arm_b"


def test_the_software_layer_of_a_y_maze_is_labelled_by_arm():
    from dataclasses import replace

    from vole.arena import y_maze
    from vole.measures import ZoneRule, compute_assay, y_maze_alternation
    from vole.scoring import zone_group_layer
    from vole.tracks import FrameState, Tracks

    arena = y_maze((300, 300), arm_length_px=100, arm_width_px=60, arm_length_cm=10.0)
    xy = np.array([(300.0, 300 - r) for r in range(80, -1, -10)] + [(300 + 0.866 * r, 300 + 0.5 * r)
                                                                 for r in range(10, 81, 10)])
    tr = Tracks.empty(np.arange(len(xy)) / 10.0)
    tr.position[:, 0, 0] = xy
    tr.state[:, 0] = FrameState.GOOD
    centre_rule = replace(y_maze_alternation(), zone_rule=ZoneRule(entry_depth_cm=2.0))  # points, no outlines
    layer = zone_group_layer(compute_assay(tr, arena, centre_rule), arena)
    assert layer.label == ["arm_a", "centre", "arm_b"]
    assert zone_group_layer(compute_assay(tr, arena, centre_rule), arena, by_zone=False).label[0] == "arms"


def test_the_whole_video_timeline_shows_the_software_and_the_hand_zone_on_every_frame():
    from vole.scoring import ZoneTimeline, hand_measures, labels_at, zone_timeline

    tracks = _sitting_then_walking_tracks()
    result = compute_assay(tracks, ARENA, elevated_plus_maze(), start_s=0.0, duration_s=20.0)
    s = ManualScore(plus_maze_scheme())
    for label, t in (("centre", 0.0), ("open", 4.5), ("centre", 10.0), ("closed", 14.0)):
        s.press(label, t)
    manual = s.to_layer(20.0)
    tl = zone_timeline(result, ARENA, tracks, manual)
    assert isinstance(tl, ZoneTimeline) and len(tl.software) == tracks.n_frames
    row = tl.row_at(int(tracks.frame[np.searchsorted(tracks.time_s, 6.0)]))
    assert tl.software[row] == "open" and tl.hand[row] == "open"
    assert tl.scored_s == pytest.approx((0.0, 20.0), abs=0.05)
    diffs = tl.differences()
    # automatic: centre 0-4, open 4-10, centre 10-12, closed 12-20; the person: open from 4.5, closed from 14
    assert [(d["software"], d["hand"]) for d in diffs] == [("open", "centre"), ("closed", "centre")]
    assert diffs[0]["start_s"] == pytest.approx(4.0, abs=0.11) and diffs[0]["stop_s"] == pytest.approx(4.5, abs=0.11)
    assert diffs[1]["stop_s"] - diffs[1]["start_s"] == pytest.approx(2.0, abs=0.11)
    assert [d["software"] for d in tl.differences(min_s=1.0)] == ["closed"]  # short ones skipped
    # the share of differing frames is the comparison's disagreement
    c = compare_layers(manual, zone_group_layer(result, ARENA), 0.0, 20.0)
    assert 1 - tl.differs().mean() == pytest.approx(c["agreement_share"], abs=0.02)
    # no hand scoring: nothing differs
    assert not zone_timeline(result, ARENA, tracks).differs().any()
    # a label is where the interval covers the time, not after it
    layer = s.to_layer(20.0)
    assert list(labels_at(layer, np.array([4.4, 4.5, 25.0]))) == ["centre", "open", None]

    rows = {r["zone"]: r for r in hand_measures(manual, zone_group_layer(result, ARENA),
                                                ["open", "closed", "centre"], (0.0, 20.0))}
    assert rows["open"]["hand_s"] == pytest.approx(5.5) and rows["open"]["software_s"] == pytest.approx(6.0)
    assert rows["closed"]["hand_entries"] == 1 and rows["closed"]["hand_first_s"] == pytest.approx(14.0)
    assert rows["centre"]["hand_first_s"] == 0.0 and rows["centre"]["hand_entries"] == 1
    assert rows["open"]["hand_share_pct"] == pytest.approx(27.5)
