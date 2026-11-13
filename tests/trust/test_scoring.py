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
