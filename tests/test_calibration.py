"""A threshold suggested from a person's scoring (vole.calibration)."""
from __future__ import annotations

import numpy as np
import pytest

from vole.calibration import ScoredMouse, candidate_thresholds, suggest_threshold, suggestion_words
from vole.measures.immobility import ImmobilityRule
from vole.scoring import IMMOBILE, MOBILE
from vole.tracks import FrameState, IntervalLayer, Tracks

RULE = ImmobilityRule(signal="flow_residual", threshold=0.30)


def _mouse(pattern: list[tuple[float, float, str]], fps: float = 10.0, signal: str = "flow_residual"):
    """Stretches of (seconds, movement per second, the person's label): the tracks and the person's layer."""
    values, starts, stops, labels = [], [], [], []
    t = 0.0
    for seconds, value, lab in pattern:
        values += [value] * int(round(seconds * fps))
        starts.append(t)
        stops.append(t + seconds)
        labels.append(lab)
        t += seconds
    n = len(values)
    tracks = Tracks.empty(np.arange(n) / fps)
    tracks.state[:] = FrameState.GOOD
    tracks.position[:, 0, :, :] = 1.0
    tracks.signals[signal] = np.asarray(values, np.float32)[:, None]
    layer = IntervalLayer(name="manual", source="manual:test", start_s=np.array(starts), stop_s=np.array(stops),
                          label=labels, individual=[""] * len(labels))
    return tracks, layer, (0.0, t)


# still (0.15), moving (0.6), and small movements the person calls moving (0.25): the threshold in use (0.30)
# counts the small movements as still
PATTERN = [(20, 0.6, MOBILE), (30, 0.15, IMMOBILE), (15, 0.25, MOBILE), (25, 0.15, IMMOBILE), (10, 0.6, MOBILE),
           (20, 0.25, MOBILE), (30, 0.15, IMMOBILE)]


def test_the_suggestion_follows_the_persons_scoring_and_is_checked_on_the_other_mice():
    mice = []
    for name, pattern in (("a", PATTERN), ("b", PATTERN[::-1])):
        tracks, layer, stretch = _mouse(pattern)
        mice.append(ScoredMouse(name, tracks, 0, layer, stretch))
    s = suggest_threshold(mice, RULE)
    assert s is not None and s.n_mice == 2 and s.current == 0.30
    assert 0.15 < s.threshold <= 0.25
    assert s.agree > 0.97 and s.agree_current < 0.8
    assert s.left_out_s == pytest.approx(2 * 5 * 3.0, abs=1.5)  # 1.5 s each side of 5 changes per mouse
    assert [h["name"] for h in s.held_out] == ["a", "b"]
    assert all(0.15 < h["threshold"] <= 0.25 and h["agree"] > 0.97 for h in s.held_out)
    assert all(abs(h["software_s"] - h["person_s"]) < 5 for h in s.held_out)
    words = suggestion_words(s)
    assert "2 mice" in words and f"{s.threshold:g}" in words and "chosen on the others" in words


def test_one_mouse_gets_a_suggestion_with_a_caution_and_too_little_or_old_tracks_get_none():
    tracks, layer, stretch = _mouse(PATTERN)
    s = suggest_threshold([ScoredMouse("a", tracks, 0, layer, stretch)], RULE)
    assert s is not None and not s.held_out and "score a second mouse" in suggestion_words(s)
    short, layer, stretch = _mouse([(10, 0.6, MOBILE), (10, 0.15, IMMOBILE)])
    assert suggest_threshold([ScoredMouse("a", short, 0, layer, stretch)], RULE) is None  # under 30 s
    old, layer, stretch = _mouse(PATTERN, signal="changed_share")  # made before the flow signal
    assert suggest_threshold([ScoredMouse("a", old, 0, layer, stretch)], RULE) is None


def test_the_candidates_are_the_boxes_range():
    grid = candidate_thresholds("flow_residual")
    assert grid[0] == pytest.approx(0.02) and grid[-1] == pytest.approx(1.0) and 0.30 in grid


def test_a_suggestion_equal_to_the_threshold_in_use_says_so():
    tracks, layer, stretch = _mouse(PATTERN)
    s = suggest_threshold([ScoredMouse("a", tracks, 0, layer, stretch)], RULE)
    same = type(s)(**{**s.__dict__, "current": s.threshold})
    assert "already agrees best with you" in suggestion_words(same)
