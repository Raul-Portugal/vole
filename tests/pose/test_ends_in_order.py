"""A pose model's nose and tail base kept the right way round from frame to frame (second review, 2026-11-24)."""

from __future__ import annotations

import numpy as np

from vole.pose.run import ends_in_order


def _walk(n: int = 60, turn: bool = False):
    t = np.arange(n) / 30.0
    centre = np.stack([100 + 2 * np.arange(n), 100 + 0 * t], 1).astype(float)
    angle = np.where(np.arange(n) > n // 2, np.pi, 0.0) if not turn else np.linspace(0, np.pi, n)
    head = np.stack([np.cos(angle), np.sin(angle)], 1)
    return t, centre + 20 * head, centre - 20 * head


def test_a_short_exchange_is_put_right():
    t, nose, tail = _walk(turn=True)
    bad_nose, bad_tail = nose.copy(), tail.copy()
    bad_nose[20:22], bad_tail[20:22] = tail[20:22], nose[20:22]
    flip = ends_in_order(t, bad_nose, bad_tail, nose, tail, 40.0)
    assert np.flatnonzero(flip).tolist() == [20, 21]


def test_a_real_turn_round_is_kept():
    t, nose, tail = _walk(turn=True)  # the animal turns round smoothly: the ends move, nothing is exchanged
    assert not ends_in_order(t, nose, tail, nose, tail, 40.0).any()


def test_frames_without_both_ends_are_left_alone():
    t, nose, tail = _walk(turn=True)
    nose[10:15] = np.nan
    flip = ends_in_order(t, nose, tail, nose, tail, 40.0)
    assert not flip.any()


def test_a_long_stretch_where_the_tracker_is_wrong_keeps_the_models_ends():
    """Review of 2026-11-24: the tracker reversed for 10 s must not reverse a sure model."""
    t, nose, tail = _walk(n=600, turn=True)
    tracker_nose, tracker_tail = nose.copy(), tail.copy()
    tracker_nose[200:500], tracker_tail[200:500] = tail[200:500], nose[200:500]
    scores = np.full((600, 2), 0.9)
    assert not ends_in_order(t, nose, tail, tracker_nose, tracker_tail, 40.0, scores).any()
