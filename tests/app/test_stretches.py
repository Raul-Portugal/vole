"""Going to a stretch: a second before it begins, Next/Previous by item (second review, 2026-11-24)."""

from __future__ import annotations

import numpy as np

from vole.app.stretches import block_start, lead_in, runs, step


def test_lead_in_is_a_second_before_but_not_before_the_floor():
    assert lead_in(10.0) == 9.0
    assert lead_in(0.4) == 0.0
    assert lead_in(10.0, floor_s=9.5) == 9.5


def test_runs():
    assert runs(np.array([0, 1, 1, 0, 1], bool)) == [(1, 2), (4, 4)]
    assert runs(np.zeros(3, bool)) == []


def test_next_moves_by_item_even_inside_the_lead_in():
    starts, stops = [10.0, 10.5, 30.0], [10.2, 12.0, 31.0]
    # from the beginning: the first item
    assert step(starts, stops, None, 0.0, 1) == 0
    # shown from 9.0 s (a second before item 0): Next goes to item 1, not back to item 0
    assert step(starts, stops, 0, 9.0, 1) == 1
    # item 1's lead-in (9.5 s) lies before item 0's start: still item 1 -> item 2
    assert step(starts, stops, 1, 9.5, 1) == 2
    assert step(starts, stops, 2, 29.0, 1) is None
    assert step(starts, stops, 2, 29.0, -1) == 1
    # the user moved elsewhere: from where the video is now
    assert step(starts, stops, 0, 20.0, 1) == 2
    assert step(starts, stops, 0, 20.0, -1) == 1
    assert step([], [], None, 0.0, 1) is None


def test_a_click_on_a_mark_goes_to_where_it_begins():
    t = np.arange(10) * 0.1
    flagged = np.array([0, 0, 1, 1, 1, 0, 0, 0, 1, 0], bool)
    assert block_start(t, flagged, 0.35) == 0.2
    assert block_start(t, flagged, 0.6) is None
    assert block_start(t, flagged, 0.6, tolerance_s=0.25) == 0.2  # 0.4 is within reach
    assert block_start(t, flagged, 0.8) == 0.8
