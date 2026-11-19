"""Exchanging two animals' names from a frame on, and checking a listed contact (milestone 6)."""

from __future__ import annotations

import numpy as np
import pytest

from vole.corrections import (
    CorrectionError,
    apply_corrections,
    contacts_to_check,
    describe,
    exchange_names,
    names_checked,
    set_point,
)
from vole.tracks import CLASSICAL_KEYPOINTS, FrameState, Outlines, Tracks


def _pair() -> Tracks:
    T = 10
    tr = Tracks.empty(np.arange(T) / 10.0, individuals=["a", "b"], keypoints=CLASSICAL_KEYPOINTS)
    tr.position[:, 0, :] = [10.0, 10.0]
    tr.position[:, 1, :] = [90.0, 90.0]
    tr.state[:] = FrameState.GOOD
    tr.area[:, 0], tr.area[:, 1] = 1.0, 2.0
    sq = lambda x: np.array([[x, x], [x + 5, x], [x + 5, x + 5]], float)  # noqa: E731
    tr.outlines = Outlines.from_polygons([[sq(10), sq(90)] for _ in range(T)])
    tr.attrs["contacts"] = [
        {"start_s": 0.3, "stop_s": 0.4, "animals": [0, 1], "animal_names": ["a", "b"], "listed": True},
        {"start_s": 0.7, "stop_s": 0.7, "animals": [0, 1], "animal_names": ["a", "b"], "listed": True},
        {"start_s": 0.1, "stop_s": 0.1, "animals": [0, 1], "animal_names": ["a", "b"], "listed": False},
    ]
    return tr


def test_exchange_from_a_frame_on_moves_everything_and_leaves_the_tracker_output_alone():
    tr = _pair()
    before = tr.position.copy()
    out = apply_corrections(tr, [exchange_names(5, "a", "b")])
    assert np.array_equal(tr.position, before)  # the tracker's own output untouched
    assert np.all(out.position[:5, 0, 0] == [10, 10]) and np.all(out.position[5:, 0, 0] == [90, 90])
    assert np.all(out.area[5:, 0] == 2.0) and np.all(out.area[5:, 1] == 1.0)
    assert out.outlines.get(7, 0)[0, 0] == 90 and out.outlines.get(2, 0)[0, 0] == 10
    # exchanging twice gives the original back
    again = apply_corrections(tr, [exchange_names(5, "a", "b"), exchange_names(5, "a", "b")])
    assert np.array_equal(again.position, tr.position, equal_nan=True)
    # to a last frame only
    part = apply_corrections(tr, [exchange_names(5, "a", "b", last_frame=6)])
    assert part.position[6, 0, 0, 0] == 90 and part.position[7, 0, 0, 0] == 10


def test_a_point_set_before_an_exchange_moves_with_the_name():
    tr = _pair()
    out = apply_corrections(tr, [set_point(8, 50.0, 50.0, individual="a"), exchange_names(5, "a", "b")])
    assert tuple(out.position[8, 1, 0]) == (50.0, 50.0)
    assert out.state[8, 1] == FrameState.CORRECTED
    assert len(out.outlines.get(8, 1)) == 0 and len(out.outlines.get(8, 0)) == 3


def test_contacts_still_to_check():
    tr = _pair()
    assert [c["start_s"] for c in contacts_to_check(tr, [])] == [0.3, 0.7]
    assert [c["start_s"] for c in contacts_to_check(tr, [names_checked(4, "a", "b")])] == [0.7]
    assert contacts_to_check(tr, [names_checked(4, "a", "b"), exchange_names(8, "b", "a")]) == []


def test_refused_and_described():
    with pytest.raises(CorrectionError):
        exchange_names(3, "a", "a")
    with pytest.raises(CorrectionError):
        apply_corrections(_pair(), [exchange_names(3, "a", "zed")])
    assert "exchanged" in describe(exchange_names(5, "a", "b"), _pair())
    assert "checked" in describe(names_checked(5, "a", "b"))
