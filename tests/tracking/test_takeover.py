"""Leaving a false spot behind: a still, faint region is given up for a much stronger one that moves."""

from __future__ import annotations

import numpy as np

from vole.tracking.classical.segment import Candidate
from vole.tracking.classical.tracker import _Takeover

BODY = 16.0
JUMP = 1.5 * BODY


def _cand(x: float, y: float, core_area: int, strength: float) -> Candidate:
    m = np.ones((1, 1), bool)
    return Candidate(x0=int(x), y0=int(y), loose=m, core=m, difference=np.ones((1, 1), np.float32),
                     area=core_area, core_area=core_area, strength=strength, centroid=(x, y),
                     boundary=np.zeros((1, 1), bool))


def _run(spot: Candidate, mover_path: list, fps: float = 25.0) -> tuple:
    tk = _Takeover(BODY)
    for k, (mx, my) in enumerate(mover_path):
        mover = _cand(mx, my, 100, 100.0)
        out = tk.check(k / fps, spot, [spot, mover], JUMP)
        if out is not None:
            return k / fps, out
    return None, None



def test_a_still_faint_spot_is_left_for_a_stronger_region_moving_elsewhere():
    spot = _cand(46, 102, 50, 22.0)
    path = [(60 + 0.4 * k, 40.0) for k in range(60)]
    t, out = _run(spot, path)
    assert out is not None and out.centroid[1] == 40.0
    assert 1.0 <= t < 1.1


def test_a_resting_animal_is_kept_when_the_other_region_is_also_still():
    spot = _cand(46, 102, 50, 22.0)
    t, out = _run(spot, [(60.0, 40.0)] * 100)
    assert out is None


def test_a_moving_animal_is_kept_whatever_else_is_in_view():
    tk = _Takeover(BODY)
    strong = _cand(60, 40, 100, 100.0)
    for k in range(100):
        animal = _cand(46 + 0.3 * k, 102, 50, 22.0)  # moving 7.5 px/s: not still
        assert tk.check(k / 25, animal, [animal, strong], JUMP) is None


def test_a_rival_only_as_strong_as_the_followed_region_is_not_taken():
    tk = _Takeover(BODY)
    spot = _cand(46, 102, 50, 22.0)
    for k in range(100):
        other = _cand(60 + 0.4 * k, 40, 50, 30.0)  # 1.4x, under the ratio
        assert tk.check(k / 25, spot, [spot, other], JUMP) is None


def test_the_one_second_starts_again_when_the_strong_region_vanishes():
    tk = _Takeover(BODY)
    spot = _cand(46, 102, 50, 22.0)
    for k in range(60):
        cands = [spot] if k == 20 else [spot, _cand(60 + 0.4 * k, 40, 100, 100.0)]
        out = tk.check(k / 25, spot, cands, JUMP)
        if out is not None:
            break
    assert out is not None and k >= 21 + 25
