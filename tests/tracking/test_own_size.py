"""'Too big to be the animal' is judged against the animal's own measured size once known."""

from __future__ import annotations

import numpy as np

from vole.tracking.classical.segment import Candidate, FrameScan
from vole.tracking.classical.tracker import ClassicalParams, _pick


def _candidate(core_area: int) -> Candidate:
    m = np.ones((1, 1), bool)
    return Candidate(x0=10, y0=10, loose=m, core=m, difference=np.ones((1, 1), np.float32), area=core_area,
                     core_area=core_area, strength=30.0, centroid=(10.0, 10.0), boundary=np.zeros((1, 1), bool))


def test_a_rearing_animal_larger_than_expected_is_kept_once_its_own_size_is_known():
    params, expected = ClassicalParams(), 432.0
    scan = FrameScan(candidates=[_candidate(1400)], outside_area=0.0)  # 3.2 x the expected size
    cand, _, _, foreign = _pick(scan, expected, None, np.inf, params)
    assert cand is None and foreign  # judged against the settings alone: refused as a hand
    cand, _, _, foreign = _pick(scan, expected, None, np.inf, params, own_area=800.0)
    assert cand is not None and not foreign  # 1.75 x the animal's own typical size


def test_something_three_times_the_animals_own_size_is_still_refused():
    params, expected = ClassicalParams(), 432.0
    scan = FrameScan(candidates=[_candidate(2500)], outside_area=0.0)
    cand, _, _, foreign = _pick(scan, expected, None, np.inf, params, own_area=800.0)
    assert cand is None and foreign
    # and an own size smaller than expected never lowers the limit
    scan = FrameScan(candidates=[_candidate(1200)], outside_area=0.0)
    cand, _, _, foreign = _pick(scan, expected, None, np.inf, params, own_area=200.0)
    assert cand is not None and not foreign


def test_something_reaching_in_from_outside_is_refused_whatever_the_animals_size():
    params, expected = ClassicalParams(), 432.0
    scan = FrameScan(candidates=[_candidate(500)], outside_area=0.5 * expected)
    cand, _, _, foreign = _pick(scan, expected, None, np.inf, params, own_area=2000.0)
    assert cand is None and foreign
