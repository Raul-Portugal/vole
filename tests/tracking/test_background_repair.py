"""An animal that hardly moves must not become part of the learned empty arena."""

import cv2
import numpy as np

from vole.tracking.classical.background import build_background
from vole.tracking.classical.segment import SearchArea, SegmentParams
from vole.tracking.classical.tracker import (
    MOUSE_AREA_SHARE,
    ClassicalParams,
    _relearn_beyond_the_floor,
    _uncover_resting_animal,
)

BODY = 30.0
AREA = MOUSE_AREA_SHARE * BODY**2


def _frame(centre, floor_mask, rng):
    img = np.where(floor_mask, 200.0, 60.0) + rng.normal(0, 1.0, floor_mask.shape)
    cv2.ellipse(img, centre, (15, 8), 0, 0, 360, 110.0, -1)  # the animal: darker than the floor
    return np.clip(img, 0, 255).astype(np.uint8)


def _scene():
    rng = np.random.default_rng(0)
    floor = np.zeros((120, 160), bool)
    floor[30:90, 20:140] = True
    search = SearchArea.build(floor, floor.shape, tolerance_px=0.5 * BODY, watch_px=BODY, thin_width=0.2 * BODY)
    seg = SegmentParams(min_area=0.1 * AREA)
    return rng, floor, search, seg


def test_an_animal_resting_for_95_percent_of_the_samples_is_uncovered():
    rng, floor, search, seg = _scene()
    rest, elsewhere = (60, 60), (115, 60)
    stack = np.stack([_frame(elsewhere if k < 5 else rest, floor, rng) for k in range(100)])
    learned = build_background(stack, "dark", search.floor, resting_area=search.floor)
    assert learned.level[60, 60] < 130  # the plain rule took the animal for floor: the failure
    repaired = _uncover_resting_animal(stack, learned, search, seg, AREA, ClassicalParams())
    assert abs(repaired.level[60, 60] - 200) < 5
    assert abs(repaired.level[60, 115] - 200) < 5  # and nothing was damaged where it walked


def test_nothing_changes_when_no_animal_was_absorbed():
    rng, floor, search, seg = _scene()
    stack = np.stack([_frame((30 + k, 60), floor, rng) for k in range(100)])
    learned = build_background(stack, "dark", search.floor, resting_area=search.floor)
    repaired = _uncover_resting_animal(stack, learned, search, seg, AREA, ClassicalParams())
    np.testing.assert_array_equal(repaired.level, learned.level)


def test_a_wall_the_animal_leans_on_most_of_the_time_is_learned_from_frames_without_it():
    rng, floor, search, seg = _scene()
    # the animal sits against the top edge, its back over the dark surround, in 90 of 100 samples
    stack = np.stack([_frame((115, 60) if k < 10 else (60, 32), floor, rng) for k in range(100)])
    learned = build_background(stack, "dark", search.floor, resting_area=search.floor)
    learned = _uncover_resting_animal(stack, learned, search, seg, AREA, ClassicalParams())
    assert learned.level[27, 60] > 90  # just beyond the floor edge the animal (110) was kept
    relearned = _relearn_beyond_the_floor(stack, learned, search, seg, AREA, ClassicalParams())
    assert abs(relearned.level[27, 60] - 60) < 5  # now the surround's own grey
