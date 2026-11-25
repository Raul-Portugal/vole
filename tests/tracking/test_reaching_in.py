"""The band around the arena watched for hands: only change that crosses it counts."""

import numpy as np

from vole.tracking.classical.background import BackgroundModel, build_background
from vole.tracking.classical.segment import SearchArea, scan_frame


def setup():
    h, w = 200, 200
    floor = np.zeros((h, w), bool)
    floor[60:140, 60:140] = True
    area = SearchArea.build(floor, (h, w), tolerance_px=6, watch_px=30, thin_width=4)
    bg = BackgroundModel(level=np.full((h, w), 200, np.float32), noise=np.full((h, w), 2, np.float32),
                         polarity="dark", n_samples=50)
    return area, bg


def test_an_arm_crossing_the_band_counts_and_a_patch_on_the_wall_does_not():
    area, bg = setup()
    frame = np.full((200, 200), 200, np.uint8)
    frame[20:32, 20:32] = 60  # a dark patch out on the wall: not joined to the arena's edge
    scan = scan_frame(frame, bg, area=area)
    assert scan.outside_area == 0
    frame[:] = 200
    frame[0:100, 90:110] = 60  # an arm from the edge of the picture down onto the floor
    scan = scan_frame(frame, bg, area=area)
    assert scan.outside_area > 200


def test_a_reflection_beside_the_arena_that_does_not_reach_the_outer_line_does_not_count():
    area, bg = setup()
    frame = np.full((200, 200), 200, np.uint8)
    frame[40:56, 90:110] = 60  # just outside the tolerance band, against the arena's edge
    assert scan_frame(frame, bg, area=area).outside_area == 0


def test_usual_change_is_what_a_pixel_shows_often():
    rng = np.random.default_rng(0)
    stack = np.full((40, 30, 30), 200, np.uint8) + rng.integers(0, 3, (40, 30, 30)).astype(np.uint8)
    stack[::3, 5, 5] = 120  # a light flickering on a wall in a third of the frames
    bg = build_background(stack, "dark", allow_resting=False)
    assert bg.usual_change[5, 5] > 60
    assert bg.usual_change[20, 20] < 5


def test_an_animal_leaning_out_is_not_a_hand_but_a_hand_holding_it_is():
    from vole.tracking.classical.segment import Candidate, FrameScan
    from vole.tracking.classical.tracker import ClassicalParams, _foreign

    params, expected = ClassicalParams(), 400.0
    animal = Candidate.__new__(Candidate)
    animal.core_area, animal.strength = 350.0, 80.0
    leaning = FrameScan(candidates=[animal], outside_area=300.0, outside_beside_animal=300.0)
    assert not _foreign(leaning, expected, params)  # 650 px in all: an animal rearing out
    holding = FrameScan(candidates=[animal], outside_area=1500.0, outside_beside_animal=1500.0)
    assert _foreign(holding, expected, params)  # 1850 px: more than 3 animals, a hand
    apart = FrameScan(candidates=[animal], outside_area=300.0, outside_beside_animal=0.0)
    assert _foreign(apart, expected, params)  # crossing the band away from the animal


def test_a_large_faint_patch_beside_the_animal_is_lighting_but_a_dark_one_is_a_hand():
    from vole.tracking.classical.segment import Candidate, FrameScan
    from vole.tracking.classical.tracker import ClassicalParams, _foreign

    params, expected = ClassicalParams(), 300.0

    def cand(area: float, strength: float) -> Candidate:
        c = Candidate.__new__(Candidate)
        c.core_area, c.strength = area, strength
        return c

    mouse = cand(300.0, 86.0)
    assert not _foreign(FrameScan(candidates=[cand(1500.0, 15.0), mouse], outside_area=0.0), expected, params)
    assert _foreign(FrameScan(candidates=[cand(1500.0, 70.0), mouse], outside_area=0.0), expected, params)
    # with no animal in view to compare with, anything that large still counts
    assert _foreign(FrameScan(candidates=[cand(1500.0, 15.0)], outside_area=0.0), expected, params)


def test_faint_change_crossing_the_band_beside_an_animal_is_lighting_but_a_strong_one_is_a_hand():
    """The room's light shifting on the ground around an elevated maze crosses the band, large and
    faint; a hand reaching in is about as strong as the animal."""
    from vole.tracking.classical.tracker import ClassicalParams, _foreign, _pick

    area, bg = setup()
    params = ClassicalParams()
    frame = np.full((200, 200), 200, np.uint8)
    frame[95:105, 75:95] = 80  # the animal on the floor, 120 grey levels darker
    frame[0:58, 0:200] = 225  # the ground above the arena 25 levels lighter, across the band
    scan = scan_frame(frame, bg, area=area)
    assert scan.outside_area > 1000 and scan.outside_parts
    assert _foreign(scan, 200.0, params)  # still something in view (a white sleeve looks the same)
    assert not _foreign(scan, 200.0, params, ignore_faint_outside=True)
    cand, _, _, seen = _pick(scan, 200.0, None, np.inf, params)
    assert cand is not None and seen  # the animal is read, and the frame stays marked
    frame[0:58, 0:200] = 200
    frame[0:100, 140:156] = 80  # a hand as dark as the animal, reaching in
    scan = scan_frame(frame, bg, area=area)
    assert _foreign(scan, 200.0, params, ignore_faint_outside=True)
    assert _pick(scan, 200.0, None, np.inf, params)[0] is None
    frame[:] = 200
    frame[0:58, 0:200] = 225  # the lighter ground with no animal in view to compare: still counts
    assert _foreign(scan_frame(frame, bg, area=area), 200.0, params, ignore_faint_outside=True)
