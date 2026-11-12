"""The accuracy measures, checked against answers worked out by hand."""

import numpy as np
import pytest

from vole.evaluation.metrics import angle_difference, compare_tracks, path_length
from vole.tracks import BODY_CENTRE, NOSE, FrameState, Tracks


def straight_line_truth(n: int = 11) -> Tracks:
    """An animal 40 px long walking right along y = 100 at 10 px per frame, facing right."""
    tr = Tracks.empty(np.arange(n) / 10.0)  # 10 frames per second
    x = 100.0 + 10.0 * np.arange(n)
    tr.position[:, 0, tr.keypoint_index(BODY_CENTRE)] = np.c_[x, np.full(n, 100.0)]
    tr.position[:, 0, tr.keypoint_index(NOSE)] = np.c_[x + 20, np.full(n, 100.0)]
    tr.position[:, 0, tr.keypoint_index("tail_base")] = np.c_[x - 20, np.full(n, 100.0)]
    tr.state[:] = FrameState.GOOD
    tr.orientation[:] = 0.0
    tr.length[:] = 40.0
    tr.width[:] = 15.0
    tr.area[:] = 470.0
    tr.confidence[:] = 1.0
    return tr


def copy(tr: Tracks) -> Tracks:
    import copy as _copy

    return _copy.deepcopy(tr)


def test_perfect_prediction_scores_perfectly():
    truth = straight_line_truth()
    m = compare_tracks(copy(truth), truth, px_per_cm=10.0)
    assert m["frames"] == {"compared": 11, "truth_frames_not_analysed": 0, "present": 11, "hidden": 0, "absent": 0}
    assert m["found"]["rate_when_present"] == 1.0
    assert m["centre_error"]["px"]["max"] == 0.0
    assert m["centre_error"]["gross_errors"] == 0
    assert m["nose_error"]["px"]["median"] == 0.0
    assert m["heading_error"]["deg"]["max"] == 0.0 and m["heading_error"]["flip_rate"] == 0.0
    assert m["distance"]["truth_px"] == pytest.approx(100.0)
    assert m["distance"]["ratio"] == pytest.approx(1.0)


def test_centre_error_in_pixels_millimetres_and_body_lengths():
    truth = straight_line_truth()
    pred = copy(truth)
    k = pred.keypoint_index(BODY_CENTRE)
    pred.position[:, 0, k, 1] += 4.0  # every frame 4 px too low
    pred.position[0, 0, k] += [3.0, 0.0]  # frame 0: 3 right and 4 down -> 5 px
    m = compare_tracks(pred, truth, px_per_cm=10.0)
    px = m["centre_error"]["px"]
    assert px["n"] == 11
    assert px["median"] == pytest.approx(4.0)
    assert px["max"] == pytest.approx(5.0)
    assert px["mean"] == pytest.approx((10 * 4 + 5) / 11)
    # 10 px per cm -> 1 px = 1 mm; body length 40 px -> 4 px = 10%
    assert m["centre_error"]["mm"]["median"] == pytest.approx(4.0)
    assert m["centre_error"]["percent_body_length"]["median"] == pytest.approx(10.0)
    assert m["centre_error"]["gross_errors"] == 0  # none beyond half a body length (20 px)


def test_gross_errors_and_whether_they_were_marked_doubtful():
    truth = straight_line_truth()
    pred = copy(truth)
    k = pred.keypoint_index(BODY_CENTRE)
    pred.position[[2, 5, 8], 0, k, 1] += 25.0  # three frames more than half a body length off
    pred.state[[2, 5], 0] = FrameState.DOUBTFUL  # two of the three were flagged...
    pred.state[9, 0] = FrameState.DOUBTFUL  # ...and one good frame was flagged needlessly
    m = compare_tracks(pred, truth)
    assert m["centre_error"]["gross_errors"] == 3
    assert m["centre_error"]["gross_error_rate"] == pytest.approx(3 / 11)
    assert m["doubtful"]["problem_frames"] == 3
    assert m["doubtful"]["problems_marked"] == pytest.approx(2 / 3)
    assert m["doubtful"]["share_of_frames_marked"] == pytest.approx(3 / 11)


def test_not_found_is_wrong_when_present_and_right_when_absent():
    truth = straight_line_truth()
    truth.state[:3, 0] = FrameState.NOT_FOUND  # animal not yet in the arena for 3 frames
    truth.position[:3] = np.nan
    pred = copy(truth)
    # the tracker invents a position on one absent frame...
    pred.state[1, 0] = FrameState.GOOD
    pred.position[1, 0] = [[50.0, 50.0]] * 3
    # ...and loses the animal on two frames where it is there
    pred.state[[6, 7], 0] = FrameState.NOT_FOUND
    pred.position[[6, 7]] = np.nan
    m = compare_tracks(pred, truth)
    assert m["frames"]["absent"] == 3 and m["frames"]["present"] == 8
    assert m["found"]["positions_when_absent"] == 1
    assert m["found"]["rate_when_absent"] == pytest.approx(1 / 3)
    assert m["found"]["missed_when_present"] == 2
    assert m["found"]["rate_when_present"] == pytest.approx(6 / 8)
    assert m["doubtful"]["problem_frames"] == 1  # the invented position counts as a problem


def test_mostly_hidden_frames_are_set_aside():
    truth = straight_line_truth()
    visible = np.ones(11)
    visible[[4, 5]] = 0.2  # under an occluder
    pred = copy(truth)
    pred.state[[4, 5], 0] = FrameState.NOT_FOUND
    pred.position[[4, 5]] = np.nan
    m = compare_tracks(pred, truth, visible_fraction=visible)
    assert m["frames"]["hidden"] == 2 and m["frames"]["present"] == 9
    assert m["found"]["rate_when_present"] == 1.0  # not finding a hidden animal is not a miss


def test_heading_error_and_flips():
    truth = straight_line_truth()
    pred = copy(truth)
    pred.orientation[:, 0] = np.radians(10.0)
    pred.orientation[3, 0] = np.pi  # facing backwards on one frame
    pred.orientation[4, 0] = np.radians(-170.0)  # 170 degrees off the other way
    m = compare_tracks(pred, truth)
    assert m["heading_error"]["deg"]["median"] == pytest.approx(10.0)
    assert m["heading_error"]["deg"]["max"] == pytest.approx(180.0)
    assert m["heading_error"]["flip_rate"] == pytest.approx(2 / 11)


def test_angle_difference_wraps():
    d = angle_difference(np.radians([179.0, -179.0, 10.0]), np.radians([-179.0, 179.0, 350.0]))
    np.testing.assert_allclose(np.degrees(d), [-2.0, 2.0, 20.0], atol=1e-9)


def test_distance_ratio_and_jitter_while_the_animal_is_still():
    # truth: still for 60 frames (6 s), then walks 10 px per frame for 10 frames
    n = 71
    truth = Tracks.empty(np.arange(n) / 10.0)
    x = np.r_[np.full(61, 100.0), 100.0 + 10.0 * np.arange(1, 11)]
    truth.position[:, 0, 0] = np.c_[x, np.full(n, 100.0)]
    truth.state[:] = FrameState.GOOD
    truth.length[:] = 40.0
    pred = copy(truth)
    # tracking jitter: alternate +1 / -1 px in y on every frame
    pred.position[:, 0, 0, 1] += np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
    m = compare_tracks(pred, truth, px_per_cm=10.0)
    d = m["distance"]
    assert d["truth_px"] == pytest.approx(100.0)
    # while still: 60 steps of 2 px = 120 px in 6 s = 0.1 min -> 1200 px/min = 120 cm/min
    assert d["excess_while_resting_px"] == pytest.approx(120.0)
    assert d["resting_minutes"] == pytest.approx(0.1)
    assert d["excess_while_resting_px_per_min"] == pytest.approx(1200.0)
    assert d["excess_while_resting_cm_per_min"] == pytest.approx(120.0)
    # while walking: 10 steps of sqrt(10^2 + 2^2)
    assert d["reported_px"] == pytest.approx(120.0 + 10 * np.hypot(10, 2))


def test_frames_are_matched_by_frame_number_not_by_row():
    truth = straight_line_truth()
    pred = copy(truth)
    keep = np.array([0, 2, 4, 6, 8, 10])  # tracker analysed every other frame
    sub = Tracks.empty(pred.time_s[keep], frame=pred.frame[keep])
    sub.position[:] = pred.position[keep]
    sub.state[:] = pred.state[keep]
    sub.orientation[:] = pred.orientation[keep]
    m = compare_tracks(sub, truth)
    assert m["frames"]["compared"] == 6 and m["frames"]["truth_frames_not_analysed"] == 5
    assert m["centre_error"]["px"]["max"] == 0.0


def test_true_drift_while_resting_is_not_charged_to_the_tracker():
    # a resting animal whose centre drifts 0.05 px per frame (head movements); a perfect tracker
    # reports exactly that and must be credited with zero excess distance
    n = 61
    truth = Tracks.empty(np.arange(n) / 10.0)
    truth.position[:, 0, 0] = np.c_[100.0 + 0.05 * np.arange(n), np.full(n, 100.0)]
    truth.state[:] = FrameState.GOOD
    truth.length[:] = 40.0
    d = compare_tracks(copy(truth), truth, px_per_cm=10.0)["distance"]
    assert d["resting_minutes"] == pytest.approx(0.1)
    assert d["excess_while_resting_px"] == pytest.approx(0.0, abs=1e-4)


def test_path_length_skips_missing():
    xy = np.array([[0, 0], [3, 4], [np.nan, np.nan], [3, 4], [6, 8]], float)
    assert path_length(xy) == pytest.approx(10.0)
