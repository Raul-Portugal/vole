"""Corrections change a copy, never the tracker's output, and undo exactly."""

import numpy as np
import pytest

from vole.arena import plus_maze
from vole.corrections import (
    Correction,
    CorrectionError,
    apply_corrections,
    corrections_from_attrs,
    count_by_state,
    interpolate,
    manual_tracks,
    not_visible,
    set_point,
)
from vole.measures import compute_assay, elevated_plus_maze
from vole.tracks import FrameState, Outlines, Tracks, load_tracks, save_tracks


def make_tracks(n: int = 40) -> Tracks:
    """An animal walking right along y = 100 at 2 px per frame, frames numbered from 500, with
    one dropped frame (so times are uneven) and an outline on every frame."""
    frame = np.arange(n) + 500
    frame[20:] += 1  # video frame 520 is missing from the track
    time_s = (frame - 500) / 30.0
    t = Tracks.empty(time_s, frame=frame)
    x = 100.0 + 2.0 * np.arange(n)
    t.position[:, 0, 0] = np.c_[x, np.full(n, 100.0)]
    t.position[:, 0, 1] = np.c_[x + 10, np.full(n, 100.0)]
    t.position[:, 0, 2] = np.c_[x - 10, np.full(n, 100.0)]
    t.confidence[:] = 0.9
    t.frame_confidence[:] = 0.9
    t.state[:] = FrameState.GOOD
    t.area[:], t.orientation[:], t.length[:], t.width[:] = 300.0, 0.0, 20.0, 8.0
    square = np.array([[-5, -5], [5, -5], [5, 5], [-5, 5]], float)
    t.outlines = Outlines.from_polygons([[square + [xi, 100.0]] for xi in x])
    t.attrs["tracker"] = "test"
    return t


def test_the_trackers_output_is_never_changed():
    raw = make_tracks()
    before = (raw.position.copy(), raw.state.copy(), raw.outlines.points.copy(), dict(raw.attrs))
    apply_corrections(raw, [set_point(505, 1.0, 2.0), not_visible(510, 515), interpolate(525, 530)])
    np.testing.assert_array_equal(raw.position, before[0])
    np.testing.assert_array_equal(raw.state, before[1])
    np.testing.assert_array_equal(raw.outlines.points, before[2])
    assert raw.attrs == before[3]


def test_set_point_marks_the_frame_corrected_and_drops_what_the_tracker_said_about_it():
    raw = make_tracks()
    out = apply_corrections(raw, [set_point(505, 111.5, 97.0)])
    row = 5
    np.testing.assert_allclose(out.point("body_centre")[row], [111.5, 97.0])
    assert out.state[row, 0] == FrameState.CORRECTED
    assert np.isnan(out.point("nose")[row]).all() and np.isnan(out.point("tail_base")[row]).all()
    assert len(out.outlines.get(row)) == 0 and np.isnan(out.orientation[row, 0])
    # every other frame is exactly as the tracker left it
    others = np.arange(raw.n_frames) != row
    np.testing.assert_array_equal(out.position[others], raw.position[others])
    np.testing.assert_array_equal(out.state[others], raw.state[others])
    for r in (row - 1, row + 1):
        np.testing.assert_array_equal(out.outlines.get(r), raw.outlines.get(r))


def test_points_added_to_a_corrected_frame_are_kept_and_give_a_heading():
    raw = make_tracks()
    out = apply_corrections(raw, [set_point(505, 110, 100), set_point(505, 110, 120, "nose"),
                                  set_point(505, 110, 90, "tail_base")])
    np.testing.assert_allclose(out.point("body_centre")[5], [110, 100])
    np.testing.assert_allclose(out.point("nose")[5], [110, 120])
    assert out.orientation[5, 0] == pytest.approx(np.pi / 2)  # facing down the picture


def test_undo_is_exact():
    raw = make_tracks()
    steps = [set_point(505, 1.0, 2.0), not_visible(510, 515), set_point(530, 300, 100), interpolate(525, 530)]
    with_all = apply_corrections(raw, steps)
    undone = apply_corrections(raw, steps[:-1])
    again = apply_corrections(raw, steps[:-1])
    np.testing.assert_array_equal(undone.position, again.position)
    assert not np.array_equal(with_all.state, undone.state)
    nothing = apply_corrections(raw, [])
    np.testing.assert_array_equal(nothing.position, raw.position)
    np.testing.assert_array_equal(nothing.outlines.offsets, raw.outlines.offsets)


def test_not_visible_removes_positions_for_the_whole_stretch():
    raw = make_tracks()
    out = apply_corrections(raw, [not_visible(515, 510)])  # given backwards: still frames 510-515
    rows = slice(10, 16)
    assert np.isnan(out.position[rows]).all()
    assert (out.state[rows, 0] == FrameState.NOT_FOUND).all()
    assert out.state[9, 0] == FrameState.GOOD and out.state[16, 0] == FrameState.GOOD
    out.validate()


def test_interpolation_is_a_straight_line_in_time_not_in_frame_count():
    raw = make_tracks()
    # video frames 518..523; frame 520 is missing, so the track rows are 518, 519, 521, 522, 523
    out = apply_corrections(raw, [set_point(518, 0.0, 0.0), set_point(523, 50.0, 100.0), interpolate(518, 523)])
    rows = [18, 19, 20, 21, 22]
    assert [int(raw.frame[r]) for r in rows] == [518, 519, 521, 522, 523]
    centre = out.point("body_centre")
    np.testing.assert_allclose(centre[19], [10.0, 20.0], atol=1e-4)  # 1/5 of the time
    np.testing.assert_allclose(centre[20], [30.0, 60.0], atol=1e-4)  # 3/5: the dropped frame counts
    np.testing.assert_allclose(centre[21], [40.0, 80.0], atol=1e-4)
    assert [int(out.state[r, 0]) for r in rows] == [FrameState.CORRECTED, FrameState.INTERPOLATED,
                                                    FrameState.INTERPOLATED, FrameState.INTERPOLATED,
                                                    FrameState.CORRECTED]
    assert np.isnan(out.point("nose")[20]).all()


def test_errors_are_plain_and_nothing_is_half_applied():
    raw = make_tracks()
    with pytest.raises(CorrectionError, match="was not analysed"):
        apply_corrections(raw, [set_point(520, 1, 1)])  # the dropped frame
    with pytest.raises(CorrectionError, match="position at both ends"):
        apply_corrections(raw, [not_visible(530), interpolate(525, 530)])
    with pytest.raises(CorrectionError):
        Correction("set_point", 5)  # no position
    with pytest.raises(CorrectionError):
        Correction("interpolate", 5, 5)


def test_corrections_are_recorded_and_survive_the_track_file(tmp_path):
    raw = make_tracks()
    steps = [set_point(505, 1.0, 2.0), not_visible(510, 515)]
    out = apply_corrections(raw, steps)
    assert corrections_from_attrs(raw) == []
    path = save_tracks(out, tmp_path / "corrected.h5")
    back = load_tracks(path)
    assert corrections_from_attrs(back) == steps
    np.testing.assert_array_equal(back.state, out.state)
    assert count_by_state(back)["corrected"] == 1 and count_by_state(back)["not_found"] == 6


def test_a_correction_changes_the_measures_it_should():
    # a plus maze with horizontal open arms; the animal sits in the centre square the whole time
    arena = plus_maze((320, 240), 150, 30, arm_length_cm=30)
    time_s = np.arange(300) / 30.0
    raw = Tracks.empty(time_s)
    raw.position[:, 0, 0] = [320, 240]
    raw.state[:] = FrameState.GOOD
    definition = elevated_plus_maze()
    before = compute_assay(raw, arena, definition, start_s=0.0, duration_s=10.0).values
    assert before["centre_time"] == pytest.approx(10.0) and before["open_time"] == 0.0
    # the user says: from frame 150 to 299 the animal was really well inside the right open arm
    steps = [set_point(150, 420, 240), set_point(299, 420, 240), interpolate(150, 299)]
    after = compute_assay(apply_corrections(raw, steps), arena, definition, start_s=0.0, duration_s=10.0).values
    assert after["open_time"] == pytest.approx(5.0, abs=0.04)
    assert after["centre_time"] == pytest.approx(5.0, abs=0.04)
    assert after["open_entries"] == 1


def test_manual_tracking_fills_in_between_clicks_and_nowhere_else():
    time_s = np.arange(31) / 30.0
    clicks = {0: (0.0, 0.0), 10: (100.0, 0.0), 20: None, 30: (300.0, 50.0)}
    t = manual_tracks(time_s, clicks, scorer="AB")
    assert t.keypoints == ["body_centre"] and t.attrs["tracker"] == "manual" and t.attrs["n_clicks"] == 4
    centre = t.point("body_centre")
    np.testing.assert_allclose(centre[5], [50.0, 0.0], atol=1e-4)
    assert t.state[0, 0] == FrameState.CORRECTED and t.state[5, 0] == FrameState.INTERPOLATED
    assert t.state[20, 0] == FrameState.NOT_FOUND
    # nothing is invented next to a "not visible" mark
    assert np.isnan(centre[11:20]).all() and np.isnan(centre[21:30]).all()
    assert (t.state[11:20, 0] == FrameState.NOT_ANALYSED).all()
    assert "corrections" not in t.attrs


def test_corrections_are_described_in_plain_words():
    from vole.corrections import describe

    t = make_tracks()
    f = [int(v) for v in t.frame]
    assert describe(set_point(f[3], 1.0, 2.0)) == f"Frame {f[3]}: body centre placed by hand"
    with_time = describe(set_point(f[3], 1.0, 2.0), t)
    assert with_time == f"Frame {f[3]} ({float(t.time_s[3]):.1f} s): body centre placed by hand"
    assert describe(not_visible(f[3]), t).endswith("animal marked as not visible")
    line = describe(interpolate(f[3], f[9]), t)
    assert line == (f"Frames {f[3]} to {f[9]} ({float(t.time_s[3]):.1f} s to {float(t.time_s[9]):.1f} s): "
                    "body centre on a straight line between the two ends")
    assert describe(not_visible(f[3], f[9])) == f"Frames {f[3]} to {f[9]}: animal marked as not visible"
