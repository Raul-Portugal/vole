"""The list of corrections on the Review step, and tracking by hand."""

from __future__ import annotations

import numpy as np
import pytest
from PySide6.QtCore import Qt

from vole.app.mark_by_hand import MarkByHandDialog, frames_to_mark
from vole.app.page_review import track_comparison_words
from vole.corrections import interpolate, not_visible, set_point
from vole.tracks import FrameState

from .conftest import process_until
from .test_trust_pages import click, go_to, key, open_review, open_validate, session  # noqa: F401


# ---------------------------------------------------------------------------- the list
def test_the_list_has_one_line_per_correction_oldest_first(session):  # noqa: F811
    s, k = session
    r = s.results[k]
    page = open_review(s)
    assert page.correction_rows == [] and page.no_corrections_line.isVisible()
    a, b = int(r.tracks.frame[30]), int(r.tracks.frame[50])
    s.add_correction(k, set_point(a, 100.0, 100.0))
    s.add_correction(k, set_point(b, 200.0, 150.0))
    lines = s.correction_lines(k)
    assert len(page.correction_rows) == 2 and not page.no_corrections_line.isVisible()
    assert [line.property("fullText") for line, _ in page.correction_rows] == lines
    s.add_correction(k, interpolate(a, b))
    assert len(page.correction_rows) == 3
    page.undo_button.click()
    assert len(page.correction_rows) == 2
    page.shutdown()


def test_take_back_removes_that_correction_only(session):  # noqa: F811
    s, k = session
    r = s.results[k]
    page = open_review(s)
    a, b = int(r.tracks.frame[30]), int(r.tracks.frame[50])
    s.add_correction(k, set_point(a, 100.0, 100.0))
    s.add_correction(k, set_point(b, 200.0, 150.0))
    page.correction_rows[0][1].click()
    assert [c.frame for c in r.corrections] == [b]
    assert len(page.correction_rows) == 1
    assert "Took back" in page.status.text()
    assert page.redo_button.isEnabled()
    page.shutdown()


def test_taking_back_a_correction_that_a_later_one_needs_shows_the_reason(session):  # noqa: F811
    s, k = session
    r = s.results[k]
    page = open_review(s)
    f0, f1, f2 = (int(r.tracks.frame[i]) for i in (30, 60, 70))
    for c in (not_visible(f0), set_point(f0, 5.0, 5.0), set_point(f2, 300.0, 5.0), interpolate(f0, f1)):
        s.add_correction(k, c)
    before = list(r.corrections)
    page.correction_rows[1][1].click()  # the straight line needs the point placed on its first frame
    assert r.corrections == before and not r.undone
    assert len(page.correction_rows) == 4
    assert "later correction depends on this one" in page.status.text()
    page.correction_rows[3][1].click()  # the later one can go, then the first
    page.correction_rows[1][1].click()
    assert [c.kind for c in r.corrections] == ["not_visible", "set_point"]
    assert r.corrections[1].frame == f2
    page.shutdown()


def test_clicking_a_line_moves_the_video_to_its_frame(session):  # noqa: F811
    s, k = session
    r = s.results[k]
    page = open_review(s)
    a, b = int(r.tracks.frame[30]), int(r.tracks.frame[50])
    s.add_correction(k, set_point(a, 100.0, 100.0))
    s.add_correction(k, set_point(b, 200.0, 150.0))
    page.correction_rows[1][0].click()
    process_until(lambda: page.current == b)
    page.correction_rows[0][0].click()
    process_until(lambda: page.current == a)
    page.shutdown()


def test_the_list_scrolls_inside_itself_and_stays_compact(session):  # noqa: F811
    s, k = session
    r = s.results[k]
    page = open_review(s)
    for i in range(20, 40):
        s.add_correction(k, set_point(int(r.tracks.frame[i]), 100.0 + i, 100.0))
    assert len(page.correction_rows) == 20
    assert page.corrections_scroll.height() <= 90
    process_until(lambda: page.corrections_scroll.verticalScrollBar().maximum() > 0, timeout=5)
    page.clear_button.click()
    assert page.correction_rows == [] and page.no_corrections_line.isVisible()
    page.shutdown()


# ---------------------------------------------------------------------------- which frames
def test_frames_come_from_timestamps_not_from_the_frame_rate():
    # 10 fps nominal, but frames 5..9 were dropped: the time of frame 10 is 1.4 s, not 1.0 s
    time_s = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0, 2.1, 2.2, 2.3, 2.4])
    frame = np.arange(len(time_s))
    got = frames_to_mark(time_s, frame, (0.0, 2.5), 1.0)
    # targets 0, 1, 2: frame 0 at 0.0; 1.0 is nearest to 0.4 (frame 4) vs 1.4 (frame 5): 0.6 vs 0.4 -> frame 5;
    # 2.0 is frame 11
    assert got == [0, 5, 11]
    assert frames_to_mark(time_s, frame, (0.0, 2.5), 0.5) == [0, 4, 5, 6, 11]


def test_frames_stay_inside_the_window_and_are_not_repeated():
    time_s = np.arange(0, 20, 0.5)
    frame = np.arange(len(time_s)) * 2  # video frame numbers need not be 0, 1, 2...
    got = frames_to_mark(time_s, frame, (3.0, 8.2), 2.0)
    assert got == [12, 20, 28]  # 3, 5, 7 s; 9 s lies outside
    assert frames_to_mark(time_s, frame, (3.0, 3.1), 5.0) == [12]
    assert frames_to_mark(np.zeros(0), np.zeros(0, int), (0, 1), 1.0) == []


# ---------------------------------------------------------------------------- the window
@pytest.fixture()
def hand(qapp, session):  # noqa: F811
    from vole.app.arena_fit import PlusMazeFit  # noqa: F401

    s, k = session
    r = s.results[k]
    entry = s.video(k)
    d = MarkByHandDialog(entry.path, entry.index, r.tracks, tuple(r.analysis.result.window_s), scorer="tester")
    d.resize(900, 520)  # not square, and not the shape of the video
    d.show()
    process_until(lambda: d.shown_frame == d.current_frame())
    yield s, k, d
    d.close()


def wait_shown(d) -> None:  # noqa: ANN001
    process_until(lambda: d.shown_frame == d.current_frame())


def test_the_window_starts_on_the_first_window_frame_with_no_marks_drawn(hand):
    s, k, d = hand
    r = s.results[k]
    t0, t1 = r.analysis.result.window_s
    assert d.every_s == 1.0 and "Every 1 s" in d.interval_combo.currentText()
    assert len(d.frames) == 3  # a 3 second window
    rows = np.searchsorted(r.tracks.frame, d.frames)
    assert np.allclose(r.tracks.time_s[rows], t0 + np.arange(3), atol=0.04)
    assert "Frame 1 of 3" in d.progress.text()
    # only the user's own mark may be drawn: nothing else is registered as an overlay
    assert d.view.overlays == [d._draw_mark]
    assert d.view.picking


def test_a_click_maps_back_to_video_pixels_in_a_non_square_window(hand):
    s, k, d = hand
    image = d.view.image()
    for x, y in ((10.0, 12.0), (320.0, 240.0), (600.5, 400.25)):
        wait_shown(d)
        f = d.current_frame()
        pos = d.view.to_widget(x, y)
        from PySide6.QtCore import QEvent, QPointF
        from PySide6.QtGui import QMouseEvent
        from PySide6.QtWidgets import QApplication

        for kind in (QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonRelease):
            buttons = Qt.MouseButton.LeftButton if kind == QEvent.Type.MouseButtonPress else Qt.MouseButton.NoButton
            QApplication.sendEvent(d.view, QMouseEvent(kind, QPointF(pos), d.view.mapToGlobal(pos),
                                                       Qt.MouseButton.LeftButton, buttons,
                                                       Qt.KeyboardModifier.NoModifier))
        assert d.marks[f] == pytest.approx((x, y), abs=0.05)
    assert d.view.width() != d.view.height() and image is not None
    # the picture is letter-boxed: the widget is wider than the picture's shape
    s_, ox, oy = d.view._transform()
    assert (ox > 1 or oy > 1)


def test_a_click_moves_on_by_itself_and_n_means_not_visible(hand):
    s, k, d = hand
    f0, f1, f2 = d.frames
    d.click(100.0, 100.0)
    assert d.marks == {f0: (100.0, 100.0)} and d.pos == 1
    wait_shown(d)
    key(d, Qt.Key.Key_N)
    assert d.marks[f1] is None and d.pos == 2
    wait_shown(d)
    d.click(50.0, 60.0)
    assert d.pos == 2 and "last frame" in d.status.text()  # stays on the last frame
    assert not d.interval_combo.isEnabled()  # the interval is fixed once marking has begun
    assert d.n_positions() == 2 and d.marks[f2] == (50.0, 60.0)


def test_a_click_before_the_picture_has_arrived_is_ignored(hand):
    s, k, d = hand
    d.pos = 1  # as if the next frame had been asked for and has not been drawn yet
    assert d.shown_frame != d.current_frame()
    d.click(10.0, 10.0)
    d.not_visible()
    assert d.marks == {}


def test_going_back_and_clicking_again_replaces_the_mark(hand):
    s, k, d = hand
    f0, f1, _ = d.frames
    d.click(100.0, 100.0)
    wait_shown(d)
    d.click(120.0, 130.0)
    wait_shown(d)
    key(d, Qt.Key.Key_Left)
    assert d.pos == 1
    wait_shown(d)
    assert d.marks[f1] == (120.0, 130.0) and "yellow cross" in d.mark_words.text()
    d.click(140.0, 150.0)  # replaces, and moves on
    assert d.marks[f1] == (140.0, 150.0) and d.pos == 2
    d.back_button.click()
    d.back_button.click()
    assert d.pos == 0 and d.marks[f0] == (100.0, 100.0)
    assert not d.back_button.isEnabled()
    key(d, Qt.Key.Key_Right)
    assert d.pos == 1
    wait_shown(d)
    d.not_visible()  # a click can also be replaced by "not visible"
    assert d.marks[f1] is None


def test_finish_needs_two_marks_then_hands_over_the_right_tracks(hand):
    s, k, d = hand
    r = s.results[k]
    f0, f1, f2 = d.frames
    d.finish()
    assert d.result is None and "at least two" in d.status.text()
    d.click(100.0, 100.0)
    wait_shown(d)
    d.not_visible()
    wait_shown(d)
    d.finish()
    assert d.result is None  # only one position so far
    d.click(200.0, 180.0)
    d.finish()
    t = d.result
    assert t is not None and t.attrs["scorer"] == "tester" and t.attrs["tracker"] == "manual"
    assert np.array_equal(t.frame, r.tracks.frame) and np.allclose(t.time_s, r.tracks.time_s)
    rows = np.searchsorted(t.frame, [f0, f1, f2])
    body = t.point("body_centre")
    assert tuple(body[rows[0]]) == (100.0, 100.0) and tuple(body[rows[2]]) == (200.0, 180.0)
    assert t.state[rows[0], 0] == FrameState.CORRECTED
    assert not t.found(0)[rows[1]]  # "not visible"
    assert not t.found(0)[:rows[0]].any()  # nothing before the first click


def test_finishing_gives_the_session_a_comparison_and_the_page_a_sentence(session):  # noqa: F811
    s, k = session
    r = s.results[k]
    page = open_validate(s)
    # click exactly where the tracker is, 4 px off on x on two frames, and one frame where it had nothing
    frames = [int(r.tracks.frame[i]) for i in (40, 60, 80)]
    clicks = {}
    for f in frames:
        xy = r.tracks.point("body_centre")[int(np.searchsorted(r.tracks.frame, f))]
        assert np.isfinite(xy).all()
        clicks[f] = (float(xy[0]) + 4.0, float(xy[1]))
    from vole.corrections import manual_tracks

    s.set_manual_tracks(k, manual_tracks(r.tracks.time_s, clicks, frame=r.tracks.frame))
    c = r.track_comparison
    assert c["n_marks"] == 3 and c["n_compared"] == 3 and c["median_px"] == pytest.approx(4.0)
    card = page.hand_card  # on Validate since the second review: Review is for watching and fixing
    assert card.words.isVisibleTo(page) and "You marked the animal on 3 frames." in card.words.text()
    assert card.forget_button.isVisibleTo(page) and card.button.text() == "Track by hand again"
    card.discard()
    assert r.manual_tracks is None and r.track_comparison is None
    assert not card.words.isVisibleTo(page) and not card.forget_button.isVisibleTo(page)
    page.shutdown()


def test_the_validate_button_opens_the_window_and_keeps_marks_for_next_time(session, monkeypatch):  # noqa: F811
    s, k = session
    r = s.results[k]
    page = open_validate(s)
    seen = {}

    def fake_exec(self):  # noqa: ANN001
        seen["marks_in"] = dict(self.marks)
        seen["every"] = self.every_s
        process_until(lambda: self.shown_frame == self.current_frame())
        self.click(111.0, 112.0)
        process_until(lambda: self.shown_frame == self.current_frame())
        self.click(131.0, 132.0)
        if seen.get("finish"):
            self.finish()
            return self.DialogCode.Accepted
        self.close()
        return self.DialogCode.Rejected

    monkeypatch.setattr(MarkByHandDialog, "exec", fake_exec)
    page.hand_card.button.click()  # closed without finishing: nothing is kept in the session
    assert r.manual_tracks is None and seen["marks_in"] == {}
    seen["finish"] = True
    page.hand_card.button.click()  # but the window remembers the marks for this run of the app
    assert len(seen["marks_in"]) == 2
    assert r.manual_tracks is not None and r.track_comparison["n_marks"] == 2
    assert "You marked the animal on 2 frames." in page.hand_card.words.text()
    page.shutdown()


# ---------------------------------------------------------------------------- the sentence
def comparison(**kw):
    c = {"n_marks": 300, "n_compared": 298, "n_tracker_missing": 2, "median_px": 8.0, "p95_px": 22.0,
         "max_px": 46.0, "px_per_cm": 20.0}
    c.update(kw)
    return c


def test_the_sentence_is_in_centimetres_and_counts_missing_frames():
    assert track_comparison_words(comparison()) == (
        "You marked the animal on 300 frames. The tracking was 0.4 cm from your marks at the median, "
        "1.1 cm at the 95th percentile and 2.3 cm at most. On 2 of those frames the tracking had no position.")


def test_the_sentence_falls_back_to_pixels_and_leaves_out_what_does_not_apply():
    text = track_comparison_words(comparison(px_per_cm=None, n_tracker_missing=0))
    assert "8 px from your marks at the median, 22 px at the 95th percentile and 46 px at most." in text
    assert "no position" not in text
    assert "1 frame." in track_comparison_words(comparison(n_marks=1, n_compared=1, n_tracker_missing=0))
    assert "On 1 of those frames" in track_comparison_words(comparison(n_tracker_missing=1))
    none = track_comparison_words(comparison(n_compared=0, n_tracker_missing=300, median_px=None,
                                             p95_px=None, max_px=None))
    assert "nothing to compare" in none
    assert track_comparison_words(None) == ""


def test_marked_moments_are_counted_in_the_window(session):  # noqa: F811
    s, k = session
    page = open_review(s)
    marked = page.marked_starts()
    r = s.results[k]
    w0, w1 = r.analysis.result.window_s
    times = r.tracks.time_s[np.searchsorted(r.tracks.frame, marked)] if len(marked) else np.zeros(0)
    assert np.all((times >= w0) & (times <= w1))
    words = page.marked_words.text()
    assert ("Nothing marked" in words) if len(marked) == 0 else words.startswith(f"{len(marked)} moment")
    page.shutdown()


def test_pose_moments_least_sure_first(session):  # noqa: F811
    s, k = session
    page = open_review(s)
    assert not page.pose_words.isVisibleTo(page)  # the fast tracker's own nose is not a pose run
    r = s.results[k]
    tr = r.shown_tracks
    w0, w1 = r.analysis.result.window_s
    rows = np.flatnonzero(tr.found(0) & (tr.time_s >= w0) & (tr.time_s <= w1))
    tr.attrs["pose_model"] = {"file": "test.onnx"}
    tr.confidence[:, 0, :] = 0.9
    a, b = int(rows[5]), int(rows[len(rows) // 2])
    tr.confidence[a, 0, tr.keypoint_index("nose")] = 0.4
    tr.confidence[b, 0, tr.keypoint_index("tail_base")] = 0.1
    page._refresh_tracks()
    assert page.pose_words.isVisibleTo(page) and page.pose_words.text().startswith("Pose points: 2 moments")
    page.jump_pose(1)
    process_until(lambda: page.current == int(tr.frame[b]))
    assert page.pose_counter.text() == "1 of 2"
    page.jump_pose(1)
    process_until(lambda: page.current == int(tr.frame[a]))
    assert "Pose moment 2 of 2" in page.status.text()
    page.jump_pose(1)
    assert "last moment" in page.status.text() and page.pose_counter.text() == "2 of 2"
    page.shutdown()
