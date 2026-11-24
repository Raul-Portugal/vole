"""The pages that let the user correct the tracking, check it by eye, and see how far to trust it."""

from __future__ import annotations

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QKeyEvent, QMouseEvent
from PySide6.QtWidgets import QApplication

from vole.app.session import Session
from vole.app.threads import busy_tasks
from vole.corrections import INTERPOLATE, NOT_VISIBLE, SET_POINT
from vole.tracks import FrameState, load_tracks
from vole.validation import CANNOT_TELL, NO_ANIMAL, POSITION

from .conftest import process_until


@pytest.fixture
def session(qapp, synth_maze, synth_tracks):
    from vole.app.arena_fit import PlusMazeFit
    from vole.video import build_index

    synth, fit, animal_cm = synth_maze
    _, paths = synth_tracks
    s = Session()
    s.animal_length_cm = animal_cm
    s.add_video(synth.video_path)
    key = str(synth.video_path)
    s.set_index(key, build_index(synth.video_path))
    s.set_fit(PlusMazeFit(**fit.__dict__))
    s.duration_min = 0.05  # a 3-second window in a 5-second video
    s.set_tracks(key, load_tracks(paths["tracks"]))
    return s, key


def click(view, x: float, y: float) -> None:
    """A left click on a view at picture coordinates (x, y), as the mouse would make it."""
    pos = view.to_widget(x, y)
    for kind in (QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonRelease):
        buttons = Qt.MouseButton.LeftButton if kind == QEvent.Type.MouseButtonPress else Qt.MouseButton.NoButton
        event = QMouseEvent(kind, QPointF(pos), view.mapToGlobal(pos), Qt.MouseButton.LeftButton, buttons,
                            Qt.KeyboardModifier.NoModifier)
        QApplication.sendEvent(view, event)


def key(widget, k: Qt.Key, modifiers=Qt.KeyboardModifier.NoModifier) -> None:  # noqa: ANN001
    QApplication.sendEvent(widget, QKeyEvent(QEvent.Type.KeyPress, k, modifiers))


def open_review(s: Session):  # noqa: ANN201
    from vole.app.page_review import ReviewPage

    page = ReviewPage(s)
    page.resize(1200, 760)
    page.show()
    page.refresh()
    process_until(lambda: page.view.image() is not None)
    assert not page.fix_body.isVisible()  # the fixing tools start folded away
    page.fix_toggle.setChecked(True)
    return page


def go_to(page, frame: int) -> None:  # noqa: ANN001
    page.seek_frame(frame)
    process_until(lambda: page.current == frame)


def test_a_click_in_move_mode_moves_the_body_centre_of_the_frame_on_show(session):
    s, k = session
    r = s.results[k]
    page = open_review(s)
    frame = int(r.tracks.frame[40])
    go_to(page, frame)
    click(page.view, 300.0, 200.0)  # move mode is off: nothing happens
    assert r.corrections == []
    page.move_button.click()
    assert page.move_button.isChecked() and page.view.picking and not page.playing
    click(page.view, 300.0, 200.0)
    assert len(r.corrections) == 1
    c = r.corrections[0]
    assert c.kind == SET_POINT and c.frame == frame
    assert (c.x, c.y) == pytest.approx((300.0, 200.0), abs=1.0)  # within a screen pixel
    row = int(np.searchsorted(r.shown_tracks.frame, frame))
    assert r.shown_tracks.state[row, 0] == FrameState.CORRECTED
    assert page.corrections_words.text() == "1 correction"
    assert page._animal_at(frame)[0] == "corrected"
    # the timeline shows the corrected frame in its own colour
    assert (page.timeline.severity == 2).sum() == 1
    page.move_button.click()
    assert not page.view.picking
    page.shutdown()


def test_a_stretch_can_be_joined_by_a_straight_line_and_undone_and_redone(session):
    s, k = session
    r = s.results[k]
    page = open_review(s)
    a, b = int(r.tracks.frame[30]), int(r.tracks.frame[50])
    assert not page.stretch_line_button.isEnabled()
    go_to(page, a)
    page.stretch_start_button.click()
    assert "starts at" in page.stretch_words.text()
    go_to(page, b)
    page.stretch_end_button.click()
    assert page.stretch() == (a, b) and "(21 frames)" in page.stretch_words.text()
    assert page.timeline.stretch[0] is not None and page.timeline.stretch[1] is not None
    page.stretch_line_button.click()
    assert [c.kind for c in r.corrections] == [INTERPOLATE]
    assert (r.corrections[0].frame, r.corrections[0].last_frame) == (a, b)
    assert (r.shown_tracks.state[31:50, 0] == FrameState.INTERPOLATED).all()
    assert page.stretch() is None  # the stretch is used up
    assert page._animal_at(int(r.tracks.frame[40]))[0] == "filled"

    page.undo_button.click()
    assert r.corrections == [] and page.corrections_words.text() == "No corrections"
    assert page.redo_button.isEnabled() and not page.undo_button.isEnabled()
    page.redo_button.click()
    assert len(r.corrections) == 1
    key(page, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    assert r.corrections == []
    key(page, Qt.Key.Key_Y, Qt.KeyboardModifier.ControlModifier)
    assert len(r.corrections) == 1
    page.clear_button.click()
    assert r.corrections == [] and r.shown_tracks is r.tracks
    page.shutdown()


def test_a_correction_that_cannot_be_made_is_explained_in_the_status_line(session):
    s, k = session
    r = s.results[k]
    page = open_review(s)
    a, b = int(r.tracks.frame[40]), int(r.tracks.frame[45])
    go_to(page, a)
    page.hide_button.click()
    assert [c.kind for c in r.corrections] == [NOT_VISIBLE]
    assert page._animal_at(a) is None  # nothing is drawn where the animal is not visible
    page.stretch_start_button.click()
    go_to(page, b)
    page.stretch_end_button.click()
    page.stretch_line_button.click()  # the first frame has no position
    assert len(r.corrections) == 1
    assert "straight line needs a position at both ends" in page.status.text()
    assert page.stretch() == (a, b)  # kept, so the user can fix an end and try again
    page.shutdown()


def open_validate(s: Session):  # noqa: ANN201
    from vole.app.page_validate import ValidatePage

    page = ValidatePage(s)
    page.resize(1200, 760)
    page.show()
    page.refresh()
    return page


def wait_for_picture(page) -> None:  # noqa: ANN001
    process_until(lambda: page.current_frame() is not None and page.shown_frame == page.current_frame().frame)


def test_the_check_walks_every_picture_and_ends_in_the_result(session, synth_maze):
    synth, _, _ = synth_maze
    s, k = session
    r = s.results[k]
    page = open_validate(s)
    frames = page.frames
    assert len(frames) >= 20 and page.mode == "check" and page.view.picking
    assert page.next_button.text() == "Continue without checking"
    truth = synth.truth.point("body_centre")

    def true_xy(frame: int) -> tuple[float, float]:
        row = int(np.searchsorted(synth.truth.frame, frame))
        return float(truth[row, 0]), float(truth[row, 1])

    wait_for_picture(page)
    assert page.progress.text() == f"Picture 1 of {len(frames)}"
    click(page.view, *true_xy(frames[0].frame))
    wait_for_picture(page)
    key(page, Qt.Key.Key_N)  # no animal on picture 2
    wait_for_picture(page)
    key(page, Qt.Key.Key_S)  # can't tell on picture 3
    wait_for_picture(page)
    assert page.pos == 3
    key(page, Qt.Key.Key_Backspace)
    wait_for_picture(page)
    assert page.pos == 2 and "can't tell" in page.answer_words.text()
    key(page, Qt.Key.Key_Backspace)
    wait_for_picture(page)
    click(page.view, *true_xy(frames[1].frame))  # change the answer on picture 2
    assert r.answers[frames[0].frame].verdict == POSITION
    assert r.answers[frames[1].frame].verdict == POSITION
    assert r.answers[frames[2].frame].verdict == CANNOT_TELL
    while page.mode == "check":
        wait_for_picture(page)
        click(page.view, *true_xy(page.current_frame().frame))
    assert r.validation is not None and page.mode == "result"
    assert len(r.answers) == len(frames)
    assert "picked at random" in page.result_words.text()
    assert page.table.rowCount() == len(frames)
    assert page.table.horizontalHeaderItem(1).text() == "Apart (cm)"
    distances = [page.table.item(i, 1).text() for i in range(page.table.rowCount())]
    numbers = [float(d) for d in distances if d]
    assert numbers == sorted(numbers, reverse=True)
    assert page.next_button.text() == "Continue" and page.status.text() == "1 of 1 video checked"
    assert page.chooser.combo.currentText().endswith("✓")
    # a row shows that picture with both marks
    page.table.selectRow(3)
    process_until(lambda: page.shown_frame == int(page.table_rows[3]["frame"]))
    assert page.selected is page.table_rows[3] and page.view_words.text().startswith("At ")
    page.view.grab()  # draws both marks without error

    page.again_button.click()
    assert r.validation is None and r.answers == {} and page.mode == "check" and page.pos == 0
    assert page.next_button.text() == "Continue without checking"
    page.shutdown()


def test_an_unfinished_check_resumes_and_a_finished_one_shows_its_result(session):
    from vole.validation import Answer

    s, k = session
    frames = s.check_frames(k)
    for f in frames[:4]:
        s.set_answer(k, Answer(f.frame, f.reason, NO_ANIMAL))
    page = open_validate(s)
    assert page.mode == "check" and page.pos == 4
    page.shutdown()
    s.finish_check(k)
    page = open_validate(s)
    assert page.mode == "result" and page.table.rowCount() == 4
    assert not page.table.isHidden()
    page.shutdown()


def test_results_show_the_check_the_sensitivity_and_the_methods_text(session):
    from vole import __version__
    from vole.app.page_results import SHIFT_MEASURES, ResultsPage
    from vole.corrections import set_point
    from vole.validation import Answer

    s, k = session
    r = s.results[k]
    page = ResultsPage(s)
    page.resize(1200, 760)
    page.show()
    page.refresh()
    assert "has not been checked" in page.check_words.text()
    assert page.corrections_line.text() == "Nothing was corrected by hand."
    process_until(lambda: k in page._sensitivity and busy_tasks() == 0, timeout=60)
    assert page.shift_table.rowCount() == len(SHIFT_MEASURES)
    assert page.shift_table.item(0, 0).text() == "Time in open arms"
    assert page.shift_table.item(0, 1).text().endswith(" s")
    assert " – " in page.shift_table.item(0, 2).text()
    assert __version__ in page.methods.toPlainText()
    page.copy_button.click()
    assert QApplication.clipboard().text() == page.methods.toPlainText()

    s.add_correction(k, set_point(int(r.tracks.frame[40]), 300.0, 200.0))
    assert k not in page._sensitivity  # the old numbers are dropped
    assert page.corrections_line.text() == "1 frame was corrected by hand and 0 filled in between corrections, " \
                                           "in the analysis window."
    for f in s.check_frames(k):
        s.set_answer(k, Answer(f.frame, f.reason, POSITION, 300.0, 200.0))  # far from the animal
    s.finish_check(k)
    assert "picked at random" in page.check_words.text()
    assert page.check_warnings.isVisibleTo(page)
    process_until(lambda: k in page._sensitivity and busy_tasks() == 0, timeout=60)
    assert "corrected by hand in 1 of 1 video" in page.methods.toPlainText()


def test_review_shows_the_zone_on_every_frame_and_the_differences_with_a_hand_scoring(session):
    """Watching is on Review (second review, 2026-11-24): the zone the software puts the animal in is filled and
    named under the video; once scored by hand, Next/Previous difference go a second before each difference."""
    from vole.app.page_validate import place_words
    from vole.scoring import ManualScore, plus_maze_scheme

    s, k = session
    r = s.results[k]
    page = open_review(s)
    assert page.diff_card.isHidden() and page._zone_tl is not None
    process_until(lambda: page.where_line.text().startswith("Software:"))
    tl = page._zone_tl
    row = tl.row_at(page.current)
    assert place_words(s.arena(), tl.software[row]) in page.where_line.text()
    before = page.current
    key(page, Qt.Key.Key_Right)
    process_until(lambda: page.current == before + 1)
    page.next_speed()
    assert page.speed == 2.0 and page.speed_button.text() == "2×"
    key(page, Qt.Key.Key_Space)
    assert page.playing
    process_until(lambda: page.current > before + 5)
    key(page, Qt.Key.Key_Space)
    assert not page.playing
    page.view.grab()  # the zone fill and the animal draw without error

    # a hand scoring that says "closed" all along: the strips and the differences appear
    w0, w1 = r.analysis.result.window_s
    score = ManualScore(plus_maze_scheme())
    score.press("closed", w0)
    s.set_manual_score(k, score.to_layer(w1))
    assert page._zone_tl.hand is not None and len(page.lanes.lanes) == 3
    assert not page.diff_card.isHidden()
    diffs = page._zone_tl.differences(1.0)
    if diffs:
        page.seek_frame(int(page._zone_tl.frame[0]))
        process_until(lambda: page.current == int(page._zone_tl.frame[0]))
        key(page, Qt.Key.Key_D)
        index = s.video(k).index
        target = index.frame_at_time(max(diffs[0]["start_s"] - 1.0, 0.0))
        process_until(lambda: page.current == target)
        assert page.diff_counter.text() == f"1 of {len(diffs)}"
    else:
        assert page._zone_tl.differs().sum() < len(page._zone_tl.time_s)
    page.shutdown()


def test_validate_no_longer_has_a_player(session):
    s, k = session
    page = open_validate(s)
    assert not hasattr(page, "watch_button") and not hasattr(page, "player")
    assert page.hand_card.isVisibleTo(page)
    page.shutdown()


def test_review_shows_the_zone_strip_and_redraws_it_after_a_correction(session):
    from vole.corrections import set_point

    s, k = session
    r = s.results[k]
    page = open_review(s)
    assert page.lanes.isVisibleTo(page) and [title for title, _ in page.lanes.lanes] == ["Zone"]
    assert page.zone_legend_box.count() == 1
    runs = page.lanes.lanes[0][1]
    assert runs and runs[-1][1] == len(r.tracks.time_s) - 1  # the whole video, frame by frame
    before = page.lanes.lanes
    # every frame of the window put in the far end of one arm: one zone throughout
    arena = s.arena()
    x, y = arena.zones["closed_1"].mean(axis=0)
    for f in r.tracks.frame[::5]:
        s.add_correction(k, set_point(int(f), float(x), float(y)))
    assert page.lanes.lanes is not before
    page.seek_frame(int(r.tracks.frame[10]))
    process_until(lambda: page.current == int(r.tracks.frame[10]))
    assert page.lanes.position == pytest.approx(float(r.tracks.time_s[10]))
    page.shutdown()


def test_review_saves_a_labelled_video_of_the_analysis_window(session, tmp_path):
    import av

    from vole.app.threads import busy_tasks

    s, k = session
    page = open_review(s)
    process_until(lambda: page._zone_tl is not None)
    inputs = page.labelled_video_inputs()
    assert inputs["filled_per_row"] is not None and any(inputs["filled_per_row"])
    out = tmp_path / "labelled.mp4"
    page.save_labelled_video(str(out))
    process_until(lambda: busy_tasks() == 0 and out.exists(), timeout=120)
    assert "Labelled video saved" in page.status.text()
    with av.open(str(out)) as c:
        assert c.streams.video[0].frames > 0 or sum(1 for _ in c.decode(video=0)) > 0
    page.shutdown()
