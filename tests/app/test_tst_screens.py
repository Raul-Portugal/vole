"""Tail suspension on the screens (offscreen Qt): every step in its tail-suspension form, on a
small drawn video with two mice (``tests/conftest.py``)."""

from __future__ import annotations

import csv

import pytest
from PySide6.QtCore import QPointF
from PySide6.QtGui import QImage

from vole.app.arena_fit import CompartmentsFit, load_fit
from vole.app.session import ARENA, ASSAY, RESULTS, REVIEW, VALIDATE, Session
from vole.video import build_index

from .conftest import process_until

TST = "tail_suspension"


def _session(path, out) -> tuple[Session, str]:
    s = Session()
    s.out_dir = out
    s.add_video(path)
    s.set_index(str(path), build_index(path))
    s.set_assay_choice(TST)
    s.fit = CompartmentsFit(left=2, top=2, right=158, bottom=118, n=2, gap_px=8)
    return s, str(path)


def _analysed(path, out, minutes: float = 0.1) -> tuple[Session, str]:
    from vole.tracking.compartments import track_compartments

    s, key = _session(path, out)
    s.duration_min = minutes
    s.set_tracks(key, track_compartments(path, s.arena()))
    return s, key


@pytest.fixture
def analysed(qapp, tst_drawn_video, tmp_path):
    return _analysed(tst_drawn_video, tmp_path / "results")


# ------------------------------------------------------------------------------- assay
def test_assay_page_offers_the_third_test_and_its_immobility_settings(qapp, tst_drawn_video, tmp_path):
    from vole.app.page_assay import AssayPage

    s = Session()
    s.add_video(tst_drawn_video)
    s.set_index(str(tst_drawn_video), build_index(tst_drawn_video))
    page = AssayPage(s)
    assert TST in page.assay_buttons and page.rule_box.isVisibleTo(page) and not page.immo_box.isVisibleTo(page)
    page.assay_buttons[TST].setChecked(True)  # the user picks the test
    assert s.assay_id == TST and s.has_compartments
    assert page.immo_box.isVisibleTo(page) and not page.rule_box.isVisibleTo(page)
    assert page.duration.value() == 6.0 and "each mouse is hung" in page.duration_words.text()
    assert (page.threshold.value(), page.smooth.value(), page.min_bout.value()) == (3.5, 1.0, 1.0)
    page.threshold.setValue(5.0)
    page.smooth.setValue(2.0)
    page.min_bout.setValue(0.5)
    rule = s.immobility_rule
    assert (rule.threshold, rule.smooth_s, rule.min_bout_s) == (5.0, 2.0, 0.5)
    assert s.definition().immobility_rule == rule
    assert "Time immobile" in page.measures_label.text()
    page.assay_buttons["elevated_plus_maze"].setChecked(True)  # back to a maze: the entry rule returns
    assert page.rule_box.isVisibleTo(page) and not page.immo_box.isVisibleTo(page)
    assert "from the start of the test" in page.duration_words.text()


# ------------------------------------------------------------------------------- arena
def test_the_editor_draws_and_drags_compartments(qapp):
    from vole.app.widgets import ArenaEditor

    fit = CompartmentsFit(left=20, top=10, right=140, bottom=100, n=3, gap_px=6)
    editor = ArenaEditor()
    editor.resize(640, 480)
    editor.set_image(QImage(160, 120, QImage.Format.Format_RGB888))
    editor.set_fit(fit)
    editor.grab()  # draws the numbered compartments and their handles without error
    changed = []
    editor.fit_changed.connect(lambda: changed.append(1))

    def drag(handle: str, dx: float, dy: float) -> None:
        start = editor.to_widget(*fit.handles()[handle])
        assert editor.handle_at(start) == handle
        assert editor.press(start)
        editor.move(QPointF(start.x() + dx, start.y() + dy))
        editor.release()

    before = (fit.right, fit.bottom)
    drag("bottom_right", -40, -20)
    assert fit.right < before[0] and fit.bottom < before[1]
    left = fit.left
    drag("centre", 30, 0)
    assert fit.left > left
    gap = fit.gap_px
    drag("gap", 12, 0)
    assert fit.gap_px != gap
    # anywhere inside the box moves it; outside does nothing
    inside = editor.to_widget((fit.left + fit.right) / 2, fit.top + 10)
    assert editor.handle_at(inside) == "centre"
    assert editor.handle_at(editor.to_widget(fit.right + 30, fit.bottom + 30)) is None
    assert changed
    editor.grab()


def test_the_arena_page_has_the_compartments_panel_and_no_arm_length(qapp, tst_drawn_video, tmp_path):
    from vole.app.page_arena import ArenaPage

    s, key = _session(tst_drawn_video, tmp_path)
    page = ArenaPage(s)
    try:
        page.refresh()
        process_until(lambda: page.editor.image() is not None)
        assert page.compartments_card.isVisibleTo(page) and not page.arms_card.isVisibleTo(page)
        assert "each compartment holds one mouse" in page.how_text.text()
        assert page.count.value() == 2 and page.next_button.isEnabled()
        page.count.setValue(4)  # the user asks for four compartments
        assert s.fit.n == 4 and s.compartment_count() == 4 and len(s.arena().zones) == 4
        assert page.editor.fit is s.fit
        saved = s.fit.save(tmp_path / "fit.json")
        page.count.setValue(3)
        page.load_fit_file(saved)
        assert s.fit.n == 4 and page.count.value() == 4
        # a plus-maze fit file is refused by the compartments (the page shows a message box)
        from vole.app.arena_fit import PlusMazeFit

        other = PlusMazeFit.default_for(160, 120).save(tmp_path / "plus.json")
        with pytest.raises(ValueError, match="compartments"):
            load_fit(other, "compartments")
    finally:
        page.shutdown()


# ------------------------------------------------------------------------------- check
def test_the_check_draws_each_mouse_or_says_there_is_none(qapp, tst_drawn_video, tmp_path):
    from vole.app.page_check import CheckPage, run_check_compartments, summary_words

    s, key = _session(tst_drawn_video, tmp_path)
    frames = run_check_compartments(tst_drawn_video, s.arena(), "dark")
    assert 1 <= len(frames) <= 6 and all(f.n_compartments == 2 and not f.image.isNull() for f in frames)
    empty = [f for f in frames if f.empty]
    full = [f for f in frames if not f.empty]
    assert empty and full  # before the mice are hung, and after
    assert empty[0].empty == (1, 2) and "no mouse found in compartments 1, 2" in empty[0].words
    assert "mice found in all 2" in full[-1].words
    assert "compartments" in summary_words(frames)

    page = CheckPage(s)
    page.refresh()
    assert not page.advanced.isVisibleTo(page)  # no animal length for hanging mice
    assert "6 frames" in page.placeholder.text()
    page.start_check()
    process_until(lambda: not page.running)
    assert page.checked and s.check_done and page.grid.count() == len(page.checked)
    assert "compartments, over" in page.summary.text()
    assert page.next_button.isEnabled()
    page.light.setChecked(True)  # the dark/light choice still applies, and a new choice needs a new check
    assert s.polarity == "light" and not s.check_done


# ------------------------------------------------------------------------------- review
def test_the_review_timeline_shows_each_mouse(qapp, tst_drawn_video, tmp_path):
    from vole.app.page_tst import TstReviewPage

    s, key = _analysed(tst_drawn_video, tmp_path / "results", minutes=0.3)  # 18 s: more than the video has
    s.set_subject(key, animal="left, right")
    s.remeasure(key)
    page = TstReviewPage(s)
    page.resize(1100, 700)
    page.show()
    try:
        page.refresh()
        process_until(lambda: page.view.image() is not None)
        assert page.mouse_combo.count() == 2 and page.mouse_combo.itemText(1) == "right"
        a = s.results[key].analysis
        n = a.tracks.n_frames
        tl = page.timeline
        assert len(tl.time_s) == n and len(tl.immobile) == n and len(tl.rate) == n
        assert tl.window == pytest.approx(a.results_by_animal[0][1].window_s)
        assert tl.found.sum() > 0 and tl.immobile.sum() > 0 and tl.threshold == 3.5
        assert "left" in page.window_words.text() and page.warning.isVisibleTo(page)
        assert "The video ends" in page.warning.text()
        page.mouse_combo.setCurrentIndex(1)  # the other mouse has its own window and its own strips
        assert tl.window == pytest.approx(a.results_by_animal[1][1].window_s)
        assert tl.window[0] > a.results_by_animal[0][1].window_s[0]
        assert "right" in page.window_words.text()
        page.seek_time(5.0)
        process_until(lambda: abs(tl.position - 5.0) < 0.2)
        side_texts = " ".join(lab.text() for lab in page.side_scroll.widget().findChildren(type(page.window_words)))
        assert "not part of this version" in side_texts
        page.grab()
        tl.grab()
        s.set_immobility(threshold=0.5)  # measures again: the timeline follows
        assert tl.threshold == 0.5
    finally:
        page.shutdown()


# ------------------------------------------------------------------------------- validate, window
def test_the_window_shows_the_tail_suspension_review_and_validate_pages(qapp, tst_drawn_video, tmp_path):
    from vole.app.page_tst import TstReviewPage, TstValidatePage
    from vole.app.window import MainWindow

    s, key = _analysed(tst_drawn_video, tmp_path / "results")
    for step in (ASSAY, ARENA):
        s.confirm(step)
    s.set_check_done()
    win = MainWindow(s)
    try:
        assert isinstance(win.page_for(REVIEW), TstReviewPage) and isinstance(win.page_for(VALIDATE), TstValidatePage)
        assert win.go(REVIEW) and win.stack.currentWidget() is win.page_for(REVIEW)
        process_until(lambda: win.page_for(REVIEW).view.image() is not None)
        win.advance(REVIEW)  # Continue: on to Validate
        validate = win.page_for(VALIDATE)
        assert win.stack.currentWidget() is validate and validate.next_button.isEnabled()
        win.advance(VALIDATE)
        assert win.current == RESULTS and win.stack.currentWidget() is win.pages[RESULTS]
        # a maze goes back to its own pages
        s.set_assay_choice("elevated_plus_maze")
        assert win.page_for(REVIEW) is win.pages[REVIEW] and win.page_for(VALIDATE) is win.pages[VALIDATE]
    finally:
        win.close()


def test_validate_says_the_check_by_hand_is_not_there_yet(qapp, analysed):
    from vole.app.page_tst import VALIDATE_WORDS, TstValidatePage

    s, _ = analysed
    page = TstValidatePage(s)
    texts = " ".join(lab.text() for lab in page.findChildren(type(page.status)))
    assert VALIDATE_WORDS in texts and "not available yet" in texts


# ------------------------------------------------------------------------------- results
def test_results_have_a_column_per_mouse_and_hide_the_maze_cards(qapp, analysed):
    from vole.app.assays import TST_CHECKED
    from vole.app.page_results import ResultsPage

    s, key = analysed
    page = ResultsPage(s)
    page.resize(1100, 900)
    s.set_subject(key, animal="left, right", group="control, treated")  # typed after the run: the page measures again
    page.refresh()
    t = page.table
    headers = [t.horizontalHeaderItem(c).text() for c in range(t.columnCount())]
    assert headers == ["Measure", "left", "right", "Unit"]
    n_measures = len(s.definition().measures)
    assert t.rowCount() == n_measures + 2
    a = s.results[key].analysis
    (_, first), (_, second) = a.results_by_animal
    row = next(i for i in range(n_measures) if t.item(i, 0).text() == "Time immobile")
    assert t.item(row, 1).text() == f"{first.values['immobile_time']:,.1f}"
    assert t.item(row, 2).text() == f"{second.values['immobile_time']:,.1f}"
    assert "Seconds the animal hung immobile" in t.item(row, 0).toolTip()
    assert t.item(n_measures, 0).text() == "Window measured" and "–" in t.item(n_measures, 1).text()
    assert t.item(n_measures + 1, 0).text() == "Mouse found in the window" and t.item(n_measures + 1, 1).text()
    t.selectRow(row)
    assert "Seconds the animal hung immobile" in page.explain.text()
    t.selectRow(n_measures + 1)  # the extra rows explain themselves too
    assert "share of the window" in page.explain.text()
    # the maze-only cards are hidden
    for hidden in (page.rules_card, page.shift_card, page.agreement_card, page.path_pic, page.heat_pic):
        assert not hidden.isVisibleTo(page)
    assert page.check_words.text() == TST_CHECKED and "not a person" in TST_CHECKED
    assert "tail" in page.methods.toPlainText().lower() and "own start" in page.methods.toPlainText()
    process_until(lambda: not page._tile_running)  # the gallery's pictures are drawn before the measures change
    # a mouse's warnings are in plain words and name the mouse
    s.duration_min = 0.5  # 30 s: more than the video has
    s.remeasure_all()
    page.refresh()
    assert page.warning.isVisibleTo(page)
    assert "left: The video ends" in page.warning.text() and "right: The video ends" in page.warning.text()
    assert "no scale" not in page.warning.text()
    # the gallery shows the video, with the words for several mice
    process_until(lambda: key in page._tile_pictures, timeout=30)
    assert page.tile_widgets and "Every mouse found" in " ".join(
        lab.text() for lab in page.tile_widgets[0].findChildren(type(page.explain)))
    page.grab()
    # back to a maze: the usual three columns return
    s.set_assay_choice("elevated_plus_maze")
    page.refresh()
    assert page.table.columnCount() == 3 and page.rules_card.isVisibleTo(page)


def test_export_writes_a_row_per_mouse(qapp, tst_drawn_video, tmp_path):
    from vole.app.page_results import ResultsPage, export_all

    s, key = _analysed(tst_drawn_video, tmp_path / "results")
    s.set_subject(key, animal="left, right", group="control, treated")
    s.remeasure(key)
    out = tmp_path / "export"
    written = export_all(s, out)
    names = {p.name for p in written}
    stem = tst_drawn_video.stem
    assert {"measures_long.csv", "measures_wide.csv", "group_table.csv", "methods.txt",
            f"{stem}_frames.csv", f"{stem}_run.json"} <= names
    assert not any(n.endswith(("_path.png", "_heatmap.png")) for n in names)  # mice hang in place

    def rows(name):
        with open(out / name, newline="", encoding="utf-8-sig") as f:
            return list(csv.reader(f))

    wide = rows("measures_wide.csv")
    assert len(wide) == 3 and wide[1][0].endswith(" left") and wide[2][0].endswith(" right")
    assert "Time immobile (s)" in wide[0]
    group = rows("group_table.csv")
    assert [r[1] for r in group[1:3]] == ["left", "right"] and [r[2] for r in group[1:3]] == ["control", "treated"]
    assert any(r[0] == "mean of group" and r[2] == "treated" for r in group)
    frames = rows(f"{stem}_frames.csv")
    assert frames[0][0] == "animal" and {r[0] for r in frames[1:]} == {"left", "right"}
    assert "tail" in (out / "methods.txt").read_text(encoding="utf-8").lower()

    # the page's own button does the same, off the window's thread
    page = ResultsPage(s)
    page.refresh()
    page.export()
    process_until(lambda: hasattr(page, "exported") or "failed" in page.status.text().lower())
    assert page.exported and "Saved" in page.status.text()


def test_a_running_check_can_be_cancelled_and_its_late_result_is_dropped(qapp, tst_drawn_video, tmp_path):
    from vole.app.page_check import CheckPage
    from vole.app.threads import busy_tasks

    s, key = _session(tst_drawn_video, tmp_path)
    page = CheckPage(s)
    page.refresh()
    page.start_check()
    assert page.running and page.cancel_button.isVisibleTo(page) and not page.check_button.isEnabled()
    page.cancel_check()
    assert not page.running and page.check_button.isEnabled() and not page.cancel_button.isVisibleTo(page)
    assert "Cancelled" in page.summary.text()
    process_until(lambda: busy_tasks() == 0)  # the cancelled work reports, and is dropped
    assert not page.checked and not s.check_done and "Cancelled" in page.summary.text()
    page.start_check()  # a new check after a cancelled one works as usual
    process_until(lambda: not page.running)
    assert page.checked and s.check_done


def test_the_videos_table_says_while_typing_when_groups_do_not_fit_the_mice(qapp, tst_drawn_video, tmp_path):
    from vole.app.page_videos import GROUP, NOTES, VideosPage

    s, key = _session(tst_drawn_video, tmp_path)  # two compartments
    page = VideosPage(s)
    page.refresh()
    notes = page.table.item(0, NOTES)
    assert notes.text() == (s.video(key).note or "Frame timing is regular.")
    page.table.item(0, GROUP).setText("a, b, c")  # typed: three groups for two mice
    assert "3 groups typed for 2 mice" in page.table.item(0, NOTES).text()
    page.table.item(0, GROUP).setText("control, treated")
    assert "groups typed" not in page.table.item(0, NOTES).text()
