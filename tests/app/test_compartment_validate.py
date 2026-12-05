"""The Validate step of a compartment test (offscreen Qt): one mouse scored by hand as still or
moving in the scoring window cropped to its compartment, the comparison in words, the whole video
with the strips and the differences, forgetting the scoring. On the small drawn two-mouse video."""

from __future__ import annotations

import pytest
from PySide6.QtCore import Qt, QTimer
from PySide6.QtTest import QTest

from vole.app.arena_fit import CompartmentsFit
from vole.app.session import Session
from vole.scoring import IMMOBILE, MOBILE
from vole.video import build_index

from .conftest import process_until


def _page(video, out, assay: str = "tail_suspension"):
    from vole.app.page_tst_validate import TstValidatePage
    from vole.tracking.compartments import track_compartments

    tst_drawn_video, tmp_path = video, out
    s = Session()
    s.out_dir = tmp_path / "results"
    s.add_video(tst_drawn_video)
    s.set_index(str(tst_drawn_video), build_index(tst_drawn_video))
    s.set_assay_choice(assay)
    s.fit = CompartmentsFit(left=2, top=2, right=158, bottom=118, n=2, gap_px=8)
    s.duration_min = 0.1
    key = str(tst_drawn_video)
    s.set_tracks(key, track_compartments(tst_drawn_video, s.arena()))
    p = TstValidatePage(s)
    p.resize(1200, 760)
    p.show()
    p.refresh()
    process_until(lambda: p.view.image() is not None)
    return p, s, key


@pytest.fixture
def page(qapp, tst_drawn_video, tmp_path):
    p, s, key = _page(tst_drawn_video, tmp_path)
    yield p, s, key
    p.shutdown()
    p.close()


def _score(p, presses: list[tuple[float, Qt.Key]]) -> None:
    """Open the scoring window as the button does, press keys at the given seconds into the
    mouse's window, play to the end of the window and keep the scoring."""
    seen = {}

    def drive() -> None:
        d = p.dialog
        seen["dialog"] = d
        seen["view"] = d.view._source()
        seen["subject"] = d.subject_label.text()
        w0, w1 = d.window_s
        for t, k in presses:
            d.seek_time(w0 + t)
            QTest.keyClick(d, k)
        d.seek_time(w1)
        d.finish()

    QTimer.singleShot(0, drive)
    p.score_button.click()
    return seen


def test_the_page_says_what_scoring_is_for_and_hides_the_software(page):
    p, s, key = page
    assert p.mouse_combo.count() == 2 and p.next_button.isEnabled()
    text = p.score_intro.text()
    assert "pressing I when it is immobile and M when it moves" in text and "second by second" in text
    assert "before watching" in p.score_advice.text() and p.score_advice.isVisibleTo(p)
    assert not p.lanes.isVisibleTo(p) and not p.player.isVisibleTo(p) and p.hidden_words.isVisibleTo(p)
    assert not p.forget_button.isVisibleTo(p) and not p.score_words.isVisibleTo(p)
    assert "No mouse scored" in p.status.text()


def test_the_picture_and_the_scoring_window_show_only_the_chosen_mouse(page):
    p, s, key = page
    left = p.view._source()
    zones = list(s.arena().zones.values())
    assert left.right() < 90 and left.left() <= zones[0][:, 0].min()  # the left compartment (mouse 1, x 31-47)
    p.mouse_combo.setCurrentIndex(1)
    right = p.view._source()
    assert right.left() > 70 and right.right() >= zones[1][:, 0].max() - 1  # the right one (mouse 2, x 112-128)
    assert right.contains(120, 60) and not right.contains(39, 60)
    seen = _score(p, [(0.0, Qt.Key.Key_I)])
    assert seen["view"] == right  # the scoring window is cropped the same way
    assert "M02" in seen["subject"] and "compartment 2" in seen["subject"]
    assert "Is the mouse immobile?" in " ".join(
        w.text() for w in seen["dialog"].findChildren(type(p.status)))


def test_scoring_a_mouse_compares_watches_and_forgets(page):
    p, s, key = page
    # mouse 1 moves for its first ~2.5 s and then hangs still; the person says still from 1 s in
    seen = _score(p, [(0.0, Qt.Key.Key_M), (1.0, Qt.Key.Key_I)])
    assert seen["dialog"].layer is not None
    r = s.results[key]
    assert set(r.mouse_scores) == {0} and 0 in r.mouse_comparisons
    c = r.mouse_comparisons[0]
    assert set(r.mouse_scores[0].label) == {MOBILE, IMMOBILE}
    words = p.score_words.text()
    assert p.score_words.isVisibleTo(p) and "immobile" in words and f"{100 * c['agreement_share']:.1f}%" in words
    assert "kappa" in words and f"{c['labels'][IMMOBILE]['manual_s']:.1f} s by you" in words
    assert "one person's scoring" in p.limit_words.text() and p.limit_words.isVisibleTo(p)
    assert p.forget_button.isVisibleTo(p) and p.score_button.text() == "Score this mouse again"
    assert not p.across_words.isVisibleTo(p)  # one mouse: nothing across mice yet
    assert "1 mouse scored" in p.status.text()

    # watching: the strips, and as many differences on the bottom strip as the timeline has
    p.watch()
    assert p.lanes.isVisibleTo(p) and p.player.isVisibleTo(p) and not p.hidden_words.isVisibleTo(p)
    tl = s.immobility_timeline(key, 0)
    assert [title for title, _ in p.lanes.lanes] == ["Software", "You", "Differ"]
    differ_runs = [run for run in p.lanes.lanes[2][1] if run[2]]
    assert len(tl.differences()) >= 1 and len(differ_runs) == len(tl.differences())
    assert p.diff_box.isVisibleTo(p) and "disagree" in p.diff_words.text()
    long = tl.differences(1.0)
    if long:
        p.watch_frame(0)
        process_until(lambda: p.shown_frame == 0)
        p.jump_difference(1)  # a second before the difference begins (second review, 2026-11-24)
        index = s.video(key).index
        process_until(lambda: p.shown_frame == index.frame_at_time(max(long[0]["start_s"] - 1.0, 0.0)))
        p.watch_frame(long[0]["frame"])
        process_until(lambda: p.shown_frame == long[0]["frame"])
        assert "different" in p.view_words.text() and "You:" in p.view_words.text()
    w0 = r.analysis.results_by_animal[0][1].window_s[0]
    p.watch_time(w0 + 4.5)  # well into the still part: both say still
    process_until(lambda: p.shown_frame == p._wanted)
    assert "Software: <b>immobile</b>" in p.view_words.text() and "the same" in p.view_words.text()
    p.grab()

    # a second mouse: the agreement across mice appears, and the other mouse's scoring is its own
    p.mouse_combo.setCurrentIndex(1)
    assert not p.forget_button.isVisibleTo(p) and [t for t, _ in p.lanes.lanes] == ["Software"]
    _score(p, [(0.0, Qt.Key.Key_I)])
    assert set(s.results[key].mouse_scores) == {0, 1}
    assert p.across_words.isVisibleTo(p) and "2 mice scored by hand" in p.across_words.text()

    # forgetting one mouse's scoring clears it everywhere on the page
    p.forget_button.click()
    assert set(s.results[key].mouse_scores) == {0}
    assert not p.forget_button.isVisibleTo(p) and not p.score_words.isVisibleTo(p)
    assert not p.diff_box.isVisibleTo(p) and len(p.lanes.lanes) == 1
    assert p.score_button.text() == "Score this mouse by hand" and not p.across_words.isVisibleTo(p)
    p.watch(False)
    assert not p.lanes.isVisibleTo(p) and p.hidden_words.isVisibleTo(p)


def test_forced_swim_uses_its_own_word_and_key(qapp, tst_drawn_video, tmp_path):
    p, s, key = _page(tst_drawn_video, tmp_path, "forced_swim")
    try:
        assert "pressing F when it is floating" in p.score_intro.text()
        seen = _score(p, [(0.0, Qt.Key.Key_F)])
        assert "Is the mouse floating?" in " ".join(w.text() for w in seen["dialog"].findChildren(type(p.status)))
        assert set(s.results[key].mouse_scores[0].label) == {IMMOBILE}
        assert "floating" in p.score_words.text()
    finally:
        p.shutdown()
        p.close()


def test_a_threshold_is_suggested_from_the_scoring_and_used_on_request(page, monkeypatch):
    from vole.calibration import ThresholdSuggestion

    p, s, key = page
    assert not p.suggest_button.isVisibleTo(p)  # nothing scored yet
    _score(p, [(0.0, Qt.Key.Key_M), (1.0, Qt.Key.Key_I)])
    assert p.suggest_button.isVisibleTo(p)
    p.suggest_button.click()  # the drawn video is 6 s long: too little to go on
    assert "Not enough to go on" in p.suggest_words.text() and not p.use_button.isVisibleTo(p)
    made = ThresholdSuggestion(threshold=0.24, current=s.immobility_rule.threshold, agree=0.95, agree_current=0.9,
                               n_mice=2, scored_s=240.0, left_out_s=20.0,
                               held_out=[{"name": "left", "threshold": 0.24, "agree": 0.94, "person_s": 50.0,
                                          "software_s": 53.0},
                                         {"name": "right", "threshold": 0.26, "agree": 0.92, "person_s": 70.0,
                                          "software_s": 66.0}])
    monkeypatch.setattr(s, "threshold_suggestion", lambda: made)
    p.suggest_button.click()
    text = p.suggest_words.text()
    assert "2 mice" in text and "0.24" in text and "94%, 92%" in text and "+3 s, -4 s" in text
    assert p.use_button.isVisibleTo(p) and p.use_button.text() == "Use 0.24"
    p.use_button.click()
    assert s.immobility_rule.threshold == 0.24 and "Now using 0.24" in p.suggest_words.text()
    assert not p.use_button.isVisibleTo(p)
    _score(p, [(0.0, Qt.Key.Key_I)])  # scoring again: the old suggestion goes
    assert not p.suggest_words.isVisibleTo(p)
