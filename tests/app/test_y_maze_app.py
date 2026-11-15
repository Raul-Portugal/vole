"""The Y-maze through the application: choosing the test, the fit, measures with text, scoring by
hand with the order of arm entries, the pages, the worker process and export."""

from __future__ import annotations

import json
import queue
import threading

import pytest

from vole.app.arena_fit import PlusMazeFit, YMazeFit, load_fit
from vole.app.session import ARENA, ASSAY, ENTRY_DEPTH, ENTRY_SHARE, REVIEW, VIDEOS, Session
from vole.scoring import ManualScore, y_maze_scheme
from vole.tracks import load_tracks

from .conftest import process_until

Y = "y_maze_alternation"
PLUS = "elevated_plus_maze"


def _session(synth, fit, paths=None, animal_cm=9.0) -> tuple[Session, str]:  # noqa: ANN001
    from vole.video import build_index

    s = Session()
    s.animal_length_cm = animal_cm
    s.add_video(synth.video_path)
    key = str(synth.video_path)
    s.set_index(key, build_index(synth.video_path))
    s.set_assay_choice(Y)
    s.set_fit(YMazeFit(**fit.__dict__))
    if paths is not None:
        s.set_tracks(key, load_tracks(paths["tracks"]))
    return s, key


@pytest.fixture
def y_session(qapp, synth_y_maze, synth_y_tracks):
    synth, fit, animal_cm = synth_y_maze
    _, paths = synth_y_tracks
    return _session(synth, fit, paths, animal_cm)


def test_choosing_the_y_maze_gives_a_y_fit_an_8_minute_test_and_its_own_entry_rule(qapp, synth_y_maze):
    from vole.video import build_index

    synth, _, _ = synth_y_maze
    s = Session()
    assert s.assay_id == PLUS and s.duration_min == 5.0 and s.arena_kind == "plus_maze"
    s.add_video(synth.video_path)
    s.set_index(str(synth.video_path), build_index(synth.video_path))
    assert isinstance(s.fit, PlusMazeFit)
    s.confirm(VIDEOS)
    s.confirm(ASSAY)
    s.confirm(ARENA)
    seen = []
    s.changed.connect(seen.append)
    s.set_assay_choice(Y)
    assert "assay" in seen and isinstance(s.fit, YMazeFit) and s.arena_kind == "y_maze"
    assert s.confirmed == {VIDEOS, ASSAY}  # the Arena step must be done again
    d = s.definition()
    assert d.id == Y and d.duration_s == pytest.approx(480.0) and s.duration_min == 8.0
    # the Y-maze's own default: 85% of the body in the arm
    assert s.entry_rule == ENTRY_SHARE and d.zone_rule.point == "body_share"
    assert d.zone_rule.body_share == pytest.approx(0.85)
    assert s.entry_rule_words() == "at least 85% of the body is in the arm"
    s.entry_rule = ENTRY_DEPTH
    assert s.definition().zone_rule.point == "body_centre" and s.definition().zone_rule.entry_depth_cm == 2.0
    s.entry_rule = ENTRY_SHARE
    with pytest.raises(ValueError):
        s.set_fit(PlusMazeFit.default_for(640, 480))  # a plus-maze fit does not suit a Y-maze test
    s.set_assay_choice(PLUS)
    assert isinstance(s.fit, PlusMazeFit) and s.duration_min == 5.0
    assert s.entry_rule == ENTRY_DEPTH  # back to the plus maze's default
    s.entry_rule = ENTRY_SHARE
    assert s.definition().zone_rule.body_share == pytest.approx(0.8)
    assert s.entry_rule_words() == "at least 80% of the body is in the arm"
    assert s.zone_words()["open"] == "open arms"


def test_a_y_maze_run_has_text_measures_and_switching_the_test_clears_it(y_session):
    s, key = y_session
    r = s.results[key]
    result = r.analysis.result
    assert result.definition.id == Y
    assert set(result.texts) >= {"arm_sequence", "start_arm"}
    assert isinstance(result.value("arm_sequence"), str)
    assert set(result.texts["arm_sequence"]) <= set("ABC")
    assert r.analysis.record["arena"]["kind"] == "y_maze"
    assert s.scoring_scheme().label_for_key("B") == "arm_b"
    s.set_assay_choice(PLUS)
    assert s.results == {} and not s.is_reachable(REVIEW)


def test_hand_scoring_a_y_maze_compares_the_order_of_arm_entries(y_session):
    from vole.scoring import sequence_words

    s, key = y_session
    r = s.results[key]
    w0, w1 = r.analysis.result.window_s
    score = ManualScore(y_maze_scheme(), scorer="test")
    for i, lab in enumerate(["arm_a", "centre", "arm_b", "centre", "arm_c", "centre", "arm_a"]):
        score.press(lab, w0 + i * (w1 - w0) / 8)
    s.set_manual_score(key, score.to_layer(w1))
    seq = r.sequence_comparison
    assert seq is not None and seq["manual"] == "BCA" and seq["manual_entries"] == 3
    assert seq["window_s"] == r.score_comparison["window_s"]
    assert seq["automatic"] == "".join(ch for ch in seq["automatic"] if ch in "ABC")
    assert set(r.score_comparison["labels"]) <= {"arm_a", "arm_b", "arm_c", "centre"}
    assert "Order of arm entries" in sequence_words(seq) or "same order" in sequence_words(seq)
    agreement = s.score_agreement()
    assert agreement is not None and agreement["n_videos"] == 1
    # moving the start recomputes both comparisons
    s.set_start(key, w0 + 0.2)
    assert r.sequence_comparison is not None and r.sequence_comparison["window_s"][0] >= w0 + 0.2 - 1e-9
    s.set_manual_score(key, None)
    assert r.sequence_comparison is None


def test_the_pages_follow_the_y_maze(y_session, synth_y_maze, synth_y_tracks):
    from vole.app.page_arena import ArenaPage
    from vole.app.page_assay import AssayPage
    from vole.app.page_results import RULE_HEADERS, ResultsPage
    from vole.app.page_run import RunPage
    from vole.app.page_validate import ValidatePage, zone_words

    s, key = y_session
    r = s.results[key]
    assay = AssayPage(s)
    assay.refresh()
    assert assay.assay_buttons[Y].isChecked() and assay.duration.value() == 8.0
    assert not assay.conventions.isHidden() and "fewer than 8 arm entries" in assay.conventions.text()
    assert "85%" in assay.rule_share.text()
    assert "Order of arm entries" in assay.measures_label.text()

    arena = ArenaPage(s)
    try:
        arena.refresh()
        assert arena.open_box.isHidden() and not arena.letters_box.isHidden()
        assert "letters A, B and C" in arena.intro.text() and "triangle" in arena.length_hint.text()
        before = dict(s.fit.arm_lengths_px), s.fit.rotation_deg
        arena.move_letters_button.click()
        assert s.fit.rotation_deg != before[1]
        arena.reverse_letters_button.click()
        assert s.fit.clockwise is False
        assert s.results == {}  # the letters changed: the run is stale
    finally:
        arena.shutdown()

    synth, fit, animal_cm = synth_y_maze
    s2, key2 = _session(synth, fit, synth_y_tracks[1], animal_cm)  # a fresh one: the letters were moved
    run = RunPage(s2)
    run.refresh()
    assert run.settings_words.text().startswith("Y-maze, spontaneous alternation, 8 min")

    validate = ValidatePage(s2)
    results = ResultsPage(s2)
    try:
        r2 = s2.results[key2]
        assert zone_words(s2.arena(), "arm_b") == "arm B" and zone_words(s2.arena(), "centre") == "centre"
        w0, w1 = r2.analysis.result.window_s
        score = ManualScore(y_maze_scheme())
        score.press("arm_b", w0)
        score.press("centre", (w0 + w1) / 2)
        validate.refresh()
        validate.set_score(score.to_layer(w1))
        assert "Arm B: you" in validate.score_words.text()
        assert "arm entries" in validate.score_words.text().lower()

        results.refresh()
        labels = [results.table.item(i, 0).text() for i in range(results.table.rowCount())]
        row = labels.index("Order of arm entries")
        shown = results.table.item(row, 1).text()
        assert shown.replace(" ", "") == (r2.analysis.result.texts["arm_sequence"] or "none")
        for i in range(results.table.rowCount()):
            assert results.table.item(i, 1).text().lower() not in ("nan", "inf")
        assert "arm A orange" in results.path_words.text()
        headers = [results.rules_table.horizontalHeaderItem(c).text() for c in range(4)]
        assert headers == RULE_HEADERS["y_maze"]
        process_until(lambda: r2.comparison is not None, timeout=60)
        results._show()
        assert "85%" in results.rules_table.item(2, 0).text()
        assert results.rules_table.item(2, 0).text().endswith("(your choice)")  # 85% of the body, the Y-maze default
        assert set(results.rules_table.item(1, 3).text()) <= set("ABC") or \
            results.rules_table.item(1, 3).text() == "none"
        assert results.shift_table.rowCount() == len(s2.assay.shift_measures)
        assert "Arm B" in results.score_line.text() and "arm entries" in results.score_line.text()
        process_until(lambda: not results._sensitivity_running and not results._comparisons_running, 60)
    finally:
        validate.shutdown()
    assert r.analysis is not None and key


def test_a_y_maze_job_runs_in_the_worker_entry_point_and_exports(qapp, synth_y_maze, tmp_path):
    from vole.app.jobs import Job, run_job
    from vole.app.page_results import export_all

    synth, fit, animal_cm = synth_y_maze
    s, key = _session(synth, fit, animal_cm=animal_cm)
    job = Job(key=key, video=str(synth.video_path), arena=s.arena().to_dict(),
              definition=s.definition().to_dict(), polarity="dark", animal_length_cm=animal_cm,
              out_dir=str(tmp_path / "run"))
    messages: queue.Queue = queue.Queue()
    run_job(job, messages, threading.Event())
    items = []
    while not messages.empty():
        items.append(messages.get_nowait())
    kind, _, paths = items[-1]
    assert kind == "done", paths
    record = json.loads(open(paths["run_record"], encoding="utf-8").read())
    assert record["assay"]["id"] == Y and record["arena"]["kind"] == "y_maze"
    s.set_tracks(key, load_tracks(paths["tracks"]))
    written = {p.name: p for p in export_all(s, tmp_path / "export")}
    wide = written["measures_wide.csv"].read_text(encoding="utf-8-sig")
    assert "Order of arm entries" in wide and "Spontaneous alternation (%)" in wide
    assert "Y-maze" in written["methods.txt"].read_text(encoding="utf-8")


def test_a_saved_fit_of_the_other_maze_is_refused_in_plain_words(tmp_path):
    path = PlusMazeFit.default_for(640, 480).save(tmp_path / "plus.json")
    with pytest.raises(ValueError, match="plus-maze fit, but the test chosen in the Assay step is the Y-maze"):
        load_fit(path, "y_maze")


def test_the_y_maze_can_be_dragged_on_screen_and_shows_its_letters(qapp):
    from PySide6.QtCore import QPointF
    from PySide6.QtGui import QImage

    from vole.app.widgets import ArenaEditor

    editor = ArenaEditor()
    editor.resize(640, 360)
    img = QImage(1280, 720, QImage.Format.Format_RGB32)
    img.fill(0)
    editor.set_image(img)
    fit = YMazeFit(centre=(632, 302), arm_width_px=116, arm_lengths_px={k: 300 for k in "abc"},
                   rotation_deg=180, clockwise=False, arm_length_cm=50)
    editor.set_fit(fit)
    hx, hy = fit.handles()["b"]
    start = editor.to_widget(hx, hy)
    assert editor.handle_at(start) == "b"
    editor.press(start)
    dx, dy = fit.direction("b")
    editor.move(QPointF(start.x() + 10 * dx, start.y() + 10 * dy))  # 10 screen px = 20 picture px
    editor.release()
    assert fit.arm_lengths_px["b"] == pytest.approx(320, abs=0.5) and fit.arm_lengths_px["a"] == 300
    shot = editor.grab().toImage()
    # the letter A is written in white on arm A (pointing down with rotation 180)
    lx, ly = fit.letter_points()["a"]
    w = editor.to_widget(lx, ly)
    whites = sum(shot.pixelColor(int(w.x()) + i, int(w.y()) + j).lightness() > 240
                 for i in range(-8, 9) for j in range(-8, 9))
    assert whites > 5


def test_long_orders_of_arm_entries_are_shown_in_groups_that_can_wrap():
    from vole.app.assays import group_sequences, grouped

    assert grouped("ACBACABACAC") == "ACBAC ABACA C" and grouped("") == ""
    assert group_sequences("you ACBACABACAC; software ABC.") == "you ACBAC ABACA C; software ABC."
