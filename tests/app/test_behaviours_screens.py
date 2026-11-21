"""The Behaviours window, driven offscreen on the drawn plus maze (two copies of one video)."""

from __future__ import annotations

import csv
import shutil

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication, QPushButton

from vole.app.session import Session
from vole.tracks import IntervalLayer, load_tracks

from .conftest import process_until


@pytest.fixture
def two_videos(qapp, synth_maze, synth_tracks, tmp_path):
    from vole.video import build_index

    synth, fit, animal_cm = synth_maze
    _, paths = synth_tracks
    copy = tmp_path / "second.mp4"
    shutil.copy(synth.video_path, copy)
    s = Session()
    s.animal_length_cm = animal_cm
    s.out_dir = tmp_path / "results"
    keys = []
    for p in (synth.video_path, copy):
        s.add_video(p)
        keys.append(str(p))
        s.set_index(str(p), build_index(p))
    s.set_fit(type(fit)(**fit.__dict__))
    s.duration_min = 0.08
    for k in keys:
        s.set_tracks(k, load_tracks(paths["tracks"]))
        s.results[k].paths = {name: str(v) for name, v in paths.items()}
    return s, keys


def _layer(bouts, label):
    return IntervalLayer("manual", "manual:test", np.array([a for a, _ in bouts]), np.array([b for _, b in bouts]),
                         [label] * len(bouts), [""] * len(bouts))


def _button(widget, text: str) -> QPushButton:
    QApplication.processEvents()  # widgets added to a shown window are shown on the next turn
    found = [b for b in widget.findChildren(QPushButton) if b.text() == text and b.isVisibleTo(widget)]
    assert found, f"no button {text!r} among {[b.text() for b in widget.findChildren(QPushButton)]}"
    return found[0]


def test_the_behaviours_window_from_adding_to_export(two_videos, tmp_path):
    from vole.app.behaviours_window import BehavioursWindow
    from vole.app.page_results import export_all
    from vole.app.threads import busy_tasks

    s, keys = two_videos
    w = BehavioursWindow(s)
    w.show()
    assert w.video_list.count() == 2
    assert not w.find_button.isEnabled()  # nothing to find yet
    rule_words = " ".join(lab.text() for lab in w.left.findChildren(type(w.status)))
    assert "Not recommended" in rule_words  # stretch-attend is offered but marked

    _button(w.left, "Add").click()  # the first rule offered: head dip
    w.name_edit.setText("Sniffing")
    w.key_edit.setText("n")
    w.teach_button.click()
    assert s.behaviours.behaviours() == ["head dip", "sniffing"]
    assert "score sniffing on at least 2 videos" in " ".join(
        lab.text() for lab in w.left.findChildren(type(w.status))).lower()

    w.find_button.click()
    process_until(lambda: not w.busy and busy_tasks() == 0, 60)
    assert w.table.rowCount() == 2 and w.table.item(0, 0).text() == "Head dip"
    assert w.table.item(1, 1).text() == "–"  # sniffing: not trained yet
    assert "Found the behaviours on 2 videos" in w.status.text()

    w0, w1 = s.behaviour_window(keys[0])
    for k in keys:
        s.set_behaviour_score(k, _layer([(w0 + 0.5, w0 + 1.5), (w0 + 2.5, w0 + 3.0)], "sniffing"), w1)
    _button(w.left, "Train").click()
    assert w.training == "sniffing"
    process_until(lambda: not w.busy and w.training is None, 180)
    assert "kappa" in w.trained_words["sniffing"]
    assert "sniffing" in [n for n, _, _ in w.strips.rows]
    assert w.table.item(1, 1).text() != "–"
    assert "learned from this video" in w.comparison.text()
    assert "kappa" in w.comparison.text() and not w.kappa_words.isHidden()  # head dip, against the scoring

    _button(w.left, "Suggest stretches to score").click()  # 5-second videos: no 10-second stretch to offer
    assert w.suggested["sniffing"] == []

    # score the second video in the scoring window: sniffing from 1 s to 2 s
    w.video_list.setCurrentRow(1)
    d = w.scoring_dialog(keys[1])
    d.seek_time(w0 + 1.0)
    d.press_key("n")
    assert "Sniffing" in d.state_label.text()
    d.seek_time(w0 + 2.0)
    d.press_key("n")
    d.seek_time(w1)
    d.finish()
    w.keep_scoring(keys[1], d)
    sc = s.behaviours.scorings[keys[1]]["sniffing"]
    assert len(sc.bouts) == 1 and sc.bouts[0][0] == pytest.approx(w0 + 1.0, abs=0.1)
    assert "Scored by hand from" in w.score_words.text()

    target = tmp_path / "saved"
    target.mkdir()
    w.choose_save = lambda name: str(target / name)
    _button(w.left, "Save this classifier…").click()
    assert (target / "sniffing.vole-classifier.json").exists()

    s.out_dir = tmp_path / "results_here"
    saved = w.save_files()  # straight from the window, without the Results step
    assert {p.name for p in saved} == {"behaviours.csv", "behaviour_bouts.csv"}
    assert "results_here" in w.status.text()

    out = export_all(s, tmp_path / "export")
    names = {p.name for p in out}
    assert {"behaviours.csv", "behaviour_bouts.csv"} <= names
    rows = list(csv.DictReader((tmp_path / "export" / "behaviours" / "behaviours.csv").open(encoding="utf-8")))
    assert {r["behaviour"] for r in rows} == {"head dip", "sniffing"}
    assert "gradient-boosted" in (tmp_path / "export" / "methods.txt").read_text(encoding="utf-8")

    w.ask = lambda question: True
    w.remove("sniffing")
    assert s.behaviours.behaviours() == ["head dip"]
    assert w.table.rowCount() == 1
    w.close()


def test_the_results_step_opens_it_only_where_it_applies(two_videos):
    from vole.app.page_results import ResultsPage
    from vole.app.threads import busy_tasks

    s, _ = two_videos
    page = ResultsPage(s)
    page.refresh()
    assert not page.behaviours_button.isHidden() and page.behaviours_words.isHidden()
    page.open_behaviours()
    assert page.behaviours_window.isVisible()
    page.behaviours_window.close()
    process_until(lambda: busy_tasks() == 0, 60)

    empty = ResultsPage(Session())
    empty.refresh()
    assert empty.behaviours_button.isHidden()


def test_the_player_steps_through_bouts_and_keeps_the_verdicts(two_videos, tmp_path, monkeypatch):
    from vole.app.behaviours_window import BehavioursWindow

    s, keys = two_videos
    _button(BehavioursWindow(s).left, "Add").click()  # head dip
    w0, _w1 = s.behaviour_window(keys[0])
    bouts = [(w0 + 0.5, w0 + 1.0), (w0 + 2.0, w0 + 2.6)]
    real = s.behaviour_strips
    monkeypatch.setattr(s, "behaviour_strips", lambda key: {n: {**v, "software": bouts}
                                                             for n, v in real(key).items()})
    w = BehavioursWindow(s)
    w.show()
    p = w.player
    process_until(lambda: p.view.image() is not None, 20)
    assert p.behaviour.currentText() == "head dip" and p.counter.text() == "2 bouts"
    assert not p.agree_button.isEnabled()  # between bouts: nothing to judge
    p.jump(1)
    assert p.now() >= bouts[0][0] - 0.05 and p.counter.text() == "bout 1 of 2"
    p.judge(True)  # agreed, and on to the next bout
    assert p.counter.text() == "bout 2 of 2"
    p.judge(False)
    assert s.bout_checks(keys[0], "head dip") == {f"{bouts[0][0]:.3f}": True, f"{bouts[1][0]:.3f}": False}
    assert "1 are head dip" in p.check_words.text() or "1 is head dip" in p.check_words.text()
    p.jump(-1)
    assert p.counter.text() == "bout 1 of 2"
    w.strips.seek.emit(w0 + 2.2)  # a click on the strips moves the player
    assert p.counter.text() == "bout 2 of 2" and w.strips.position == pytest.approx(p.now())

    from vole.app.saved_session import open_session, save_session

    path = save_session(s, tmp_path / "saved" / "vole_session.json")
    t = Session()
    open_session(t, path)
    assert t.bout_checks(keys[0], "head dip") == s.bout_checks(keys[0], "head dip")
    w.close()


def test_pattern_examples_play_as_clips(two_videos):
    from vole.app.behaviour_player import PatternExamples, clip_pictures

    s, keys = two_videos
    s.run_discovery(n_patterns=3, n_runs=1)
    w0, _ = s.behaviour_window(keys[0])
    pics = clip_pictures(s, keys[0], w0 + 0.5, w0 + 1.5, n=4, size=64)
    assert len(pics) == 4 and pics[0].shape == (64, 64, 3)
    ex = PatternExamples(s)
    ex.refresh()
    assert ex.chooser.count() == 3
    process_until(lambda: len(ex.clips) > 0, 30)
    seen = []
    ex.watch.connect(lambda subj, t: seen.append((subj, t)))
    ex.clips[0].mousePressEvent(None)
    assert seen and seen[0][0] in keys
    ex.name_edit.setText("walking")
    ex._named()
    j = ex.chooser.currentData()
    assert s.pattern_names() == {j: "walking"} and "(walking)" in ex.chooser.currentText()
