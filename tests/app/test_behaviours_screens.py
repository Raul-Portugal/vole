"""The Behaviours window, driven offscreen on the drawn plus maze (two copies of one video; six for the groups):
the Behaviours step, Watch (bouts of a behaviour or pattern, played by timestamps) and Groups."""

from __future__ import annotations

import csv
import shutil

import numpy as np
import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtTest import QTest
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
    assert w.video_list.count() == 2 and w.score_choice.count() == 2
    assert w.stack.currentIndex() == 0  # the Behaviours step first
    assert not w.patterns_view.isVisible()  # no pattern found yet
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
    assert {p.name for p in saved} == {"behaviours.csv", "behaviour_bouts.csv", "behaviours_run_record.json"}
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


def _bouts_of(monkeypatch, s, bouts):
    real = s.behaviour_strips
    monkeypatch.setattr(s, "behaviour_strips", lambda key: {n: {**v, "software": bouts} for n, v in real(key).items()})


def test_behaviours_added_after_opening_are_listed_to_watch(two_videos):
    """The recorded screens showed an empty "Bouts of" list with "0 bouts" although behaviours were found."""
    from vole.app.behaviours_window import BehavioursWindow
    from vole.app.threads import busy_tasks

    s, _ = two_videos
    w = BehavioursWindow(s)  # opened before anything is added, as from the Results step
    w.show()
    assert w.chooser.count() == 0 and "Add a behaviour" in w.check_words.text()
    w.add_rule("head_dip")
    w.find_all()
    process_until(lambda: not w.busy and busy_tasks() == 0, 60)
    assert w.chooser.currentData() == ("behaviour", "head dip")
    n = len(s.behaviour_result(w.current_key())["head dip"]["bouts"])
    assert len(w.bout_items) == n and w.bout_table.rowCount() == n
    assert w.counter.text() == f"{n} bout{'' if n == 1 else 's'}"
    assert [b.text() for b in w.lane_boxes.values()] == ["Head dip"]
    w.close()


def test_the_player_steps_through_bouts_by_item_and_keeps_the_verdicts(two_videos, tmp_path, monkeypatch):
    from vole.app.behaviours_window import BehavioursWindow

    s, keys = two_videos
    s.add_behaviour_rule("head_dip")
    s.detect_behaviours()  # found: its lane is drawn
    w0, _w1 = s.behaviour_window(keys[0])
    bouts = [(w0 + 0.5, w0 + 1.0), (w0 + 2.0, w0 + 2.6)]
    _bouts_of(monkeypatch, s, bouts)
    w = BehavioursWindow(s)
    w.show()
    w.show_tab(1)
    p = w.player
    process_until(lambda: p.view.image() is not None, 20)
    assert w.chosen() == ("behaviour", "head dip") and w.counter.text() == "2 bouts"
    assert not w.agree_button.isEnabled()  # no bout chosen: nothing to judge
    first = float(p.index.time_s[0])

    w.jump(1)  # the first bout, from two seconds before it (here the video's start)
    assert w.selected == 0 and w.counter.text() == "bout 1 of 2"
    assert p.current == p.index.frame_at_time(max(bouts[0][0] - 2.0, first)) and p.playing
    assert w.strips.mark == bouts[0] and w.agree_button.isEnabled()  # judged by its place in the list
    w.jump(1)  # by item: the second bout, whose lead-in starts before the first bout
    assert w.selected == 1 and p.now() < bouts[0][0]
    w.jump(-1)  # still the bout before it, although the video shows a moment before both
    assert w.selected == 0
    w.judge(True)  # agreed, and on to the next bout
    assert w.selected == 1 and w.counter.text() == "bout 2 of 2"
    w.judge(False)
    assert s.bout_checks(keys[0], "head dip") == {f"{bouts[0][0]:.3f}": True, f"{bouts[1][0]:.3f}": False}
    assert "1 is head dip" in w.check_words.text()
    assert [w.bout_table.item(r, 4).text() for r in range(2)] == ["yes", "no"]

    # a click on a coloured block of the strips: a second before the block begins
    QApplication.processEvents()
    w.strips.grab()  # painted: the blocks' places are known
    x = w.strips._x((bouts[1][0] + bouts[1][1]) / 2)
    y = next(r.center().y() for r, a, _ in w.strips._blocks if a == bouts[1][0])
    assert w.strips.block_at(QPointF(x, y)) == bouts[1]
    seen = []
    w.strips.seek.connect(seen.append)
    QTest.mouseClick(w.strips, Qt.MouseButton.LeftButton, pos=QPoint(int(x), int(y)))
    assert seen[-1] == pytest.approx(bouts[1][0] - 1.0)
    assert p.current == p.index.frame_at_time(bouts[1][0] - 1.0) and not p.playing

    from vole.app.saved_session import open_session, save_session

    path = save_session(s, tmp_path / "saved" / "vole_session.json")
    t = Session()
    open_session(t, path)
    assert t.bout_checks(keys[0], "head dip") == s.bout_checks(keys[0], "head dip")
    w.close()


def test_playing_follows_the_timestamps_at_the_chosen_speed(two_videos):
    from vole.app.behaviour_player import BehaviourPlayer

    s, keys = two_videos
    p = BehaviourPlayer(s)
    p.open(keys[0])
    wall = [100.0]
    p.clock = lambda: wall[0]
    t0 = float(p.index.time_s[0])
    p.play(from_s=t0)
    wall[0] += 1.0
    p._tick()
    assert p.current == p.index.frame_at_time(t0 + 1.0)  # one second of video per second, whatever the frame rate
    p.next_speed()  # 2x from the frame on show
    assert p.speed == 2.0 and p.speed_button.text() == "2×" and p.playing
    here = p.now()
    wall[0] += 0.5
    p._tick()
    assert p.current == p.index.frame_at_time(here + 1.0)
    p.pause()
    # a bout: from two seconds before to two seconds after, then it stops; looped, it starts again
    a, b = t0 + 2.5, t0 + 2.8
    p.watch(a, b, "Head dip", "#E69F00")
    assert p.current == p.index.frame_at_time(a - 2.0)
    assert p._tags() == []  # before the bout: no name on the picture
    from PySide6.QtGui import QImage

    p._show_frame(p.current, QImage(4, 4, QImage.Format.Format_Grayscale8))
    shown = p.current
    p.seek_time(a + 0.1)
    # until the picture of the new moment arrives, marks and names are drawn for the picture on show
    assert p.shown == shown and p._tags() == []
    p._show_frame(p.current, QImage(4, 4, QImage.Format.Format_Grayscale8))
    assert p.shown == p.current and p._tags()[0] == ("Head dip", "#E69F00", True)
    p.play(from_s=p.span[0], until_s=p.span[1])
    wall[0] += 100.0
    p._tick()
    assert not p.playing and p.current == p.index.frame_at_time(min(b + 2.0, float(p.index.time_s[-1])))
    p.loop_button.setChecked(True)
    p.play(from_s=p.span[0], until_s=p.span[1])
    wall[0] += 100.0
    p._tick()
    assert p.playing and p.current == p.index.frame_at_time(p.span[0])
    p.shutdown()


def test_patterns_are_a_lane_and_their_bouts_are_watched_across_videos(two_videos):
    from vole.app.behaviour_player import OverviewClips
    from vole.app.behaviours_window import BehavioursWindow

    s, keys = two_videos
    s.run_discovery(n_patterns=3, n_runs=1)
    w = BehavioursWindow(s)
    w.show()
    view = w.patterns_view
    assert view.rowCount() == 3 and view.editTriggers() == view.EditTrigger.NoEditTriggers
    assert "SD" not in view.item(0, 4).text()
    assert w.strips.patterns and sum(len(lane["bouts"]) for lane in w.strips.patterns) > 0
    assert "Patterns" in w.lane_boxes
    w.lane_boxes["Patterns"].setChecked(False)
    assert "Patterns" in w.strips.hidden
    w.lane_boxes["Patterns"].setChecked(True)

    j = int(view.item(0, 0).data(Qt.ItemDataRole.UserRole))
    w._watch_pattern_row(0)  # "Watch this pattern": the Watch step, its bouts on every video
    assert w.stack.currentIndex() == 1 and w.chosen() == ("pattern", j)
    assert w.bout_items == s.pattern_bouts(j) and w.selected == 0
    assert {k for k, _, _ in w.bout_items} <= set(keys)
    other = next((i for i, (k, _, _) in enumerate(w.bout_items) if k != w.current_key()), None)
    assert other is not None
    w.go_to_bout(other)  # a bout of the other video opens that video, the list kept
    key, a, b = w.bout_items[other]
    p = w.player
    assert w.current_key() == key and p.key == key and w.selected == other and w.bout_items == s.pattern_bouts(j)
    first, last = float(p.index.time_s[0]), float(p.index.time_s[-1])
    assert p.current == p.index.frame_at_time(max(a - 2.0, first)) and p.playing
    assert p._play_until == pytest.approx(min(b + 2.0, last)) and w.strips.mark == (a, b)
    p.clock = lambda: 1e12
    p._tick()
    assert not p.playing and p.current == p.index.frame_at_time(min(b + 2.0, last))
    assert w.agree_button.isHidden()  # no verdicts on patterns

    w.pattern_name.setText("walking")
    w._named()
    assert s.pattern_names() == {j: "walking"} and w.chooser.currentText().startswith("walking")
    assert view.item(0, 0).text() == "walking"

    clips = OverviewClips(s)
    clips.show_pattern(j)
    process_until(lambda: len(clips.clips) > 0, 30)
    seen = []
    clips.watch.connect(lambda subj, a0, b0: seen.append((subj, a0, b0)))
    clips.clips[0].mousePressEvent(None)
    assert seen and seen[0][0] in keys
    w.watch_bout(*seen[0])  # a clip opens its bout in the player
    assert w.player.mark is not None and w.player.mark[0] == seen[0][1]
    w.close()


@pytest.fixture
def six_videos(qapp, synth_maze, synth_tracks, tmp_path):
    """Six copies of the drawn plus maze in two groups; the drug group's paths stretched (more distance)."""
    from dataclasses import replace

    from vole.video import build_index

    synth, fit, animal_cm = synth_maze
    _, paths = synth_tracks
    base = load_tracks(paths["tracks"])
    s = Session()
    s.animal_length_cm = animal_cm
    s.out_dir = tmp_path / "results"
    keys = []
    for i in range(6):
        copy = tmp_path / f"mouse{i}.mp4"
        shutil.copy(synth.video_path, copy)
        s.add_video(copy)
        keys.append(str(copy))
        s.set_index(str(copy), build_index(copy))
        s.set_subject(str(copy), group="saline" if i < 3 else "drug")
    s.set_fit(type(fit)(**fit.__dict__))
    s.duration_min = 0.08
    for i, k in enumerate(keys):
        tr = replace(base, position=base.position.copy())
        factor = (1.0 + 0.02 * i) if i < 3 else (1.25 + 0.02 * i)
        mid = np.nanmean(tr.position[:, 0, 0], axis=0)
        tr.position[:, 0] = mid + (tr.position[:, 0] - mid) * factor
        s.set_tracks(k, tr)
    return s, keys


def test_the_groups_step_ranks_what_separates_two_groups(six_videos):
    from vole.app.behaviours_window import BehavioursWindow, EffectBar
    from vole.app.threads import busy_tasks

    s, _ = six_videos
    w = BehavioursWindow(s)
    w.show()
    w.show_tab(2)
    assert [w.group_a.itemText(i) for i in range(w.group_a.count())] == ["drug", "saline"]
    assert w.group_a.currentText() == "drug" and w.group_b.currentText() == "saline"
    assert w.groups_needed.isHidden() and w.compare_button.isEnabled()
    assert not w.include_boxes["patterns"].isEnabled()  # no patterns found yet
    w.group_a.setCurrentText("saline")
    w.group_b.setCurrentText("drug")
    w.compare()
    process_until(lambda: not w.busy and busy_tasks() == 0, 120)
    c = s.group_comparison
    assert c.group_a == "saline" and w.diff_table.rowCount() == len(c.rows) > 0
    assert "saline (3 animals) and drug (3 animals)" in w.groups_result.text()
    assert isinstance(w.diff_table.cellWidget(0, 3), EffectBar)
    assert w.diff_table.horizontalHeaderItem(1).text() == "Mean\nsaline"
    r = next(i for i, row in enumerate(c.rows) if row.name.lower().startswith("distance"))
    assert r < 3
    w.diff_table.selectRow(r)
    assert len(w.dots.values) == 6 and w.dot_title.text() == c.rows[r].name
    assert w.watch_typical.isHidden()  # a test measure has no bouts to watch
    written = {p.name for p in w.save_files()}
    assert "group_differences.csv" in written
    w.close()


def test_the_groups_step_says_how_to_give_videos_a_group(two_videos):
    from vole.app.behaviours_window import BehavioursWindow

    s, _ = two_videos
    w = BehavioursWindow(s)
    w.show()
    w.show_tab(2)
    assert not w.groups_needed.isHidden() and "Videos step" in w.groups_needed.text()
    assert not w.compare_button.isEnabled()
    w.close()


