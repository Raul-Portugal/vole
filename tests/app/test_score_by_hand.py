"""The score-by-hand dialog: keys, going back, undo, playback and finishing."""

from __future__ import annotations

import time

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from vole.app.score_by_hand import ScoreByHandDialog
from vole.video import build_index

from .conftest import process_until


@pytest.fixture()
def dialog(qapp, synth_maze):
    synth, _, _ = synth_maze
    index = build_index(synth.video_path)
    d = ScoreByHandDialog(synth.video_path, index, (0.0, float(index.time_s[-1])), scorer="tester")
    d.show()
    yield d
    d.close()


def test_first_frame_appears(dialog):
    process_until(lambda: dialog.view.image() is not None)
    assert dialog.current_time() == 0.0
    assert "Press a key" in dialog.state_label.text()


def test_keys_make_the_layer_after_finish(dialog):
    dialog.seek_time(0.5)
    dialog.press_key("c")
    dialog.seek_time(2.0)
    dialog.press_key("O")
    dialog.seek_time(3.5)
    dialog.finish()
    layer = dialog.layer
    assert layer is not None and dialog.scored_until == pytest.approx(3.5)
    assert list(layer.label) == ["closed", "open"]
    assert np.allclose(layer.start_s, [0.5, 2.0]) and np.allclose(layer.stop_s, [2.0, 3.5])


def test_real_key_events_score_and_space_plays(dialog):
    dialog.seek_time(1.0)
    QTest.keyClick(dialog, Qt.Key.Key_X)
    assert dialog.score.current() == "centre"
    QTest.keyClick(dialog, Qt.Key.Key_Space)
    assert dialog.playing
    QTest.keyClick(dialog, Qt.Key.Key_Space)
    assert not dialog.playing
    QTest.keyClick(dialog, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    assert dialog.score.current() is None


def test_key_not_in_scheme_is_ignored(dialog):
    dialog.press_key("q")
    dialog.press_key("zz")
    assert dialog.score.events == []


def test_back_forgets_what_was_scored_after_the_new_time(dialog):
    dialog.seek_time(0.2)
    dialog.press_key("C")
    dialog.seek_time(4.0)
    dialog.press_key("O")
    dialog.back(2.0)
    assert dialog.current_time() == pytest.approx(2.0)
    assert [lab for _, lab, _ in dialog.score.events] == ["closed"]
    dialog.back(100.0)
    assert dialog.current_time() == 0.0 and dialog.score.events == []
    assert not dialog.playing


def test_back_does_not_go_before_window_start(qapp, synth_maze):
    synth, _, _ = synth_maze
    index = build_index(synth.video_path)
    d = ScoreByHandDialog(synth.video_path, index, (1.0, 4.0))
    d.show()
    try:
        assert d.current_time() == 1.0
        d.seek_time(2.0)
        d.back()
        assert d.current_time() == 1.0
    finally:
        d.close()


def test_undo(dialog):
    dialog.seek_time(1.0)
    dialog.press_key("O")
    dialog.seek_time(2.0)
    dialog.press_key("C")
    dialog.undo()
    assert dialog.score.current() == "open"
    dialog.undo()
    assert dialog.score.current() is None


def test_playing_at_4x_reaches_the_end_and_stops(dialog):
    dialog.speed_combo.setCurrentIndex(3)
    dialog.press_key("O")
    t0 = time.monotonic()
    dialog.play()
    process_until(lambda: not dialog.playing, timeout=10)
    assert time.monotonic() - t0 < 5
    assert dialog.current_time() == dialog.window_s[1]
    assert dialog.reached_end
    dialog.finish()
    assert dialog.scored_until == dialog.window_s[1]
    assert dialog.layer.stop_s[-1] == dialog.window_s[1]


def test_done_asks_before_stopping_early(dialog):
    dialog.seek_time(1.0)
    dialog.press_key("X")
    dialog.seek_time(2.0)
    dialog.done_button.click()
    assert dialog.done_button.text().startswith("Stop here")
    assert dialog.layer is None
    dialog.done_button.click()
    assert dialog.layer is not None and dialog.scored_until == pytest.approx(2.0)


def test_finish_early_keeps_only_what_is_scored_so_far(dialog):
    dialog.seek_time(1.0)
    dialog.press_key("C")
    dialog.seek_time(2.5)
    dialog.finish()
    assert dialog.scored_until == pytest.approx(2.5)
    assert dialog.layer.stop_s[-1] == pytest.approx(2.5)
    assert float(dialog.layer.start_s[0]) == pytest.approx(1.0)


def test_closing_while_playing_stops_decoder(qapp, synth_maze):
    synth, _, _ = synth_maze
    index = build_index(synth.video_path)
    d = ScoreByHandDialog(synth.video_path, index, (0.0, float(index.time_s[-1])))
    d.show()
    process_until(lambda: d.view.image() is not None)
    d.play()
    process_until(lambda: d.current_time() > 0.1)
    d.close()
    assert not d.decoder.isRunning()
    assert not d._timer.isActive()
    assert d.layer is None
