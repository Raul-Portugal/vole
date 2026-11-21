"""The window: steps unlock in order, every step shows, values display correctly."""

from __future__ import annotations

import math

import numpy as np
import pytest
from PySide6.QtCore import QPointF
from PySide6.QtGui import QImage

from vole.app.arena_fit import PlusMazeFit
from vole.app.page_results import format_value
from vole.app.session import RESULTS, REVIEW, RUN, STEPS, VALIDATE, timing_note
from vole.app.threads import busy_tasks

from .conftest import process_until


def test_format_value_leaves_missing_values_empty():
    assert format_value(math.nan, "s") == ""
    assert format_value(None, "s") == ""
    assert format_value(math.inf, "%") == ""
    assert format_value(0.0, "count") == "0"
    assert format_value(4.0, "count") == "4"
    assert format_value(16.268, "s") == "16.3"
    assert format_value(2.6349, "cm/s") == "2.63"


def test_timing_note_in_plain_words():
    assert timing_note(0.0, 0) == ""
    note = timing_note(0.031, 464)
    assert note.startswith("3.1% of frames are missing") and "real timestamps" in note


def test_dragging_a_handle_on_screen_changes_that_parameter(qapp):
    from vole.app.widgets import ArenaEditor

    editor = ArenaEditor()
    editor.resize(640, 360)
    img = QImage(1280, 720, QImage.Format.Format_RGB32)
    img.fill(0)
    editor.set_image(img)
    fit = PlusMazeFit(centre=(640, 360), arm_width_px=50, arm_lengths_px={a: 250 for a in
                      ("left", "right", "up", "down")}, arm_length_cm=30)
    editor.set_fit(fit)
    changes = []
    editor.fit_changed.connect(lambda: changes.append(1))
    hx, hy = fit.handles()["right"]
    start = editor.to_widget(hx, hy)  # the picture is shown at half size
    assert editor.handle_at(start) == "right"
    assert editor.press(start)
    editor.move(QPointF(start.x() + 20, start.y() + 5))
    editor.release()
    assert fit.arm_lengths_px["right"] == pytest.approx(290, abs=0.5)
    assert fit.arm_lengths_px["left"] == 250 and fit.centre == (640.0, 360.0) and changes
    # inside an arm (away from handles) the whole maze moves
    inside = editor.to_widget(640 - 25 - 120, 360)
    assert editor.handle_at(inside) == "centre"
    editor.press(inside)
    editor.move(QPointF(inside.x() + 10, inside.y()))
    editor.release()
    assert fit.centre == pytest.approx((660.0, 360.0))
    assert fit.arm_lengths_px["right"] == pytest.approx(290, abs=0.5)


def test_walk_every_step_with_state_injected(qapp, synth_maze, synth_tracks):
    from vole.app.window import MainWindow
    from vole.tracks import load_tracks
    from vole.video import build_index

    synth, fit, animal_cm = synth_maze
    analysis, paths = synth_tracks
    win = MainWindow(appearance="light")
    win.resize(1280, 800)
    win.show()
    s = win.session
    s.animal_length_cm = animal_cm

    def reachable():
        return [s.is_reachable(i) for i in range(len(STEPS))]

    assert reachable() == [True] + [False] * (len(STEPS) - 1)
    assert not win.go(3) and win.current == 0
    assert not win.step_buttons[1].isEnabled()

    # 1 Videos
    video = synth.video_path
    s.add_video(video)
    key = str(video)
    assert not s.is_complete(0)  # still being read
    s.set_index(key, build_index(video))
    assert reachable()[:3] == [True, True, False]
    assert win.step_buttons[1].isEnabled() and not win.step_buttons[2].isEnabled()
    win.advance(0)
    assert win.current == 1
    # 2 Assay
    assay_page = win.pages[1]
    assert "Walf &amp; Frye" in assay_page.measures_label.text()
    win.advance(1)
    assert win.current == 2
    # 3 Arena: a fit without the real arm length cannot continue
    no_scale = PlusMazeFit(**{**fit.__dict__, "arm_length_cm": None})
    s.set_fit(no_scale)
    win.pages[2].refresh()
    assert not win.pages[2].next_button.isEnabled()
    win.advance(2)
    assert not s.is_reachable(3)
    s.set_fit(PlusMazeFit(**fit.__dict__))
    win.pages[2].refresh()
    process_until(lambda: win.pages[2].editor.image() is not None)
    assert win.pages[2].next_button.isEnabled()
    win.advance(2)
    assert win.current == 3
    # 4 Check tracking
    assert not win.pages[3].next_button.isEnabled()
    s.set_check_done(True)
    assert win.pages[3].next_button.isEnabled()
    win.advance(3)
    assert win.current == RUN
    # 5 Run: a finished worker's track file is loaded and measured in the window's process
    assert not s.is_reachable(REVIEW)
    s.result(key).paths = {k: str(v) for k, v in paths.items()}
    s.set_tracks(key, load_tracks(paths["tracks"]))
    assert s.is_reachable(REVIEW) and not s.is_reachable(RESULTS)
    r = s.results[key]
    assert r.analysis.result.values["open_time"] == pytest.approx(analysis.result.values["open_time"], abs=0.05)
    win.advance(RUN)
    assert win.current == REVIEW
    # 6 Review: the player shows a frame; moving the start recomputes without re-tracking
    review = win.pages[REVIEW]
    process_until(lambda: review.view.image() is not None and review.start_view.image() is not None)
    tracks_before = r.tracks
    review.set_start(1.0)
    review.flush()
    assert r.analysis.result.window_s[0] == pytest.approx(1.0, abs=0.04)
    assert r.tracks is tracks_before
    review.seek_time(2.0)
    process_until(lambda: review.current == s.video(key).index.frame_at_time(2.0))
    review.jump_problem(1)  # works with or without doubtful frames
    win.advance(REVIEW)
    assert win.current == VALIDATE
    # 7 Validate: can be skipped knowingly
    validate = win.pages[VALIDATE]
    assert validate.next_button.text() == "Continue without checking"
    assert validate.status.text() == "0 of 1 video checked"
    process_until(lambda: validate.shown_frame is not None)
    assert not s.is_reachable(RESULTS)
    win.advance(VALIDATE)
    assert win.current == RESULTS
    # 8 Results
    results = win.pages[RESULTS]
    labels = [results.table.item(i, 0).text() for i in range(results.table.rowCount())]
    assert labels[0] == "Time in open arms" and len(labels) == len(r.analysis.result.definition.measures)
    assert "Seconds spent" in results.table.item(0, 1).toolTip()
    process_until(lambda: r.comparison is not None, timeout=60)
    # a missing value shows as an empty cell, never 0 or "nan"
    r.analysis.result.values["latency_open"] = math.nan
    results._show()
    row = labels.index("Latency to first open-arm entry")
    assert results.table.item(row, 1).text() == ""
    for i in range(results.table.rowCount()):
        assert results.table.item(i, 1).text().lower() not in ("nan", "inf")

    # every page can be shown again, in the dark theme too
    process_until(lambda: busy_tasks() == 0, timeout=60)
    win.set_appearance("dark")
    for step in range(len(STEPS)):
        assert win.go(step)
        assert win.grab().width() == 1280
    # changing the arena after a run makes the run stale: later steps lock again
    s.set_fit(PlusMazeFit(**{**fit.__dict__, "arm_width_px": fit.arm_width_px + 2}))
    assert not s.is_reachable(REVIEW) and win.current <= RUN
    process_until(lambda: busy_tasks() == 0, timeout=60)
    win.close()


def test_export_writes_tables_records_and_pictures(qapp, synth_maze, synth_tracks, tmp_path):
    from vole.app.page_results import export_all
    from vole.app.session import Session
    from vole.tracks import load_tracks
    from vole.video import build_index

    synth, fit, _ = synth_maze
    _, paths = synth_tracks
    s = Session()
    s.add_video(synth.video_path)
    key = str(synth.video_path)
    s.set_index(key, build_index(synth.video_path))
    s.set_fit(PlusMazeFit(**fit.__dict__))
    s.set_tracks(key, load_tracks(paths["tracks"]))
    written = export_all(s, tmp_path)
    names = {p.name for p in written}
    stem = synth.video_path.stem
    assert {"measures_long.csv", "measures_wide.csv", f"{stem}_frames.csv", f"{stem}_run.json",
            f"{stem}_path.png", f"{stem}_heatmap.png"} <= names
    import cv2

    img = cv2.imread(str(tmp_path / "videos" / stem / f"{stem}_heatmap.png"))
    assert (tmp_path / "READ ME.txt").exists() and (tmp_path / "measure_definitions.csv").exists()
    assert img.shape[:2] == (480, 640) and np.isfinite(img).all()


def test_a_file_that_is_not_a_video_gets_a_clear_message(qapp, tmp_path):
    from vole.app.page_videos import VideosPage
    from vole.app.session import Session

    bad = tmp_path / "notes.mp4"
    bad.write_bytes(b"not a video at all")
    s = Session()
    page = VideosPage(s)
    page.add_files([bad])
    process_until(lambda: not s.videos[0].loading, timeout=30)
    message = page.table.item(0, page.notes_col()).text()
    assert "could not be opened" in message and "video player" in message
    assert not s.is_complete(0) and not page.next_button.isEnabled()


def test_the_test_catalogue_groups_and_searches(qapp):
    from vole.app.assays import ASSAYS
    from vole.app.page_assay import AssayPage
    from vole.app.session import Session

    page = AssayPage(Session())
    page.show()
    assert set(page.assay_buttons) == set(ASSAYS)  # every test is offered once
    page.search.setText("swim")
    shown = [k for k, b in page.assay_buttons.items() if b.isVisible()]
    assert "forced_swim" in shown and "elevated_plus_maze" not in shown
    page.search.setText("nothing like this")
    assert page.no_match.isVisible()
    page.search.setText("")
    assert all(b.isVisible() for b in page.assay_buttons.values())
    page.assay_buttons["open_field"].click()
    assert page.about_title.text() == ASSAYS["open_field"].title and "centre" in page.measures_short.text().lower()
