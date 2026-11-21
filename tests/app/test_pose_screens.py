"""Pose mode screens: the DeepLabCut/SLEAP import dialog, the pose model line on the Run step, and the
labelling window (clicks to exact pixels, stored through the session; training in a worker process)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest

from vole.app.label_frames import LabelFramesDialog, count_words
from vole.app.page_run import RunPage
from vole.app.pose_dialogs import PointsFileDialog, model_words
from vole.app.session import Session
from vole.pose.labelling import Proposal

from .conftest import process_until

REPO = Path(__file__).resolve().parents[2]
GENERAL_MODEL = REPO / "eval" / "out" / "pose_general" / "general_2lab.onnx"


def _session(video: Path, out: Path) -> tuple[Session, str]:
    from vole.video import build_index

    s = Session()
    s.out_dir = out
    s.add_video(video)
    s.set_index(str(video), build_index(video))
    s.set_assay_choice("open_field")
    return s, str(video)


def _write_csv(path: Path, n: int, centre_name: str = "centre") -> None:
    lines = ["scorer,s,s,s,s,s,s", f"bodyparts,nose,nose,nose,{centre_name},{centre_name},{centre_name}",
             "coords,x,y,likelihood,x,y,likelihood"]
    lines += [f"{i},{50 + i},60,0.99,{40 + i},60,0.99" for i in range(n)]
    path.write_text("\n".join(lines) + "\n")


def test_points_dialog_choices_reach_the_session(qapp, numbered_video, tmp_path) -> None:  # noqa: ANN001
    s, key = _session(numbered_video[0], tmp_path)
    csv = tmp_path / "v.csv"
    _write_csv(csv, 50, centre_name="centre")
    d = PointsFileDialog(s, key)
    assert not d.apply_button.isEnabled()
    assert d.load_file(csv)
    assert "nose, centre" in d.found.text() and "DeepLabCut" in d.found.text()
    # "centre" is never taken for the body centre by itself (Sturman's files: the arena's centre)
    assert d.combos["body_centre"].currentData() == "" and not d.apply_button.isEnabled()
    assert d.combos["nose"].currentData() == "nose"
    d.combos["body_centre"].setCurrentIndex(d.combos["body_centre"].findData("centre"))
    d.min_score.setValue(0.5)
    d.offset.setValue(2)
    assert d.apply_button.isEnabled() and not d.suggest_button.isEnabled()  # not tracked yet
    assert d.apply()
    e = s.video(key)
    assert e.points_file == str(csv.resolve())
    assert e.points_options == {"mapping": {"body_centre": "centre", "nose": "nose"}, "min_score": 0.5,
                                "frame_offset": 2}
    # opened again: the earlier choices are shown
    again = PointsFileDialog(s, key)
    assert again.combos["body_centre"].currentData() == "centre" and again.offset.value() == 2


def test_points_dialog_refuses_files_in_words(qapp, numbered_video, tmp_path) -> None:  # noqa: ANN001
    s, key = _session(numbered_video[0], tmp_path)
    d = PointsFileDialog(s, key)
    slp = tmp_path / "p.slp"
    slp.write_bytes(b"x")
    assert not d.load_file(slp)
    assert d.problem.isVisibleTo(d) and "Export Analysis HDF5" in d.problem.text()
    assert not d.apply_button.isEnabled()
    h5 = tmp_path / "junk.h5"
    h5.write_bytes(b"not hdf5")
    assert not d.load_file(h5)
    assert "junk.h5" in d.problem.text()
    txt = tmp_path / "junk.csv"
    txt.write_text("a,b\n1,2\n")
    assert not d.load_file(txt) and d.problem.text()
    assert s.video(key).points_file == ""


def test_run_page_rows_and_model_line(qapp, numbered_video, tmp_path) -> None:  # noqa: ANN001
    s, key = _session(numbered_video[0], tmp_path)
    page = RunPage(s)
    page.refresh()
    assert "Vole's own tracking" in page.pose_words.text()
    assert page.choice_buttons["outline"].isChecked()
    assert "recommended" in page.choice_buttons[page.recommended()].text()
    assert page.recommended() == ("general" if s.explores() and page.choice_rows["general"].isVisibleTo(page) else "outline")
    csv = tmp_path / "v.csv"
    _write_csv(csv, 50, centre_name="bodycentre")
    s.set_points_file(key, csv, {"frame_offset": -1})
    _button, source, words, _track = page.point_rows[key]
    assert source.isVisibleTo(page) and words.text() == (
        "Points from v.csv instead of Vole's tracking (offset -1 frame).")
    page.use_tracking(key)
    assert s.video(key).points_file == "" and not source.isVisibleTo(page)
    bad = tmp_path / "x.onnx"
    bad.write_bytes(b"not a model")
    assert not page.set_model(bad)
    assert page.pose_problem.isVisibleTo(page) and "cannot be used as a pose model" in page.pose_problem.text()


def test_model_words() -> None:
    card = {"skeleton": {"points": list("abcdefgh")}, "trained": {"frames": 120, "steps": 2000, "steps_planned": 2000},
            "held_out_error": {"all": {"n": 40, "mean_px": 3.42, "mean_pct_length": 1.93}}}
    assert model_words(card) == ("8 points, trained on 120 frames, error on labelled frames kept aside from training: 3.4 px "
                                 "(1.9% of the animal's length).")
    card["trained"]["steps"] = 700
    card["held_out_error"] = {}
    assert model_words(card) == ("8 points, trained on 120 frames (stopped after 700 of 2000 steps), its error "
                                 "was not measured (too few frames were kept aside to test it).")


@pytest.mark.skipif(not GENERAL_MODEL.exists(), reason="no general pose model")
def test_run_page_with_a_real_model(qapp, numbered_video, tmp_path) -> None:  # noqa: ANN001
    s, _key = _session(numbered_video[0], tmp_path)
    page = RunPage(s)
    page.refresh()
    assert page.set_model(GENERAL_MODEL)
    assert "5 points, trained on" in page.pose_words.text()
    assert page.choice_buttons["own"].isChecked() or page.choice_buttons["general"].isChecked()
    page.set_choice("outline")
    assert s.pose_model == "" and "Vole's own tracking" in page.pose_words.text()
    assert page.choice_buttons["outline"].isChecked()


def _label_window(s: Session, key: str, frames: list[int]) -> LabelFramesDialog:
    d = LabelFramesDialog(s, proposals=[Proposal(key, f) for f in frames])
    d.zoom_box.setChecked(False)
    d.show()
    d.view.setFixedSize(320, 240)  # the 160 x 120 video at exactly twice its size
    process_until(d.ready, 30)
    process_until(lambda: d.view.size().width() == 320, 5)
    return d


def test_label_clicks_are_exact_pixels_and_stored(qapp, numbered_video, tmp_path) -> None:  # noqa: ANN001
    s, key = _session(numbered_video[0], tmp_path)
    s.start_labels("mouse_4")  # nose, left ear, right ear, tail base
    d = _label_window(s, key, [5, 9])
    try:
        assert d.view.to_picture(QPoint(61, 81).toPointF()) == (30.5, 40.5)
        QTest.mouseClick(d.view, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(61, 81))
        assert d.current == 1
        QTest.mouseClick(d.view, Qt.MouseButton.RightButton, Qt.KeyboardModifier.NoModifier, QPoint(10, 10))
        QTest.mouseClick(d.view, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(100, 60))
        stored = s.labelled_frame(key, 5).xy
        assert stored[0].tolist() == [30.5, 40.5]
        assert np.isnan(stored[1]).all()  # not visible
        assert stored[2].tolist() == [50.0, 30.0] and np.isnan(stored[3]).all()  # not done yet
        assert d.count.text() == count_words(1)
        # drag the nose
        QTest.mousePress(d.view, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(61, 81))
        QTest.mouseMove(d.view, QPoint(70, 90))
        QTest.mouseRelease(d.view, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(81, 101))
        assert s.labelled_frame(key, 5).xy[0].tolist() == [40.5, 50.5]
        assert s.labelled_frame(key, 5).xy[2].tolist() == [50.0, 30.0]
        # next frame, back again: the labels are shown
        d.go(1)
        process_until(d.ready, 30)
        assert d.state == [""] * 4 and d.current == 0
        d.go(-1)
        process_until(d.ready, 30)
        assert d.state[:3] == ["placed", "hidden", "placed"]
        d.clear_frame()
        assert s.labelled_frame(key, 5) is None
    finally:
        d.shutdown()
        d.close()


def test_guesses_are_kept_only_when_accepted(qapp, numbered_video, tmp_path) -> None:  # noqa: ANN001
    s, key = _session(numbered_video[0], tmp_path)
    s.start_labels("mouse_4")
    guess = np.array([[20, 20], [30, 25], [30, 15], [60, 20]], np.float32)
    d = LabelFramesDialog(s, proposals=[Proposal(key, 3, guess, 0.2), Proposal(key, 7)])
    d.show()
    try:
        process_until(d.ready, 30)
        assert d.state == ["guess"] * 4 and s.labelled_frame(key, 3) is None
        assert d.guess_button.isVisibleTo(d)
        d.accept_guesses()
        assert s.labelled_frame(key, 3).xy.tolist() == guess.tolist() and d.pos == 1
    finally:
        d.shutdown()
        d.close()


def test_proposals_on_opening(qapp, numbered_video, tmp_path) -> None:  # noqa: ANN001
    s, _key = _session(numbered_video[0], tmp_path)
    d = LabelFramesDialog(s)
    try:
        assert s.labels is not None and s.labels.skeleton.name == "mouse_5"
        process_until(lambda: len(d.frames) > 0, 60)
        process_until(d.ready, 30)
        assert "different from each other" in d.status.text()
        assert not d.train_button.isEnabled()
    finally:
        d.shutdown()
        d.close()


def test_train_in_a_worker_and_use_the_model(qapp, numbered_video, tmp_path) -> None:  # noqa: ANN001
    pytest.importorskip("torch")
    pytest.importorskip("onnx")
    s, key = _session(numbered_video[0], tmp_path)
    s.start_labels("mouse_4")
    d = LabelFramesDialog(s, proposals=[Proposal(key, 0)])
    try:
        assert not d.train()
        assert "label at least 20" in d.train_words.text()
        rng = np.random.default_rng(0)
        for f in range(20):
            c = rng.uniform(50, 110, 2)
            s.set_frame_label(key, f, np.array([c + [20, 0], c + [10, -6], c + [10, 6], c - [20, 0]]))
        d._refresh()
        assert d.train_button.isEnabled()
        d.steps_combo.addItem("2 steps", 2)
        d.steps_combo.setCurrentIndex(d.steps_combo.count() - 1)
        assert d.train()
        assert d.trainer.busy and not d.train_button.isEnabled()
        process_until(lambda: not d.trainer.busy, 240)
        assert d.trained is not None, d.train_words.text()
        assert d.use_button.isVisibleTo(d) and "The model is trained" in d.train_words.text()
        assert d.use_model()
        assert s.pose_model == str(Path(d.trained[0]).resolve()) and s.job_points(key)["pose_model"]
    finally:
        d.shutdown()
        d.close()


def test_points_dialog_suggests_the_offset(qapp, numbered_video, tmp_path) -> None:  # noqa: ANN001
    from vole.app.session import VideoResult
    from vole.pose.importers import read_pose_file, table_to_tracks

    s, key = _session(numbered_video[0], tmp_path)
    csv = tmp_path / "v.csv"
    _write_csv(csv, 60, centre_name="bodycentre")
    # stands in for the fast tracker: the file's own body centre, 3 frames later
    tracker = table_to_tracks(read_pose_file(csv), s.video(key).index.time_s, frame_offset=3)
    tracker.attrs["tracker"] = "classical"
    s.results[key] = VideoResult(tracks=tracker, status="done")
    d = PointsFileDialog(s, key)
    assert d.load_file(csv) and d.suggest_button.isEnabled()
    d.suggest()
    assert d.offset.value() == 3 and d.offset_words.text().startswith("Suggested offset +3")
