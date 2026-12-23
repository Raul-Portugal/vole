"""The faults of the third review (docs/REVIEW-3.md) in the application: C1 to C6."""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import pytest

from vole.app.saved_session import SessionFileError, open_session, save_session
from vole.app.session import ARENA, ASSAY, Session
from vole.corrections import manual_tracks, set_point
from vole.tracks import load_tracks

from .conftest import process_until


def _study(synth_maze, synth_tracks, videos: list[Path], out: Path) -> Session:
    """A finished study of copies of the drawn plus-maze video (open arms up and down)."""
    from vole.video import build_index

    synth, fit, animal_cm = synth_maze
    _, paths = synth_tracks
    s = Session()
    s.animal_length_cm = animal_cm
    s.out_dir = out
    for v in videos:
        v.parent.mkdir(parents=True, exist_ok=True)
        if not v.exists():
            shutil.copy(synth.video_path, v)
        s.add_video(v)
        s.set_index(str(v), build_index(v))
    s.set_fit(type(fit)(**fit.__dict__))
    s.duration_min = 0.05
    s.confirm(ASSAY)
    s.confirm(ARENA)
    s.set_check_done()
    for v in videos:
        s.set_tracks(str(v), load_tracks(paths["tracks"]))
        s.results[str(v)].paths = {k: str(p) for k, p in paths.items()}
    return s


def _marks(s: Session, key: str, x: float):  # noqa: ANN202
    t = s.results[key].tracks
    return manual_tracks(t.time_s, {int(t.frame[10]): (x, 50.0), int(t.frame[20]): (x, 60.0)}, frame=t.frame,
                         scorer="test")


# ---------------------------------------------------------------------------- C1
def test_c1_two_videos_with_one_name_keep_their_own_rows_folders_and_marks(qapp, synth_maze, synth_tracks, tmp_path):
    from vole.app.page_results import export_all

    a, b = tmp_path / "day1" / "mouse1.mp4", tmp_path / "day2" / "mouse1.mp4"
    s = _study(synth_maze, synth_tracks, [a, b], tmp_path / "out")
    assert [v.name for v in s.videos] == ["day1/mouse1.mp4", "day2/mouse1.mp4"]
    s.add_correction(str(b), set_point(int(s.results[str(b)].tracks.frame[40]), 30.0, 40.0))
    s.set_manual_tracks(str(a), _marks(s, str(a), 100.0))
    s.set_manual_tracks(str(b), _marks(s, str(b), 200.0))
    export_all(s, tmp_path / "out")
    with open(tmp_path / "out" / "measures_wide.csv", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    assert [r[0] for r in rows[1:]] == ["day1/mouse1.mp4", "day2/mouse1.mp4"]
    folders = sorted(p.name for p in (tmp_path / "out" / "videos").iterdir())
    assert folders == ["day1_mouse1", "day2_mouse1"]
    assert not list((tmp_path / "out" / "videos" / "day1_mouse1").glob("*corrections.json"))
    assert list((tmp_path / "out" / "videos" / "day2_mouse1").glob("*corrections.json"))
    assert {r["animal"] for r in s.group_rows()[0]} == {"day1_mouse1", "day2_mouse1"}
    t = Session()
    open_session(t, save_session(s))
    marks = [t.results[str(v)].manual_tracks.point("body_centre") for v in (a, b)]
    assert [float(m[10, 0]) for m in marks] == [100.0, 200.0]


def test_c1_names_change_only_where_they_clash(qapp, tmp_path):
    s = Session()
    files = [tmp_path / p for p in ("d1/x/m.mp4", "d2/x/M.mp4", "d1/x/other.mp4", "d1/x/m.avi", "d1/x_m.mp4")]
    for f in files:
        s.add_video(f)
    assert [v.name for v in s.videos] == ["d1/x/m.mp4", "d2/x/M.mp4", "other.mp4", "m.avi", "x_m.mp4"]
    stems = [v.stem for v in s.videos]
    assert len({x.lower() for x in stems}) == 5 and stems[2] == "other" and stems[4] == "x_m"
    s.remove_video(str(files[1]))
    assert s.videos[0].name == "m.mp4"
    s.remove_video(str(files[3]))
    assert s.videos[0].stem == "m"


# ---------------------------------------------------------------------------- C2
def test_c2_looking_at_the_arena_step_changes_nothing(qapp, synth_maze, synth_tracks, tmp_path):
    from vole.app.window import MainWindow

    s = _study(synth_maze, synth_tracks, [tmp_path / "a.mp4"], tmp_path / "out")
    path = save_session(s)
    window = MainWindow()
    assert window.pages[0].open_saved(path) == []
    before = window.session.fit.to_dict()
    assert before["open_axis"] == "vertical" and before["arm_length_cm"] > 0
    assert window.go(ARENA)
    assert window.session.fit.to_dict() == before and len(window.session.done_results()) == 1
    window.close()


# ---------------------------------------------------------------------------- C3
def test_c3_opened_work_takes_nothing_from_the_work_before(qapp, synth_maze, synth_tracks, tmp_path):
    first = _study(synth_maze, synth_tracks, [tmp_path / "one.mp4"], tmp_path / "out1")
    second = _study(synth_maze, synth_tracks, [tmp_path / "two.mp4"], tmp_path / "out2")
    key = str(tmp_path / "two.mp4")
    truth, plain = dict(second.results[key].analysis.result.values), save_session(second)
    first.set_scale_line({"a": (0, 0), "b": (400, 0), "cm": 2.0})
    first.set_pose_model(None)
    first.behaviours.add_rule(first.behaviour_rules()[0].rule_id)
    first.all_bout_checks()["x"] = {"grooming": {"1.0": True}}
    first.group_comparison = object()
    first.not_opened["old"] = {"corrections": [1]}
    open_session(first, plain)
    assert first.scale_line is None and not first.behaviours.sources and not first.all_bout_checks()
    assert getattr(first, "group_comparison", None) is None and not first.not_opened
    assert first.results[key].analysis.result.values == pytest.approx(truth, nan_ok=True)
    state = json.loads(save_session(first).read_text(encoding="utf-8"))
    assert "scale_line" not in state and "behaviours" not in state


def test_c3_work_that_cannot_be_applied_leaves_the_file_and_an_empty_session(qapp, synth_maze, synth_tracks, tmp_path):
    s = _study(synth_maze, synth_tracks, [tmp_path / "one.mp4"], tmp_path / "out")
    path = save_session(s)
    state = json.loads(path.read_text(encoding="utf-8"))
    state["fit"]["format"] = "something else"
    path.write_text(json.dumps(state), encoding="utf-8")
    before = path.read_text(encoding="utf-8")
    t = Session()
    with pytest.raises(SessionFileError, match="left as it is"):
        open_session(t, path)
    assert not t.videos and not t.results and path.read_text(encoding="utf-8") == before


# ---------------------------------------------------------------------------- C4
@pytest.mark.parametrize("place", ["en_GB", "pt_PT", "de_CH"])
def test_c4_both_decimal_signs_are_read(qapp, place):
    from PySide6.QtCore import QLocale
    from PySide6.QtTest import QTest

    from vole.app.widgets import NumberBox

    for typed in ("37.5", "37,5"):
        box = NumberBox()
        box.setLocale(QLocale(place))
        box.setRange(0, 1000)
        box.setSuffix(" cm")
        box.setSpecialValueText("not set")
        box.lineEdit().clear()
        QTest.keyClicks(box.lineEdit(), typed)
        box.interpretText()
        assert box.value() == pytest.approx(37.5), (place, typed, box.text())
    box.lineEdit().clear()
    QTest.keyClicks(box.lineEdit(), "1.2.3")  # a second sign is not taken
    box.interpretText()
    assert box.value() < 2


def test_c4_no_page_uses_the_plain_box():
    app = Path(__file__).parents[2] / "src" / "vole" / "app"
    users = [p.name for p in app.glob("*.py") if "QDoubleSpinBox()" in p.read_text(encoding="utf-8")]
    assert users == []


# ---------------------------------------------------------------------------- C5
def test_c5_a_video_that_is_away_keeps_its_hand_work(qapp, synth_maze, synth_tracks, tmp_path):
    from vole.app.window import MainWindow

    a, b = tmp_path / "a.mp4", tmp_path / "b.mp4"
    s = _study(synth_maze, synth_tracks, [a, b], tmp_path / "out")
    s.add_correction(str(b), set_point(int(s.results[str(b)].tracks.frame[40]), 30.0, 40.0))
    s.set_manual_tracks(str(b), _marks(s, str(b), 200.0))
    path = save_session(s)
    saved = json.loads(path.read_text(encoding="utf-8"))["results"][str(b)]
    away = b.with_suffix(".away")
    b.rename(away)
    window = MainWindow()
    said = window.pages[0].open_saved(path)
    assert len(said) == 1 and "kept" in said[0] and "b.mp4" in said[0]
    window.session.add_correction(str(a), set_point(int(s.results[str(a)].tracks.frame[41]), 30.0, 40.0))
    window.close()  # saves
    assert json.loads(path.read_text(encoding="utf-8"))["results"][str(b)] == saved
    away.rename(b)
    t = Session()
    assert open_session(t, path) == []
    assert len(t.results[str(b)].corrections) == 1 and t.results[str(b)].manual_tracks is not None
    assert len(t.results[str(a)].corrections) == 1


def test_c5_hand_work_that_goes_out_of_the_session_is_kept_in_an_earlier_file(qapp, synth_maze, synth_tracks, tmp_path):
    a = tmp_path / "a.mp4"
    s = _study(synth_maze, synth_tracks, [a], tmp_path / "out")
    s.add_correction(str(a), set_point(int(s.results[str(a)].tracks.frame[40]), 30.0, 40.0))
    path = save_session(s)
    save_session(s)
    assert not list(path.parent.glob("vole_session_before_*"))  # nothing went: no copy
    s.set_tracking("light", 9.0)  # clears the results
    s.set_tracking("dark", 9.0)
    s.set_tracks(str(a), load_tracks(synth_tracks[1]["tracks"]))
    s.results[str(a)].paths = {k: str(p) for k, p in synth_tracks[1].items()}
    save_session(s)
    kept = list(path.parent.glob("vole_session_before_*"))
    assert len(kept) == 1
    t = Session()
    assert open_session(t, kept[0]) == [] and len(t.results[str(a)].corrections) == 1


def test_a_save_that_fails_is_said(qapp, synth_maze, synth_tracks, tmp_path, monkeypatch):
    from vole.app import saved_session
    from vole.app.window import MainWindow

    window = MainWindow(_study(synth_maze, synth_tracks, [tmp_path / "a.mp4"], tmp_path / "out"))
    whole = saved_session.save_session
    monkeypatch.setattr(saved_session, "save_session", lambda _s: (_ for _ in ()).throw(OSError("the disk is full")))
    assert not window.save_work() and not window.save_problem.isHidden()
    assert "the disk is full" in window.save_problem.text()
    monkeypatch.setattr(saved_session, "save_session", whole)
    assert window.save_work() and window.save_problem.isHidden()
    window.close()


# ---------------------------------------------------------------------------- C6
def test_c6_a_result_made_with_settings_changed_since_is_not_taken(qapp, synth_maze, synth_tracks, tmp_path):
    from vole.app.window import MainWindow

    class Runner:  # stands in for the workers: the test says when a video is done
        busy, paused, reused = False, False, 0

        def start(self, jobs, **_kw):  # noqa: ANN001, ANN003
            self.jobs = jobs

        def cancel(self): ...
        def shutdown(self): ...

    a, b = tmp_path / "a.mp4", tmp_path / "b.mp4"
    s = _study(synth_maze, synth_tracks, [a, b], tmp_path / "out")
    window = MainWindow(s)
    page = window.pages[4]
    page.runner.shutdown()
    page.runner = Runner()
    paths = {k: str(p) for k, p in synth_tracks[1].items()}
    page.start()
    page._done(str(a), paths)
    process_until(lambda: s.results[str(a)].analysis is not None)
    assert s.results[str(a)].status == "done"
    s.set_assay(0.04, s.entry_rule, 1.0)  # only the measures' own settings: the tracking still holds
    page._done(str(b), paths)
    process_until(lambda: s.results[str(b)].analysis is not None)
    page.start()
    fit = type(s.fit)(**s.fit.__dict__)
    fit.arm_length_cm *= 2
    s.set_fit(fit)
    page._progress(str(a), 0.5)
    page._done(str(a), paths)
    r = s.results[str(a)]
    assert r.status == "cancelled" and r.analysis is None and "changed while" in r.message
    assert str(a) in [v.key for v in s.unfinished_videos()]
    s.remove_video(str(b))
    page._done(str(b), paths)  # taken off the list meanwhile
    assert str(b) not in s.results
    window.close()
