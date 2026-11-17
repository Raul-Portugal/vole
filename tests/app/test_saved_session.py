"""Saving the session to the results folder and opening it again (no windows)."""

from __future__ import annotations

import json

import pytest

from vole.app.saved_session import SessionFileError, open_session, save_session, session_path
from vole.app.session import Session
from vole.corrections import manual_tracks, set_point
from vole.scoring import ManualScore, plus_maze_scheme
from vole.tracks import load_tracks
from vole.validation import POSITION, Answer


@pytest.fixture
def worked_session(qapp, synth_maze, synth_tracks, tmp_path):
    """A finished video with everything a user can add: a correction, a moved start, the check,
    scoring by hand and positions marked by hand."""
    from vole.video import build_index

    synth, fit, animal_cm = synth_maze
    _, paths = synth_tracks
    s = Session()
    s.animal_length_cm = animal_cm
    s.out_dir = tmp_path / "results"
    s.add_video(synth.video_path)
    key = str(synth.video_path)
    s.set_index(key, build_index(synth.video_path))
    s.set_fit(type(fit)(**fit.__dict__))
    s.duration_min = 0.05
    s.set_tracks(key, load_tracks(paths["tracks"]))
    r = s.results[key]
    r.paths = {k: str(v) for k, v in paths.items()}
    s.set_start(key, r.analysis.result.window_s[0] + 0.2)
    s.add_correction(key, set_point(int(r.tracks.frame[40]), 30.0, 40.0))
    for f in s.check_frames(key)[:5]:
        s.set_answer(key, Answer(f.frame, f.reason, POSITION, 100.0, 120.0))
    s.finish_check(key)
    w0, w1 = r.analysis.result.window_s
    score = ManualScore(plus_maze_scheme(), scorer="test")
    score.press("closed", w0)
    s.set_manual_score(key, score.to_layer(w1))
    truth = synth.truth.point("body_centre")
    clicks = {int(synth.truth.frame[i]): (float(truth[i, 0]), float(truth[i, 1])) for i in range(0, 150, 15)}
    s.set_manual_tracks(key, manual_tracks(r.tracks.time_s, clicks, frame=r.tracks.frame, scorer="test"))
    s.confirm(1)
    return s, key


def test_a_saved_session_opens_with_everything_the_user_did(qapp, worked_session):
    s, key = worked_session
    s.video(key).paired_side = "left"  # a place-preference setting, kept whatever the test
    path = save_session(s)
    assert path == session_path(s) and path.exists()
    json.loads(path.read_text(encoding="utf-8"))  # strict JSON (no NaN)

    t = Session()
    problems = open_session(t, path)
    assert problems == []
    a, b = s.results[key], t.results[key]
    assert t.assay_id == s.assay_id and t.duration_min == s.duration_min and t.fit.to_dict() == s.fit.to_dict()
    assert b.start_s == pytest.approx(a.start_s)
    assert [c.to_dict() for c in b.corrections] == [c.to_dict() for c in a.corrections]
    assert b.analysis.result.values == pytest.approx(a.analysis.result.values, nan_ok=True)
    assert b.check_frames == a.check_frames and b.answers == a.answers
    assert b.validation == a.validation
    same = lambda x, y: json.dumps(x, sort_keys=True, default=str) == json.dumps(y, sort_keys=True, default=str)  # noqa: E731
    assert b.score_comparison and same(b.score_comparison, a.score_comparison)
    assert b.track_comparison and same(b.track_comparison, a.track_comparison)
    assert t.confirmed == s.confirmed
    assert t.video(key).paired_side == "left"
    # what the tracker found is read from its own file, never rewritten
    assert (b.tracks.position == a.tracks.position).sum() == (a.tracks.position == a.tracks.position).sum()


def test_a_moved_track_file_is_reported_and_the_rest_opens(qapp, worked_session, tmp_path):
    s, key = worked_session
    path = save_session(s)
    state = json.loads(path.read_text(encoding="utf-8"))
    state["results"][key]["paths"]["tracks"] = str(tmp_path / "gone.h5")
    path.write_text(json.dumps(state), encoding="utf-8")
    t = Session()
    problems = open_session(t, path)
    assert len(problems) == 1 and "run this video again" in problems[0]
    assert key not in t.results or t.results[key].status != "done"
    assert t.fit is not None and len(t.videos) == 1


def test_a_file_that_is_not_a_session_is_refused_in_plain_words(qapp, tmp_path):
    bad = tmp_path / "x.json"
    bad.write_text('{"format": "something-else"}', encoding="utf-8")
    with pytest.raises(SessionFileError, match="not a saved Vole session"):
        open_session(Session(), bad)
    bad.write_text("not json", encoding="utf-8")
    with pytest.raises(SessionFileError, match="could not be read"):
        open_session(Session(), bad)


def test_the_window_saves_the_work_and_the_videos_step_opens_it(qapp, worked_session):
    from vole.app.window import MainWindow

    s, key = worked_session
    window = MainWindow(s)
    window.save_work()
    path = s.out_dir / "vole_session.json"
    assert path.exists()
    window.close()
    fresh = MainWindow()
    page = fresh.pages[0]
    assert page.open_saved(path) == []
    assert fresh.session.results[key].validation == s.results[key].validation
    assert "Opened the work saved" in page.status.text()
    fresh.close()


def test_work_saved_under_the_old_y_maze_default_says_it_keeps_its_rule(qapp, worked_session):
    s, key = worked_session
    path = save_session(s)
    state = json.loads(path.read_text(encoding="utf-8"))
    state.update(format_version=1, assay_id="y_maze_alternation", entry_rule="depth", fit=None, results={})
    path.write_text(json.dumps(state), encoding="utf-8")
    t = Session()
    problems = open_session(t, path)
    assert t.entry_rule == "depth" and any("85% of the body" in p for p in problems)
