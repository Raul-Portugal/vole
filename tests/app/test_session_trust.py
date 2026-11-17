"""The session's side of corrections, the two-minute check and scoring by hand (no windows)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from vole.app.session import CHECK_RANDOM_FRAMES, REVIEW, RUN, VALIDATE, Session
from vole.corrections import CorrectionError, interpolate, manual_tracks, not_visible, set_point
from vole.scoring import ManualScore, plus_maze_scheme
from vole.tracks import FrameState, load_tracks
from vole.validation import POSITION, RANDOM, Answer


@pytest.fixture
def session(qapp, synth_maze, synth_tracks):
    from vole.video import build_index

    synth, fit, animal_cm = synth_maze
    _, paths = synth_tracks
    s = Session()
    s.animal_length_cm = animal_cm
    s.add_video(synth.video_path)
    key = str(synth.video_path)
    s.set_index(key, build_index(synth.video_path))
    s.set_fit(type(fit)(**fit.__dict__))
    s.duration_min = 0.05  # a 3-second window in a 5-second video
    s.set_tracks(key, load_tracks(paths["tracks"]))
    return s, key


def test_corrections_recompute_the_measures_and_undo_and_redo_exactly(session):
    s, key = session
    r = s.results[key]
    raw = r.tracks
    before = dict(r.analysis.result.values)
    seen = []
    s.changed.connect(seen.append)
    f0, f1 = int(raw.frame[30]), int(raw.frame[60])
    s.add_correction(key, set_point(f0, 5.0, 5.0))
    s.add_correction(key, set_point(f1, 400.0, 5.0))
    s.add_correction(key, interpolate(f0, f1))
    assert "corrections" in seen and "measures" in seen
    assert r.tracks is raw and r.shown_tracks is not raw
    assert r.shown_tracks.state[45, 0] == FrameState.INTERPOLATED and raw.state[45, 0] != FrameState.INTERPOLATED
    changed = dict(r.analysis.result.values)
    assert changed["distance_total"] != before["distance_total"]
    assert r.analysis.record["quality"]["interpolated_frames"] == 29
    assert len(r.analysis.record["corrections"]) == 3

    assert s.undo_correction(key) and len(r.corrections) == 2 and len(r.undone) == 1
    assert s.redo_correction(key) and len(r.corrections) == 3
    assert r.analysis.result.values == pytest.approx(changed, nan_ok=True)
    s.clear_corrections(key)
    assert r.corrections == [] and len(r.undone) == 3
    assert r.analysis.result.values == pytest.approx(before, nan_ok=True)
    assert r.shown_tracks is raw
    assert not s.undo_correction(key)


def test_a_correction_that_cannot_be_applied_changes_nothing(session):
    s, key = session
    r = s.results[key]
    f = int(r.tracks.frame[40])
    s.add_correction(key, not_visible(f))
    with pytest.raises(CorrectionError):
        s.add_correction(key, interpolate(f - 5, f))  # one end has no position
    assert len(r.corrections) == 1


def test_the_check_shows_the_same_frames_each_time_and_measures_the_tracker_not_the_corrections(session, synth_maze):
    s, key = session
    synth, _, _ = synth_maze
    r = s.results[key]
    frames = s.check_frames(key)
    assert frames == s.check_frames(key)
    assert sum(f.reason == RANDOM for f in frames) == CHECK_RANDOM_FRAMES
    w0, w1 = r.analysis.result.window_s
    times = [float(r.tracks.time_s[np.searchsorted(r.tracks.frame, f.frame)]) for f in frames]
    assert min(times) >= w0 and max(times) < w1

    truth = synth.truth.point("body_centre")
    for f in frames:  # a person who clicks the true body centre
        row = int(np.searchsorted(synth.truth.frame, f.frame))
        s.set_answer(key, Answer(f.frame, f.reason, POSITION, float(truth[row, 0]), float(truth[row, 1])))
    # a wild correction on a checked frame must not change what the check says about the tracker
    s.add_correction(key, set_point(frames[0].frame, 1.0, 1.0))
    summary = s.finish_check(key)
    assert summary[RANDOM]["n_both"] == CHECK_RANDOM_FRAMES
    assert summary[RANDOM]["error_px"]["median"] < 3.0  # the tracker is within a few pixels of the truth
    assert r.analysis.record["validation"] is summary
    assert s.checked_videos() == 1
    json.dumps(r.analysis.record)

    s.restart_check(key)
    assert r.validation is None and r.answers == {} and r.analysis.record["validation"] is None
    again = s.check_frames(key)
    assert again != frames and len(again) == len(frames)  # a second check is made on fresh frames
    assert summary["sample"]["attempt"] == 1 and summary["sample"]["seed"] is not None


def test_validate_is_a_step_of_its_own(session):
    s, key = session
    for step in range(RUN):
        s.confirmed.add(step)
    s.check_done = True
    assert s.is_reachable(REVIEW) and not s.is_reachable(VALIDATE)
    s.confirm(REVIEW)
    assert s.is_reachable(VALIDATE) and not s.is_complete(VALIDATE)
    s.confirm(VALIDATE)
    assert s.is_complete(VALIDATE)


def test_scoring_and_tracking_by_hand_are_compared_with_the_software(session, synth_maze):
    s, key = session
    synth, _, _ = synth_maze
    r = s.results[key]
    w0, w1 = r.analysis.result.window_s
    score = ManualScore(plus_maze_scheme(), scorer="test")
    score.press("closed", w0)
    s.set_manual_score(key, score.to_layer(w1))
    c = r.score_comparison
    assert c["window_s"] == [pytest.approx(w0), pytest.approx(w1)]
    total = sum(v["manual_s"] for v in c["labels"].values())
    assert total == pytest.approx(w1 - w0, abs=0.05)
    assert 0.0 <= c["agreement_share"] <= 1.0

    truth = synth.truth.point("body_centre")
    clicks = {int(synth.truth.frame[i]): (float(truth[i, 0]) + 3.0, float(truth[i, 1])) for i in range(0, 150, 15)}
    s.set_manual_tracks(key, manual_tracks(r.tracks.time_s, clicks, frame=r.tracks.frame, scorer="test"))
    t = r.track_comparison
    assert t["n_marks"] == 10 and t["n_compared"] + t["n_tracker_missing"] == 10
    assert 0.5 < t["median_px"] < 8.0  # three pixels of deliberate offset plus the tracker's own error
    # moving the start keeps both and compares them again over the new window
    s.set_start(key, w0 + 0.5)
    assert r.score_comparison["window_s"][0] == pytest.approx(w0 + 0.5, abs=0.04)
    s.set_manual_score(key, None)
    assert r.manual_score is None and r.score_comparison is None


def test_export_includes_corrections_check_scoring_and_methods(session, tmp_path):
    from vole.app.page_results import export_all

    s, key = session
    r = s.results[key]
    f0 = int(r.tracks.frame[30])
    s.add_correction(key, set_point(f0, 5.0, 5.0))
    for f in s.check_frames(key)[:5]:
        s.set_answer(key, Answer(f.frame, f.reason, POSITION, 100.0, 100.0))
    s.finish_check(key)
    score = ManualScore(plus_maze_scheme())
    score.press("open", r.analysis.result.window_s[0])
    s.set_manual_score(key, score.to_layer(r.analysis.result.window_s[1]))
    written = {p.name: p for p in export_all(s, tmp_path)}
    stem = r.analysis.video.stem
    for name in ("methods.txt", f"{stem}_corrections.json", f"{stem}_tracks_corrected.h5",
                 f"{stem}_check.json", f"{stem}_scored_by_hand.json", f"{stem}_frames.csv", f"{stem}_run.json"):
        assert name in written, name
    methods = written["methods.txt"].read_text(encoding="utf-8")
    assert "corrected by hand in 1 of 1 video " in methods and "checked in 1 of 1 video " in methods
    frames_csv = written[f"{stem}_frames.csv"].read_text(encoding="utf-8-sig").splitlines()
    assert frames_csv[31].split(",")[2] == "corrected"
    assert load_tracks(written[f"{stem}_tracks_corrected.h5"]).state[30, 0] == FrameState.CORRECTED
    record = json.loads(written[f"{stem}_run.json"].read_text(encoding="utf-8"))
    assert record["validation"]["random"]["n_both"] == 5 and len(record["corrections"]) == 1
    # the hand scoring is exported for use elsewhere: its visits, its measures, and per frame
    header = frames_csv[0].split(",")
    assert header[-2:] == ["zone_compared", "zone_by_hand"] or "zone_by_hand" in header
    hand_col = header.index("zone_by_hand")
    w0, w1 = r.analysis.result.window_s
    inside = [line.split(",") for line in frames_csv[1:] if w0 <= float(line.split(",")[1]) < w1 - 0.05]
    assert inside and all(cells[hand_col] == "open" for cells in inside)
    visits = written[f"{stem}_scored_by_hand.csv"].read_text(encoding="utf-8-sig").splitlines()
    assert visits[0] == "start_s,stop_s,duration_s,zone,scorer" and visits[1].split(",")[3] == "open"
    measures = written["scored_by_hand_measures.csv"].read_text(encoding="utf-8-sig").splitlines()
    rows = {line.split(",")[1]: line.split(",") for line in measures[1:]}
    assert set(rows) == {"open", "closed", "centre"}
    cols = measures[0].split(",")
    assert float(rows["open"][cols.index("hand_share_pct")]) == pytest.approx(100.0)
    assert float(rows["closed"][cols.index("hand_s")]) == 0.0


def test_check_frames_follow_a_moved_start_until_the_first_answer(session):
    s, key = session
    r = s.results[key]
    first = s.check_frames(key)
    w0 = r.analysis.result.window_s[0]
    s.set_start(key, w0 + 1.0)
    moved = s.check_frames(key)
    assert moved != first
    times = [float(r.tracks.time_s[np.searchsorted(r.tracks.frame, f.frame)]) for f in moved]
    assert min(times) >= r.analysis.result.window_s[0]
    s.set_answer(key, Answer(moved[0].frame, moved[0].reason, POSITION, 1.0, 1.0))
    s.set_start(key, w0)
    assert s.check_frames(key) == moved  # answers exist: the frames stay
    s.restart_check(key)
    fresh = s.check_frames(key)  # chosen again for the window as it is now, and not the same ones
    assert fresh != first and fresh != moved
    assert min(float(r.tracks.time_s[np.searchsorted(r.tracks.frame, f.frame)]) for f in fresh) >= w0


def test_finishing_a_check_does_not_recompute_the_measures(session):
    s, key = session
    r = s.results[key]
    f = s.check_frames(key)[0]
    s.set_answer(key, Answer(f.frame, f.reason, POSITION, 1.0, 1.0))
    analysis = r.analysis
    seen = []
    s.changed.connect(seen.append)
    s.finish_check(key)
    assert r.analysis is analysis and "measures" not in seen and "validation" in seen
    assert r.analysis.record["validation"] is r.validation


def test_the_validate_page_shows_a_hand_scoring_against_the_software(session):
    from vole.app.page_results import ResultsPage
    from vole.app.page_validate import ValidatePage

    s, key = session
    r = s.results[key]
    page = ValidatePage(s)
    results = ResultsPage(s)
    try:
        page.refresh()
        assert page.score_button.text() == "Score this video by hand" and page.score_words.isHidden()
        w0, w1 = r.analysis.result.window_s
        score = ManualScore(plus_maze_scheme(), scorer="test")
        score.press("closed", w0 + 0.5)  # starts late and stops early: only that stretch is compared
        page.set_score(score.to_layer(w1 - 0.5))
        assert r.score_comparison["window_s"] == [pytest.approx(w0 + 0.5), pytest.approx(w1 - 0.5)]
        text = page.score_words.text()
        assert not page.score_words.isHidden() and "agreed on where the animal was" in text
        assert "Closed arms: you 2.0 s" in text and "nan" not in text
        assert page.score_button.text() == "Score this video again"
        results.refresh()
        assert "Your own scoring." in results.score_line.text() and not results.score_line.isHidden()
        page.score_forget_button.click()
        assert r.manual_score is None and page.score_words.isHidden()
    finally:
        page.shutdown()


def test_one_correction_can_be_taken_back_from_the_middle_of_the_list(session):
    s, key = session
    r = s.results[key]
    before = dict(r.analysis.result.values)
    f0, f1, f2 = (int(r.tracks.frame[i]) for i in (30, 60, 70))
    s.add_correction(key, not_visible(f0))
    s.add_correction(key, set_point(f0, 5.0, 5.0))
    s.add_correction(key, set_point(f2, 300.0, 5.0))
    s.add_correction(key, interpolate(f0, f1))
    lines = s.correction_lines(key)
    assert len(lines) == 4 and lines[1].startswith(f"Frame {f0} (") and "placed by hand" in lines[1]
    with_all = dict(r.analysis.result.values)
    with pytest.raises(CorrectionError, match="later correction depends"):
        s.remove_correction(key, 1)  # the straight line needs the point placed on its first frame
    assert len(r.corrections) == 4 and r.analysis.result.values == pytest.approx(with_all, nan_ok=True)
    s.remove_correction(key, 2)  # nothing depends on this one
    assert [c.frame for c in r.corrections] == [f0, f0, f0] and len(r.undone) == 1
    assert s.redo_correction(key) and r.corrections[-1].frame == f2
    assert r.analysis.result.values == pytest.approx(with_all, nan_ok=True)
    s.remove_correction(key, 99)  # no such correction: nothing happens
    s.clear_corrections(key)
    assert r.analysis.result.values == pytest.approx(before, nan_ok=True)


def test_agreement_across_videos_is_none_until_a_video_is_scored(session):
    s, key = session
    assert s.score_agreement() is None
    r = s.results[key]
    t0, t1 = r.analysis.result.window_s
    score = ManualScore(plus_maze_scheme())
    score.press("closed", t0)
    s.set_manual_score(key, score.to_layer(t1))
    a = s.score_agreement()
    assert a is not None and a["n_videos"] == 1
