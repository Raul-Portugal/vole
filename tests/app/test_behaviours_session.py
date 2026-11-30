"""The session's side of behaviours (no windows): sources, scoring by hand, training, finding them
on every video, corrections, export and saving."""

from __future__ import annotations

import csv
import shutil

import numpy as np
import pytest

from vole.app.saved_session import open_session, save_session
from vole.app.session import Session
from vole.corrections import not_visible
from vole.tracks import IntervalLayer, load_tracks


@pytest.fixture
def two_videos(qapp, synth_maze, synth_tracks, tmp_path):
    """The drawn plus maze twice (a copy under another name), both analysed, results in tmp_path."""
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
    s.duration_min = 0.08  # the whole 5-second video
    for k in keys:
        s.set_tracks(k, load_tracks(paths["tracks"]))
        s.results[k].paths = {name: str(v) for name, v in paths.items()}
    return s, keys


def _layer(bouts, label):
    return IntervalLayer("manual", "manual:test", np.array([a for a, _ in bouts]), np.array([b for _, b in bouts]),
                         [label] * len(bouts), [""] * len(bouts))


def test_rules_training_results_and_honest_comparison(two_videos):
    s, keys = two_videos
    assert s.behaviours_problem() is None
    assert "head_dip" in {r.rule_id for r in s.behaviour_rules()}
    seen = []
    s.changed.connect(seen.append)
    s.add_behaviour_rule("head_dip")
    s.add_behaviour_to_train("sniffing", "n")
    assert "behaviours" in seen
    scheme = s.behaviour_scheme()
    assert not scheme.exclusive and [b.key for b in scheme.behaviours] == ["H", "N"]
    assert "Not trained yet" in s.behaviour_words("sniffing")
    assert "Checked:" in s.behaviour_words("head dip")

    w0, w1 = s.behaviour_window(keys[0])
    for k in keys:
        s.set_behaviour_score(k, _layer([(w0 + 0.5, w0 + 1.5), (w0 + 2.5, w0 + 3.0)], "sniffing"), w1)
    assert s.behaviour_training_problem("sniffing") is None
    words = s.train_behaviour("sniffing")
    assert "kappa" in words
    s.behaviour_trained("sniffing")
    for k in keys:
        res = s.behaviour_result(k)
        assert set(res) == {"head dip", "sniffing"} and "measures" in res["sniffing"]
        strips = s.behaviour_strips(k)
        assert strips["sniffing"]["person"] and strips["sniffing"]["stretch"][0] == pytest.approx(w0)
    assert "learned from this video" in s.behaviour_comparison_words(keys[0], "sniffing")
    assert s.behaviour_standing("head dip") == "agrees"
    assert any("gradient-boosted" in m for m in s.behaviour_methods())

    s.out_dir.mkdir(parents=True, exist_ok=True)
    files = s.write_behaviour_files(s.out_dir)
    rows = list(csv.DictReader(files[0].open(encoding="utf-8")))
    assert len(rows) == 4 and {r["behaviour"] for r in rows} == {"head dip", "sniffing"}
    assert files[1].name == "behaviour_bouts.csv"
    import json

    record = json.loads((s.out_dir / "behaviours_run_record.json").read_text(encoding="utf-8"))
    kinds = {b["behaviour"]: b for b in record["behaviours"]}
    assert kinds["sniffing"]["fingerprint"] and kinds["head dip"]["rule_id"] == "head_dip"
    assert record["version"] and len(record["subjects"]) == 2 and record["subjects"][0]["window_s"]


def test_a_correction_finds_the_behaviours_again(two_videos):
    s, keys = two_videos
    s.add_behaviour_rule("grooming")
    s.detect_behaviours()
    before = s.behaviour_result(keys[0])["grooming"]["known_share"]
    t = s.results[keys[0]].tracks
    s.add_correction(keys[0], not_visible(int(t.frame[10]), int(t.frame[100])))
    after = s.behaviour_result(keys[0])["grooming"]["known_share"]
    assert after < before


def test_behaviours_are_saved_and_opened_again(two_videos):
    s, keys = two_videos
    s.add_behaviour_to_train("sniffing", "n")
    w0, w1 = s.behaviour_window(keys[0])
    for k in keys:
        s.set_behaviour_score(k, _layer([(w0 + 0.5, w0 + 1.5)], "sniffing"), w1)
    s.train_behaviour("sniffing")
    path = save_session(s)
    assert (path.parent / "classifiers" / "sniffing.vole-classifier.json").exists()
    t = Session()
    problems = open_session(t, path)
    assert problems == []
    assert t.behaviours.behaviours() == ["sniffing"] and "sniffing" in t.behaviours.classifiers
    assert t.behaviour_scored_videos("sniffing") == keys


def test_scoring_continues_where_it_stopped(two_videos):
    s, keys = two_videos
    s.add_behaviour_to_train("sniffing", "n")
    w0, w1 = s.behaviour_window(keys[0])
    assert s.behaviour_scoring_start(keys[0], w0 + 2.0) == pytest.approx(w0 + 2.0)  # not scored: where asked
    s.set_behaviour_score(keys[0], _layer([(w0 + 0.5, w0 + 1.0)], "sniffing"), w0 + 2.0)
    assert s.behaviour_scored_stretch(keys[0]) == pytest.approx((w0, w0 + 2.0))
    start = s.behaviour_scoring_start(keys[0], w0 + 3.5)  # scored: continue from where it stopped
    assert start == pytest.approx(w0 + 2.0)
    s.continue_behaviour_score(keys[0], _layer([(w0 + 1.0, w0 + 2.5), (w0 + 3.0, w0 + 3.5)], "sniffing"),
                               start, w0 + 4.0)
    sc = s.behaviours.scorings[keys[0]]["sniffing"]
    assert sc.stretch == pytest.approx((w0, w0 + 4.0))
    assert np.allclose(sc.bouts, [(w0 + 0.5, w0 + 1.0), (w0 + 2.0, w0 + 2.5), (w0 + 3.0, w0 + 3.5)])
    s.continue_behaviour_score(keys[1], _layer([], "sniffing"), w0 + 1.0, w0 + 3.0)  # a fresh video: its own stretch
    assert s.behaviour_scored_stretch(keys[1]) == pytest.approx((w0 + 1.0, w0 + 3.0))


def test_not_offered_where_it_does_not_apply(qapp):
    s = Session()
    assert "Run the analysis first" in s.behaviours_problem()


def test_only_the_behaviours_watched_for_are_scored(two_videos):
    s, keys = two_videos
    s.add_behaviour_rule("head_dip")
    s.add_behaviour_to_train("sniffing", "n")
    assert [b.label for b in s.behaviour_scheme(["sniffing"]).behaviours] == ["sniffing"]
    w0, w1 = s.behaviour_window(keys[0])
    s.set_behaviour_score(keys[0], _layer([(w0 + 0.5, w0 + 1.0)], "sniffing"), w1, ["sniffing"])
    assert s.behaviour_scored_videos("sniffing") == [keys[0]]
    assert s.behaviour_scored_videos("head dip") == []  # not watched for: not counted as absent
    with pytest.raises(ValueError, match="no behaviour called"):
        s.set_behaviour_score(keys[0], _layer([], "x"), w1, ["grooming"])
    # continuing a scoring of head dips only starts where head dips were last scored: the window's start
    assert s.behaviour_scoring_start(keys[0], w0 + 2.0, ["head dip"]) == pytest.approx(w0 + 2.0)


def test_pose_hint_only_without_pose_points(two_videos):
    s, keys = two_videos
    assert "pose model" in s.behaviour_pose_hint()  # the drawn videos were tracked without one


def test_discovery_over_the_study_and_its_groups(two_videos):
    s, keys = two_videos
    assert "Exploratory" in s.discovery_words()
    s.run_discovery(n_patterns=3, n_runs=2)
    assert "3 patterns over 2 recordings" in s.discovery_words()
    assert len(s.discovery_table()) == 3
    assert "No groups to compare" in s.discovery_comparison_words()
    s.out_dir.mkdir(parents=True, exist_ok=True)
    files = {p.name for p in s.write_behaviour_files(s.out_dir)}
    assert {"patterns.csv", "pattern_use.csv", "pattern_bouts.csv"} <= files
    assert any("hidden Markov" in m for m in s.behaviour_methods())


def test_patterns_on_the_video_and_what_separates_two_groups(qapp, synth_maze, synth_tracks, tmp_path):
    """Second review (2026-11-24): each pattern's bouts as a lane on the video, plain words for it, and every
    per-animal number ranked by how far apart two groups are, against what chance gives; exported."""
    from vole.video import build_index

    synth, fit, animal_cm = synth_maze
    _, paths = synth_tracks
    s = Session()
    s.animal_length_cm = animal_cm
    s.out_dir = tmp_path / "results"
    keys = []
    for i in range(4):
        copy = tmp_path / f"mouse{i}.mp4"
        shutil.copy(synth.video_path, copy)
        s.add_video(copy)
        keys.append(str(copy))
        s.set_index(str(copy), build_index(copy))
        s.set_subject(str(copy), group="saline" if i < 2 else "drug")
    s.set_fit(type(fit)(**fit.__dict__))
    s.duration_min = 0.08
    for k in keys:
        s.set_tracks(k, load_tracks(paths["tracks"]))
    s.run_discovery(n_patterns=3, n_runs=2)
    lanes = s.pattern_lanes(keys[0])
    assert [lane["pattern"] for lane in lanes] == [1, 2, 3]
    assert sum(len(lane["bouts"]) for lane in lanes) > 0
    assert abs(sum(lane["share"] for lane in lanes) - 1.0) < 1e-6
    s.set_pattern_name(2, "rearing?")
    assert s.pattern_lanes(keys[0])[1]["label"] == "rearing?"
    bouts = s.pattern_bouts(1)
    assert bouts and all(k in keys for k, _, _ in bouts)
    assert "SD" not in s.pattern_words(1) and s.pattern_words(1)
    assert s.comparable_groups() == []  # two animals a group: too few to compare
    # the four copies are the same video: every animal has the same numbers, so nothing can be compared
    with pytest.raises(ValueError):
        s.compare_two_groups("saline", "drug", permutations=50)


def test_two_groups_that_move_differently_are_told_apart(qapp, synth_maze, synth_tracks, tmp_path):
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
        # the drug group's path is stretched about its middle (more distance), each animal a little differently
        factor = (1.0 + 0.02 * i) if i < 3 else (1.25 + 0.02 * i)
        mid = np.nanmean(tr.position[:, 0, 0], axis=0)
        tr.position[:, 0] = mid + (tr.position[:, 0] - mid) * factor
        s.set_tracks(k, tr)
    c = s.compare_two_groups("saline", "drug", include=("measures",), permutations=200)
    names = [r.name for r in c.rows]
    distance = next(r for r in c.rows if r.name.lower().startswith("distance"))
    assert distance.hedges_g > 2 and names.index(distance.name) < 3
    assert "measures compared between saline (3 animals) and drug (3 animals)" in s.group_comparison_words()
    dots = s.subject_group_values(distance)
    assert len(dots) == 6 and {g for _, g, _ in dots} == {"saline", "drug"}
    s.out_dir.mkdir(parents=True, exist_ok=True)
    files = {p.name for p in s.write_behaviour_files_in(s.out_dir)}
    assert "group_differences.csv" in files
    text = (s.out_dir / "group_differences.csv").read_text(encoding="utf-8")
    assert "above_chance" in text and "saline" in text


def test_syllables_need_pose_points_then_read_like_patterns(two_videos, monkeypatch):
    """Movement syllables (vole.behaviour.syllable_patterns) through the session: refused in words without pose
    points; with them, named "Syllable n", described, in the methods paragraph and the exported files."""
    import sys
    from pathlib import Path

    s, keys = two_videos
    assert "pose points on every video" in s.syllables_unavailable()
    with pytest.raises(ValueError, match="pose points"):
        s.run_discovery(n_patterns=4, n_runs=2, method="syllables")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "behaviour"))
    from test_syllable_patterns import _tracks

    rng = np.random.default_rng(0)
    drawn = {k: _tracks(rng, 1800)[0] for k in keys}
    monkeypatch.setattr(s, "_behaviour_inputs", lambda key: (drawn[key], None, (0.0, 70.0), 0))
    assert s.syllables_unavailable() == ""
    s.run_discovery(n_patterns=6, n_runs=2, method="syllables")
    assert s.discovery_method() == "syllables"
    words = s.discovery_words()
    assert "movement syllables over 2 recordings" in words and "a typical syllable lasts" in words
    assert s.pattern_label(1) == "Syllable 1"
    assert s.discovery_table() and any("keypoint-MoSeq" in m for m in s.behaviour_methods())
    s.out_dir.mkdir(parents=True, exist_ok=True)
    files = {p.name for p in s.write_behaviour_files(s.out_dir)}
    assert {"syllables.csv", "syllable_use.csv", "syllable_bouts.csv"} <= files


def test_posture_and_gait_are_compared_and_exported(qapp, synth_maze, tmp_path):
    """Pose points with neck and body centre: posture and gait per animal in the group comparison and in
    posture_gait.csv, over each video's analysis window (docs/PARITY.md section 12, D5)."""
    from tests.behaviour.test_posture import walking_mouse
    from vole.video import build_index

    synth, fit, animal_cm = synth_maze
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
        s.set_subject(str(copy), group="slow" if i < 3 else "fast")
    s.set_fit(type(fit)(**fit.__dict__))
    s.duration_min = 2.0
    assert not s.has_posture_points()
    for i, k in enumerate(keys):
        s.set_tracks(k, walking_mouse(stride_hz=4.0 + 0.1 * i if i < 3 else 6.0 + 0.1 * i, seed=i))
    assert s.has_posture_points()
    rows = s.posture_rows()
    assert len(rows) == 6 and {r["group"] for r in rows} == {"slow", "fast"}
    assert rows[0]["gait.stride_hz"] == pytest.approx(4.0, abs=0.3)
    c = s.compare_two_groups("slow", "fast", include=("posture",), permutations=200)
    stride = next(r for r in c.rows if r.name == "Stride frequency (Hz)")
    assert stride.kind == "posture" and stride.hedges_g > 2 and "paws" in stride.note
    files = s.write_behaviour_files_in(tmp_path / "out")
    path = next(f for f in files if f.name == "posture_gait.csv")
    lines = list(csv.reader(path.open(encoding="utf-8")))
    assert lines[0][0].startswith("# posture and gait") and lines[1][:3] == ["recording", "group", "spine_bend_deg_median"]
    assert len(lines) == 2 + 6
    assert any("Stride frequency was estimated without paws" in m for m in s.behaviour_methods())
