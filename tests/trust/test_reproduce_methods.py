"""The same run record on the same video gives the same numbers; the methods text says what
the record says."""

import json
import math
from dataclasses import replace

import numpy as np
import pytest

from vole.arena import Arena
from vole.corrections import interpolate, set_point
from vole.measures import elevated_plus_maze
from vole.methods import methods_text
from vole.pipeline import ReproduceError, analyse_video, measure, reproduce, save_analysis
from vole.synth import render_scenario, standard_scenarios
from vole.tracks import FrameState, load_tracks
from vole.validation import POSITION, RANDOM, Answer, choose_check_frames, summarise


@pytest.fixture(scope="module")
def analysed(tmp_path_factory):
    out = tmp_path_factory.mktemp("reproduce")
    scenario = replace(standard_scenarios()["standard_plus_maze"], name="plus_repro", duration_s=8.0)
    synth = render_scenario(scenario, out)
    groups = {g: [z for z in synth.zones if z.startswith(g)] for g in ("open", "closed", "centre")}
    arena = Arena("synthetic plus maze", synth.zones, px_per_cm=synth.px_per_cm, groups=groups, kind="plus_maze")
    definition = replace(elevated_plus_maze(), duration_s=6.0)
    analysis = analyse_video(synth.video_path, arena, definition, start_s=0.5, animal_length_cm=8.5)
    return synth, arena, definition, analysis, out


def test_a_run_record_run_again_gives_identical_tracks_and_measures(analysed):
    synth, _, _, analysis, _ = analysed
    record = json.loads(json.dumps(analysis.record))  # as read back from the file
    again = reproduce(synth.video_path, record)
    np.testing.assert_array_equal(again.tracks.position, analysis.tracks.position)
    np.testing.assert_array_equal(again.tracks.state, analysis.tracks.state)
    assert again.result.window_s == analysis.result.window_s
    for key, value in analysis.result.values.items():
        other = again.result.values[key]
        assert (math.isnan(value) and math.isnan(other)) or other == value, key
    for part in ("tracker", "arena", "assay", "analysis", "quality", "corrections", "video"):
        assert again.record[part] == analysis.record[part], part


def test_corrections_are_part_of_what_is_reproduced(analysed, tmp_path):
    synth, arena, definition, analysis, _ = analysed
    raw = analysis.tracks
    f0, f1 = int(raw.frame[60]), int(raw.frame[90])
    steps = [set_point(f0, 10.0, 10.0), set_point(f1, 30.0, 10.0), interpolate(f0, f1)]
    corrected = measure(synth.video_path, raw, arena, definition, start_s=0.5, corrections=steps)
    assert corrected.raw_tracks is raw and corrected.tracks is not raw
    assert corrected.record["quality"]["corrected_frames"] == 2
    assert corrected.record["quality"]["interpolated_frames"] == 29
    # a frame on which only the nose was set is corrected, but its body centre is unknown
    nose_only = measure(synth.video_path, raw, arena, definition, start_s=0.5,
                        corrections=[set_point(f0, 10.0, 10.0, "nose")])
    assert nose_only.record["quality"]["found_share"] < analysis.record["quality"]["found_share"]
    assert len(corrected.record["corrections"]) == 3
    assert raw.state[60, 0] != FrameState.CORRECTED  # the tracker's output is as it was

    paths = save_analysis(corrected, arena, tmp_path)
    assert load_tracks(paths["tracks"]).state[60, 0] != FrameState.CORRECTED
    assert load_tracks(paths["tracks_corrected"]).state[60, 0] == FrameState.CORRECTED
    listed = json.loads(paths["corrections"].read_text(encoding="utf-8"))["corrections"]
    assert [c["kind"] for c in listed] == ["set_point", "set_point", "interpolate"]

    record = json.loads(paths["run_record"].read_text(encoding="utf-8"))
    again = reproduce(synth.video_path, record)
    np.testing.assert_array_equal(again.tracks.position, corrected.tracks.position)
    assert again.result.values["distance_total"] == corrected.result.values["distance_total"]
    assert again.result.values["distance_total"] != analysis.result.values["distance_total"]


def test_a_record_is_refused_for_another_video_or_when_it_lacks_settings(analysed, tmp_path):
    synth, _, _, analysis, _ = analysed
    other = render_scenario(replace(standard_scenarios()["standard_plus_maze"], name="other", duration_s=2.0,
                                    seed=99), tmp_path)
    with pytest.raises(ReproduceError, match="not the video"):
        reproduce(other.video_path, analysis.record)
    old = json.loads(json.dumps(analysis.record))
    old["tracker"]["animal_length_cm"] = None
    with pytest.raises(ReproduceError, match="older version"):
        reproduce(synth.video_path, old)


def test_methods_text_states_what_the_record_states(analysed):
    synth, arena, definition, analysis, _ = analysed
    text = methods_text(analysis.record)
    rec = analysis.record
    assert f"version {rec['version']}" in text
    assert "darker than the floor" in text and "8.5 cm" in text
    assert f"{rec['arena']['px_per_cm']:.2f} pixels per cm" in text
    assert "0.1 min" in text and "set by the experimenter" in text
    assert "at least 2 cm beyond the edge" in text and "up to 0.5 s" in text
    assert "averaging positions over 0.2 s" in text and "smaller than 0.5 cm" in text
    assert "No position was corrected by hand." in text
    assert "not checked against marks made by hand" in text
    assert "Walf & Frye 2007" in text
    for bad in ("None", "nan", "{", "}"):
        assert bad not in text, bad

    share = replace(definition, zone_rule=replace(definition.zone_rule, point="body_share"))
    assert "80% of its body outline" in methods_text(measure(synth.video_path, analysis.tracks, arena, share).record)


def test_methods_text_reports_corrections_and_the_check(analysed):
    synth, arena, definition, analysis, _ = analysed
    raw = analysis.tracks
    picks = choose_check_frames(raw, analysis.result.window_s, n_random=10, n_doubtful=0, seed=1)
    truth = synth.truth.point("body_centre")
    answers = []
    for p in picks:  # a person who clicks the true centre, one pixel to the right
        row = int(np.searchsorted(synth.truth.frame, p.frame))
        answers.append(Answer(p.frame, p.reason, POSITION, float(truth[row, 0]) + 1.0, float(truth[row, 1])))
    summary = summarise(raw, arena, answers)
    assert summary[RANDOM]["n_both"] == 10
    assert summary[RANDOM]["error_px"]["median"] < 3.0  # the tracker is within a couple of pixels of truth
    f0, f1 = int(raw.frame[60]), int(raw.frame[90])
    steps = [set_point(f0, 10.0, 10.0), set_point(f1, 30.0, 10.0), interpolate(f0, f1)]
    a = measure(synth.video_path, raw, arena, definition, start_s=0.5, corrections=steps, validation=summary)
    json.dumps(a.record)  # the whole record, check included, is plain data
    text = methods_text([a.record, analysis.record])
    assert "corrected by hand in 1 of 2 videos (31 frames in all" in text
    assert "checked in 1 of 2 videos" in text and "on 10 frames" in text
    assert "same zone on" in text


def test_methods_text_states_the_y_maze_alternation_convention():
    import json
    from pathlib import Path

    import pytest

    from vole.methods import Y_MAZE_ALTERNATION_WORDS, methods_text

    path = Path("eval/out/ymaze_s5/YMaze_MIR369_2025-11-21_15-09-27_run.json")
    if not path.exists():
        pytest.skip("needs a stored Y-maze run record (eval/tools/ymaze_real.py)")
    record = json.loads(path.read_text(encoding="utf-8"))
    assert Y_MAZE_ALTERNATION_WORDS in methods_text(record)
    record["assay"]["id"] = "elevated_plus_maze"
    assert Y_MAZE_ALTERNATION_WORDS not in methods_text(record)


def test_methods_text_for_tail_suspension_states_the_rule_the_windows_and_the_check(tst_drawn_video):
    from vole.measures import tail_suspension
    from vole.measures.immobility import ImmobilityRule
    from vole.tracking.compartments import even_compartments, track_compartments

    arena = even_compartments(2, 2, 158, 118, 2, gap=8)
    tracks = track_compartments(tst_drawn_video, arena)
    definition = replace(tail_suspension(), duration_s=6.0, immobility_rule=ImmobilityRule(threshold=2.5))
    record = measure(tst_drawn_video, tracks, arena, definition).record
    text = methods_text(record)
    assert "one in each compartment" in text and "held 2 mice" in text
    assert "darker than the empty compartment" in text and "largest of the red, green and blue" in text
    assert "below 2.5" in text and "averaged over 1 s" in text and "shorter than 1 s were counted as movement" in text
    assert "its own start" in text and "5 s without a break" in text and "0.1 min" in text
    assert "where a hand or a shelf held it at first, the moment it was let go" in text
    assert "shorter (" not in text  # both windows fit in the 12 s video
    assert "could not be corrected by hand" in text and "not checked against scoring by hand" in text
    assert "The tail suspension test" in text
    assert "also reported from 2 min after the start of each mouse's window" in text
    # nothing from the maze paragraph
    for maze_words in ("entry", "calibrated", "No position was corrected", "floor of the apparatus"):
        assert maze_words not in text
    # a longer test than the video has: the windows are shorter and the text says so
    long_record = measure(tst_drawn_video, tracks, arena, replace(definition, duration_s=60.0)).record
    assert "where the video ended first the window was shorter" in methods_text(long_record)


def test_a_tail_suspension_record_run_again_gives_the_same_measures_for_every_mouse(tst_drawn_video):
    import json

    from vole.measures import tail_suspension
    from vole.measures.immobility import ImmobilityRule
    from vole.pipeline import reproduce
    from vole.tracking.compartments import even_compartments, track_compartments

    arena = even_compartments(2, 2, 158, 118, 2, gap=8)
    definition = replace(tail_suspension(), duration_s=6.0, immobility_rule=ImmobilityRule(threshold=2.5))
    first = measure(tst_drawn_video, track_compartments(tst_drawn_video, arena), arena, definition)
    again = reproduce(tst_drawn_video, json.loads(json.dumps(first.record)))
    assert [n for n, _ in again.results_by_animal] == [n for n, _ in first.results_by_animal]
    for (_, a), (_, b) in zip(first.results_by_animal, again.results_by_animal, strict=True):
        assert a.window_s == b.window_s
        assert a.values == b.values
    # a start the user set for one mouse is kept
    moved = measure(tst_drawn_video, first.tracks, arena, definition, start_s=[2.0, None])
    again = reproduce(tst_drawn_video, json.loads(json.dumps(moved.record)))
    assert [r.window_s[0] for _, r in again.results_by_animal] == pytest.approx([2.0, 3.0])


def test_methods_text_says_when_the_learned_finder_or_the_narrow_band_was_used(analysed):
    import copy

    _, _, _, analysis, _ = analysed
    plain = methods_text(analysis.record)
    assert "neural network trained on pictures" not in plain and "0.2 body lengths" not in plain
    rec = copy.deepcopy(analysis.record)
    rec["tracker"]["params"]["finder"] = "learned"
    rec["tracker"]["band_narrowed"] = True
    text = methods_text(rec)
    assert "In every video the animals were found instead by a small neural network" in text
    assert "Kaul et al. 2024" in text and "0.2 body lengths" in text
    assert "In 1 of the 2 videos the animals were found instead" in methods_text([rec, analysis.record])


def test_a_record_found_by_the_learned_finder_needs_that_same_finder(analysed):
    synth, _, _, analysis, _ = analysed
    rec = json.loads(json.dumps(analysis.record))
    rec["tracker"]["params"]["finder"] = "learned"
    rec["tracker"]["finder"] = {"chosen": "learned", "model": {"file": "mouse_finder.onnx", "sha256": "0" * 64}}
    with pytest.raises(ReproduceError, match="learned finder"):
        reproduce(synth.video_path, rec)
