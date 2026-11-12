"""The harness itself: a perfect tracker must pass every bar, a naive one must not."""

import copy
from dataclasses import replace

import numpy as np
import pytest

from vole.evaluation import harness
from vole.evaluation.baseline import naive_tracker
from vole.evaluation.harness import BARS, Bar, context_for, prepare_case, run_case
from vole.synth import standard_scenarios
from vole.tracks import load_tracks


@pytest.fixture(scope="module")
def short_plus_maze(tmp_path_factory):
    work = tmp_path_factory.mktemp("eval")
    scenario = replace(standard_scenarios()["standard_plus_maze"], name="standard_short", duration_s=4.0)
    return scenario, work


def test_bar_checks():
    m = {"a": {"b": 3.0, "nan": float("nan")}}
    assert Bar("x", "a.b", "<=", 3.0).check(m) == (True, 3.0)
    assert Bar("x", "a.b", ">=", 4.0).check(m) == (False, 3.0)
    assert Bar("x", "a.b", "==", 3.0).check(m) == (True, 3.0)
    assert Bar("x", "a.b", "between", (2.0, 2.5)).check(m) == (False, 3.0)
    assert Bar("x", "a.missing", "<=", 1.0).check(m) == (None, None)  # does not apply
    assert Bar("x", "a.nan", "<=", 1.0).check(m) == (None, None)


def test_a_perfect_tracker_passes_every_bar(short_plus_maze):
    scenario, work = short_plus_maze
    truth_path = prepare_case(scenario, work).truth_path

    def oracle(video_path, context):
        return load_tracks(truth_path)

    result = run_case("standard_short", scenario, oracle, work)
    assert result.standard
    assert result.failed_bars == []
    checked = [b for b in result.bars if b["passed"] is not None]
    assert len(checked) >= 6  # the bars really were evaluated, not skipped
    assert result.metrics["centre_error"]["px"]["max"] == 0.0


def test_a_tracker_that_invents_positions_fails_the_absent_bar(short_plus_maze):
    _, work = short_plus_maze
    scenario = replace(standard_scenarios()["absent_with_hand"], name="absent_short", duration_s=8.0)
    truth_path = prepare_case(scenario, work).truth_path

    def never_says_not_found(video_path, context):
        tr = copy.deepcopy(load_tracks(truth_path))
        lost = ~np.isfinite(tr.position[:, 0, 0, 0])
        assert lost.sum() > 30
        tr.position[lost] = 100.0
        tr.state[lost] = 1
        return tr

    result = run_case("absent_short", scenario, never_says_not_found, work)
    names = [b["name"] for b in result.failed_bars]
    assert names == ["no position when no animal is present"]  # gated even on hard cases


def test_naive_baseline_runs_and_is_measurably_worse_than_the_bars(short_plus_maze):
    scenario, work = short_plus_maze
    result = run_case("standard_short", scenario, naive_tracker, work)
    assert result.metrics["found"]["rate_when_present"] > 0.9
    assert result.failed_bars, "the naive tracker is not supposed to meet the bars"
    assert result.frames_per_second > 30


def test_context_matches_what_a_user_would_supply(short_plus_maze):
    scenario, work = short_plus_maze
    result = prepare_case(scenario, work)
    ctx = context_for(result)
    assert ctx.polarity == "dark"
    assert ctx.px_per_cm == pytest.approx(result.px_per_cm)
    assert 5.0 < ctx.animal_length_cm < 12.0
    # every true position is inside the arena mask
    xy = result.truth.point("body_centre")
    ok = np.isfinite(xy[:, 0])
    assert ctx.arena_mask[xy[ok, 1].astype(int), xy[ok, 0].astype(int)].all()


def test_cached_case_is_identical(short_plus_maze):
    scenario, work = short_plus_maze
    a = prepare_case(scenario, work)
    b = prepare_case(scenario, work)  # second call reads the files written by the first
    np.testing.assert_array_equal(a.truth.position, b.truth.position)
    assert a.px_per_cm == b.px_per_cm and a.zones.keys() == b.zones.keys()


def test_bars_cover_the_design_document():
    names = " | ".join(b.name for b in BARS)
    for needed in ("no animal", "found when visible", "centre error", "heading", "distance", "doubtful"):
        assert needed in names
    assert harness.suite("smoke").keys() == {"standard_open_field", "standard_plus_maze", "standard_y_maze"}
