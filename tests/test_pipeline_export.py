"""Video in, measures and files out, on a synthetic plus maze where the truth is known."""

import csv
import json
import math
from dataclasses import replace

import numpy as np
import pytest

from vole.arena import Arena
from vole.export import write_frames_csv, write_long_csv, write_run_record, write_wide_csv
from vole.measures import compute_assay, elevated_plus_maze
from vole.pipeline import analyse_video
from vole.synth import render_scenario, standard_scenarios


@pytest.fixture(scope="module")
def analysed(tmp_path_factory):
    out = tmp_path_factory.mktemp("pipeline")
    scenario = replace(standard_scenarios()["standard_plus_maze"], name="plus_short", duration_s=12.0)
    synth = render_scenario(scenario, out)
    groups = {g: [z for z in synth.zones if z.startswith(g)] for g in ("open", "closed", "centre")}
    assert all(groups.values()), f"unexpected zone names: {list(synth.zones)}"
    arena = Arena("synthetic plus maze", synth.zones, px_per_cm=synth.px_per_cm, groups=groups, kind="plus_maze")
    definition = replace(elevated_plus_maze(), duration_s=None)
    analysis = analyse_video(synth.video_path, arena, definition, start_s=0.0,
                             animal_length_cm=float(np.nanmedian(synth.truth.length)) / synth.px_per_cm)
    truth = compute_assay(synth.truth, arena, definition, start_s=0.0)
    return analysis, truth, arena, out


def test_measures_from_tracking_match_measures_from_the_true_positions(analysed):
    analysis, truth, _, _ = analysed
    got, want = analysis.result.values, truth.values
    window = want["window_duration"]
    for key in ("open_time", "closed_time", "centre_time"):
        assert got[key] == pytest.approx(want[key], abs=0.01 * window), key  # within 1% of the test
    for key in ("open_entries", "closed_entries"):
        assert got[key] == want[key], key  # entries exact
    assert got["unknown_time"] == 0.0
    assert got["open_time"] + got["closed_time"] + got["centre_time"] == pytest.approx(window, abs=1e-6)
    assert got["distance_total"] == pytest.approx(want["distance_total"], rel=0.03)


def test_run_record_has_everything_needed_to_reproduce(analysed):
    analysis, _, _, out = analysed
    rec = analysis.record
    assert rec["software"] == "vole" and rec["version"]
    assert rec["video"]["fingerprint"].startswith("v1-")
    assert rec["tracker"]["params"]["working_body_px"] > 0
    assert rec["assay"]["id"] == "elevated_plus_maze" and rec["assay"]["zone_rule"]["entry_depth_cm"] == 2.0
    assert rec["arena"]["px_per_cm"] and rec["analysis"]["window_s"][0] == 0.0
    path = write_run_record(out / "run.json", rec)
    assert json.loads(path.read_text(encoding="utf-8"))["assay"]["name"] == "Elevated plus maze"


def test_csv_files_open_cleanly_and_leave_missing_values_empty(analysed):
    analysis, _, arena, out = analysed
    results = {"plus_short.mp4": analysis.result}
    with open(write_long_csv(out / "long.csv", results), newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert {r["measure"] for r in rows} == {m.id for m in analysis.result.definition.measures}
    by = {r["measure"]: r for r in rows}
    assert by["open_time"]["unit"] == "s" and len(by["open_time"]["definition"]) > 20
    for r in rows:  # a value is a number or an empty cell, never "nan"
        assert r["value"] == "" or math.isfinite(float(r["value"]))
        if math.isnan(analysis.result.values[r["measure"]]):
            assert r["value"] == ""

    with open(write_wide_csv(out / "wide.csv", results), newline="", encoding="utf-8-sig") as f:
        wide = list(csv.reader(f))
    assert len(wide) == 2 and wide[0][0] == "video" and "Time in open arms (s)" in wide[0]

    with open(write_frames_csv(out / "frames.csv", analysis.tracks, arena, analysis.result), newline="",
              encoding="utf-8-sig") as f:
        frames = list(csv.DictReader(f))
    assert len(frames) == analysis.tracks.n_frames
    assert {"time_s", "zone", "state", "body_centre_x_px", "body_centre_x_cm", "nose_x_px"} <= set(frames[0])
    assert frames[10]["zone"] in arena.zone_names
    np.testing.assert_allclose(float(frames[10]["time_s"]), analysis.tracks.time_s[10], atol=1e-4)
