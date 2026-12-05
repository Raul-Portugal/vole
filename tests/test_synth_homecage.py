"""Drawn home-cage series (docs/HOMECAGE.md, step H0)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from vole.synth.homecage import ACTIVITIES, CageChange, HomeCageSpec, awake_chance, render_homecage
from vole.tracks import load_tracks
from vole.video import VideoReader


@pytest.fixture(scope="module")
def series(tmp_path_factory):
    out = tmp_path_factory.mktemp("hc")
    spec = HomeCageSpec(start="2026-12-01T18:59:50", file_s=9.0, period_s=10.0, n_files=3, fps=10,
                        px_per_cm=8.0, cage_changes=(CageChange(at_s=21.0, out_s=4.0, empty_s=2.0),),
                        nest_moves_s=(5.0,))
    return out, spec, render_homecage(spec, out)


def test_files_named_on_the_room_clock(series):
    out, spec, s = series
    assert [f["file"] for f in s["files"]] == ["cage01_20261201_185950.mp4", "cage01_20261201_190000.mp4",
                                               "cage01_20261201_190010.mp4"]
    assert [f["t0_s"] for f in s["files"]] == pytest.approx([0.0, 10.0, 20.0])
    assert json.loads((out / "cage01_series.json").read_text())["events"][0]["kind"] == "nest_moved"


def test_truth_matches_video(series):
    out, spec, s = series
    for f in s["files"]:
        with VideoReader(out / f["file"]) as r:
            n = r.n_frames
            assert r.read(0).shape == (spec.size[1], spec.size[0])
        truth = load_tracks(out / f["truth"])
        assert truth.n_frames == n == 90
        assert truth.individuals == ["shoulders", "rump", "two_spots", "unmarked"]
        assert truth.time_s[-1] == pytest.approx(8.9, abs=1e-6)


def test_mice_continue_across_the_gap(series):
    out, spec, s = series
    a = load_tracks(out / s["files"][0]["truth"])
    b = load_tracks(out / s["files"][1]["truth"])
    gap = np.hypot(*(a.point("body_centre", 0)[-1] - b.point("body_centre", 0)[0]))
    assert gap < 1.1 * 25 * spec.px_per_cm  # at most ~1 s of fast walking


def test_cage_change_removes_the_mice_and_heaps_are_consistent(series):
    out, spec, s = series
    ex = np.load(out / s["files"][2]["extras"])
    absent = ex["activity"] == ACTIVITIES.index("absent")
    assert absent[11:49].all() and not absent[:9].any() and not absent[-1].any()  # out from 21 s to 25 s
    truth = load_tracks(out / s["files"][2]["truth"])
    assert np.isnan(truth.point("body_centre", 0)[10]).all()
    heap = ex["in_heap"] >= 0
    assert (ex["heap_size"][heap] >= 2).all() and (ex["heap_size"][~heap] == 0).all()
    assert ex["zt_h"][0] == pytest.approx(12.0 + 10 / 3600, abs=1e-6)  # lights on 07:00


def test_busier_after_lights_off():
    assert awake_chance(13) > 3 * awake_chance(3)
