"""The home-cage study as the application works on it (step H7), headless, on two short drawn files."""

from __future__ import annotations

import json

import numpy as np
import pytest

from vole.homecage.study import Cage, HomeCageStudy, Mouse
from vole.homecage.workspace import CageArena, HomeCageWorkspace
from vole.synth.homecage import HomeCageSpec, render_homecage

ZONES = ("shelter", "nest", "food_window", "spout")


@pytest.fixture(scope="module")
def drawn(tmp_path_factory):  # noqa: ANN001, ANN201
    d = tmp_path_factory.mktemp("cage_a")
    spec = HomeCageSpec(cage="a", seed=3, start="2026-12-01T20:00:00", n_files=2, period_s=3600.0, file_s=20.0,
                        awake_scale=3.0)
    render_homecage(spec, d)
    series = json.loads((d / "a_series.json").read_text())
    return d, spec, series


def test_a_study_from_folder_to_tables(drawn, tmp_path):  # noqa: ANN001
    d, spec, series = drawn
    mice = [Mouse(name=m.name, mark=m.marks) for m in spec.mice]
    study = HomeCageStudy(name="t", cages=[Cage(name="A", folder=str(d), group="control", mice=mice)])
    ws = HomeCageWorkspace(tmp_path / "results", study)
    z = next(iter(series["files"][0]["zones"].values()))
    ws.set_arena("A", CageArena(floor=z["floor"], px_per_cm=spec.px_per_cm, zones={k: z[k] for k in ZONES}))
    assert HomeCageWorkspace(tmp_path / "results").arena("A").px_per_cm == spec.px_per_cm  # saved and opened again
    files = ws.files("A")
    assert len(files) == 2 and not any(f.tracked for f in files) and files[0].start == "2026-12-01 20:00:00"
    with pytest.raises(ValueError):
        ws.name_files("A")  # nothing learned or named yet
    for f in files:
        q = ws.track_file("A", f.name)
        assert q["frame_step"] == 3 and 0.0 <= q["accounted"] <= 1.0
    assert all(f.tracked for f in ws.files("A"))
    days = ws.quality("A")
    assert len(days) == 1 and days[0]["tracked_h"] == pytest.approx(40 / 3600, abs=0.01)
    assert "contact" in days[0]["line"]
    paths = ws.export()
    import pandas as pd

    table = pd.read_csv(paths["measures"])
    assert set(table.columns) >= {"cage", "group", "mouse", "day", "zt_bin_h", "measure", "value"}
    assert (table.group == "control").all() and "zone_shelter_s" in set(table.measure)
    assert set(table.mouse) == {"all mice"}  # not named yet: no per-mouse rows (an animal is not a mouse yet)
    rec = table[(table.measure == "recorded_s")].value.sum()  # four mice, two files of 20 s
    assert rec == pytest.approx(4 * 40, abs=8)
    assert table.day_recorded_h.notna().all() and table.day_mice_accounted.between(0, 1).all()
    circ = pd.read_csv(paths["circadian"])
    assert set(circ.mouse) == {"all mice"} and (circ.hours_recorded == 2).all()  # too few hours: NaN measures
    rr = json.loads(paths["run_record"].read_text())
    assert rr["version"] and len(rr["cages"]["A"]["files"]) == 2
    assert rr["cages"]["A"]["files"][0]["frame_step"] == 3 and rr["cages"]["A"]["files"][0]["names"] is None
    cached = {k: v[1] for k, v in ws._cache.items() if k[0] == "rows"}
    assert len(cached) == 2  # one per tracked file, kept until its tracks change
    ws.measure_rows("A")
    assert all(ws._cache[k][1] is v for k, v in cached.items())  # not computed again
    days_, grid = ws.actogram("A", "all mice")
    assert grid.shape == (1, 24) and np.isfinite(grid).sum() == 2  # 20:00 and 21:00 (ZT13, ZT14)
    with pytest.raises(ValueError):
        ws.name_mice("A", {0: "not a mouse of this cage"})
    from vole.tracks import load_tracks, save_tracks

    stem = files[0].name.rsplit(".", 1)[0]
    every = {"all mice", "animal_1", "animal_2", "animal_3", "animal_4"}
    for passed, mice in ((False, {"all mice"}), (True, every)):  # names given, exam failed/passed
        tr = load_tracks(ws.cage_dir("A") / f"{stem}_tracked.h5")
        tr.attrs["cage_names"] = {"file": files[0].name, "passed": passed}
        save_tracks(tr, ws.cage_dir("A") / f"{stem}_names.h5")
        rows = [r for r in ws.measure_rows("A") if r["file"] == files[0].name]
        assert {r["mouse"] for r in rows if "+" not in r["mouse"]} == mice
        assert {r["names"] for r in rows} == {"named" if passed else "exam failed"}


def test_strips_are_kept_and_measures_cached(drawn, tmp_path):  # noqa: ANN001
    d, spec, series = drawn
    study = HomeCageStudy(cages=[Cage(name="A", folder=str(d), mice=[Mouse(name="x"), Mouse(name="y")])])
    ws = HomeCageWorkspace(tmp_path / "r", study)
    assert ws.strips("A") == []
    strips = [np.zeros((10, 20), np.uint8), np.ones((12, 20), np.uint8)]
    np.savez_compressed(ws.cage_dir("A") / "group_strips.npz", **{f"group_{k}": a for k, a in enumerate(strips)})
    assert [a.shape for a in ws.strips("A")] == [(10, 20), (12, 20)]


def _study(drawn, folder):  # noqa: ANN001, ANN202
    d, spec, series = drawn
    mice = [Mouse(name=m.name, mark=m.marks) for m in spec.mice]
    ws = HomeCageWorkspace(folder, HomeCageStudy(name="t", cages=[Cage(name="A", folder=str(d), mice=mice)]))
    z = next(iter(series["files"][0]["zones"].values()))
    ws.set_arena("A", CageArena(floor=z["floor"], px_per_cm=spec.px_per_cm, zones={k: z[k] for k in ZONES}))
    return ws


def test_files_tracked_at_once_match_one_after_another(drawn, tmp_path):  # noqa: ANN001
    from vole.tracks import load_tracks

    one, two = _study(drawn, tmp_path / "one"), _study(drawn, tmp_path / "two")
    jobs = [("A", f.name) for f in one.files("A")]
    seen: list[float] = []
    finished: list[str] = []
    out1 = one.track_jobs(jobs, processes=1)
    out2 = two.track_jobs(jobs, processes=2, progress=seen.append, on_file=lambda c, n, q: finished.append(n))
    assert set(out1) == set(out2) == set(jobs) and all(isinstance(q, dict) for q in out2.values())
    assert sorted(finished) == sorted(n for _, n in jobs) and seen and seen[-1] == pytest.approx(1.0)
    for _, name in jobs:
        stem = name.rsplit(".", 1)[0]
        a = load_tracks(one.cage_dir("A") / f"{stem}_tracked.h5")
        b = load_tracks(two.cage_dir("A") / f"{stem}_tracked.h5")
        assert np.array_equal(a.position, b.position, equal_nan=True) and np.array_equal(a.state, b.state)
        assert out1[("A", name)]["accounted"] == out2[("A", name)]["accounted"]


def test_stopping_writes_nothing_and_a_bad_file_does_not_end_the_run(drawn, tmp_path):  # noqa: ANN001
    ws = _study(drawn, tmp_path / "r")
    jobs = [("A", f.name) for f in ws.files("A")]
    assert ws.track_jobs(jobs, processes=2, stop=lambda: True) == {}
    assert ws.track_jobs(jobs[:1], processes=1, progress=lambda x: None, stop=lambda: True) == {}
    assert not any(f.tracked for f in ws.files("A"))  # stopped: nothing written, still to track
    out = ws.track_jobs([("A", "no such file.mp4"), jobs[0]], processes=1)
    assert isinstance(out[("A", "no such file.mp4")], str) and isinstance(out[jobs[0]], dict)
