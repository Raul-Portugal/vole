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
    rec = table[(table.measure == "recorded_s") & (table.mouse == "animal_1")].value.sum()  # not named yet
    assert rec == pytest.approx(40, abs=4)
    cached = {k: v[1] for k, v in ws._cache.items() if k[0] == "rows"}
    assert len(cached) == 2  # one per tracked file, kept until its tracks change
    ws.measure_rows("A")
    assert all(ws._cache[k][1] is v for k, v in cached.items())  # not computed again
    days_, grid = ws.actogram("A", "animal_1")
    assert grid.shape == (1, 24) and np.isfinite(grid).sum() == 2  # 20:00 and 21:00 (ZT13, ZT14)
    with pytest.raises(ValueError):
        ws.name_mice("A", {0: "not a mouse of this cage"})


def test_strips_are_kept_and_measures_cached(drawn, tmp_path):  # noqa: ANN001
    d, spec, series = drawn
    study = HomeCageStudy(cages=[Cage(name="A", folder=str(d), mice=[Mouse(name="x"), Mouse(name="y")])])
    ws = HomeCageWorkspace(tmp_path / "r", study)
    assert ws.strips("A") == []
    strips = [np.zeros((10, 20), np.uint8), np.ones((12, 20), np.uint8)]
    np.savez_compressed(ws.cage_dir("A") / "group_strips.npz", **{f"group_{k}": a for k, a in enumerate(strips)})
    assert [a.shape for a in ws.strips("A")] == [(10, 20), (12, 20)]
