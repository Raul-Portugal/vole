"""Home-cage measures (step H4) on worked examples from their definitions."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pytest

from vole.homecage import measures as hm
from vole.homecage.clock import LightSchedule
from vole.tracks import FrameState, Tracks

FPS = 10.0
PX = 10.0  # pixels per cm


def _tracks(seconds: float, n: int) -> Tracks:
    t = np.arange(int(seconds * FPS)) / FPS
    tr = Tracks.empty(t, individuals=[f"m{i}" for i in range(n)])
    tr.state[:] = FrameState.GOOD
    tr.area[:] = 300.0
    tr.orientation[:] = 0.0
    tr.attrs.update(animal_length_cm=9.0, px_per_cm=PX)
    return tr


def test_sleep_needs_forty_still_seconds_and_distance_counts_whole_seconds():
    tr = _tracks(120, 2)
    t = tr.time_s
    # mouse 0: still for the first 50 s, then walks at 5 cm/s; mouse 1: still 30 s, then walks
    tr.position[:, 0, 0] = np.c_[100 + PX * 5.0 * np.clip(t - 50, 0, None), np.full(len(t), 100.0)]
    tr.position[:, 1, 0] = np.c_[100 + PX * 5.0 * np.clip(t - 30, 0, None), np.full(len(t), 400.0)]
    sec = hm.seconds(tr, PX)
    assert sec.asleep[:, 0].sum() == 50 and sec.bout_id[:, 0].max() == 0
    assert sec.asleep[:, 1].sum() == 0  # 30 s still is not sleep
    rows = hm.file_rows(tr, dt.datetime(2026, 12, 1, 19, 0), LightSchedule("07:00"), PX)
    m0 = {r["measure"]: r["value"] for r in rows if r["mouse"] == "m0"}
    # steps from second 50 to 119 (the 5 s median shortens the walk by a second at its end)
    assert m0["distance_cm"] == pytest.approx(5.0 * 69, rel=0.03)
    assert 67 <= m0["moving_s"] <= 69 and m0["speed_moving_cm_s"] == pytest.approx(5.0, rel=0.03)
    assert m0["sleep_bouts"] == 1 and m0["sleep_bout_mean_s"] == 50
    assert m0["sleep_bouts_per_h_asleep"] == pytest.approx(1 / (50 / 3600))


def test_grooming_in_place_is_not_still():
    tr = _tracks(60, 1)
    tr.position[:, 0, 0] = 100.0
    tr.area[:, 0] = 300.0 * (1 + 0.25 * (-1.0) ** np.floor(tr.time_s))  # the outline changes every second
    assert hm.seconds(tr, PX).asleep.sum() == 0


def test_heap_sleep_is_reported_apart_and_heap_mates_are_near():
    tr = _tracks(90, 3)
    for a in range(3):  # three mice in one heap for 60 s (no positions), then apart
        tr.position[:600, a, 0] = np.nan
        tr.state[:600, a] = FrameState.NOT_FOUND
        tr.position[600:, a, 0] = [100 + 300 * a, 100]
    tr.signals["heap_size"] = np.r_[np.full((600, 3), 3), np.zeros((300, 3))].astype(np.float32)
    tr.signals["group_x"] = np.r_[np.full((600, 3), 250.0), np.full((300, 3), np.nan)].astype(np.float32)
    tr.signals["group_y"] = np.r_[np.full((600, 3), 120.0), np.full((300, 3), np.nan)].astype(np.float32)
    rows = hm.file_rows(tr, dt.datetime(2026, 12, 1, 10, 0), LightSchedule("07:00"), PX)
    m1 = {r["measure"]: r["value"] for r in rows if r["mouse"] == "m1"}
    assert m1["in_heap_s"] == 60 and m1["asleep_in_heap_s"] >= 59 and m1["asleep_alone_s"] == 0
    near = {r["mouse"]: r["value"] for r in rows if r["measure"] == "near_s"}
    assert near["m0+m1"] == 60 and near["m0+m2"] == 60


def test_pairs_count_only_sure_names_and_the_shelter_holds_an_unseen_mouse():
    tr = _tracks(60, 2)
    tr.position[:, 0, 0] = [100, 100]
    tr.position[:, 1, 0] = [150, 100]  # half a body length away all along
    tr.signals["name_sure"] = np.ones((tr.n_frames, 2), np.float32)
    tr.signals["name_sure"][:200, 1] = 0  # the first 20 s mouse 1's name is not sure
    # mouse 0 sits in the shelter from 30 s and is not seen from 40 s
    zones = {"shelter": {"centre": [400, 400], "radius": 60}}
    tr.position[300:, 0, 0] = [400, 400]
    tr.position[400:, 0, 0] = np.nan
    tr.state[400:, 0] = FrameState.NOT_FOUND
    rows = hm.file_rows(tr, dt.datetime(2026, 12, 1, 10, 0), LightSchedule("07:00"), PX, zones=zones)
    v = {(r["mouse"], r["measure"]): r["value"] for r in rows}
    assert v[("m0+m1", "near_s")] == 10  # seconds 20-29: both sure and near
    assert v[("m0+m1", "pair_names_unsure_s")] == 20
    assert v[("m0", "zone_shelter_s")] == 10 and v[("m0", "zone_shelter_not_seen_s")] == 20


def test_bins_follow_the_room_clock():
    tr = _tracks(7200, 1)
    tr.position[:, 0, 0] = [100, 100]
    rows = hm.file_rows(tr, dt.datetime(2026, 12, 1, 18, 30), LightSchedule("07:00"), PX)
    rec = {(r["day"], r["zt_bin_h"]): r["value"] for r in rows if r["measure"] == "recorded_s"}
    assert rec == {("2026-12-01", 11.0): 1800, ("2026-12-01", 12.0): 3600, ("2026-12-01", 13.0): 1800}


def test_circadian_on_a_square_wave():
    days = 7
    x = np.tile(np.r_[np.zeros(12), np.ones(12)], days)  # active only in the dark (ZT12-24)
    c = hm.circadian(x)
    assert c["IS"] == pytest.approx(1.0) and c["RA"] == pytest.approx(1.0) and c["L5"] == 0
    assert c["M10"] == 1.0 and 12 <= c["M10_start_zt"] <= 14
    # 13 changes of 1 between hours over 168 hours with variance 0.25 per hour
    assert c["IV"] == pytest.approx(168 * 13 / (167 * 42))
    noise = hm.circadian(np.random.default_rng(0).random(24 * 60))
    assert noise["IS"] < 0.05 and noise["IV"] > 1.7
    gaps = x.copy()
    gaps[30:40] = np.nan  # hours not recorded are left out
    assert hm.circadian(gaps)["IS"] == pytest.approx(1.0, abs=0.01)


def test_long_table_sums_a_bin_over_files():
    pytest.importorskip("pandas")
    tr = _tracks(600, 1)
    tr.position[:, 0, 0] = [100, 100]
    sched = LightSchedule("07:00")
    rows = (hm.file_rows(tr, dt.datetime(2026, 12, 1, 19, 0), sched, PX, cage="A", file="f1")
            + hm.file_rows(tr, dt.datetime(2026, 12, 1, 19, 20), sched, PX, cage="A", file="f2"))
    df = hm.long_table(rows)
    rec = df[(df.measure == "recorded_s") & (df.mouse == "m0")]
    assert len(rec) == 1 and rec.value.iloc[0] == 1200 and rec.zt_bin_h.iloc[0] == 12.0
    one = df[df.mouse == "m0"].set_index("measure").value
    assert np.isnan(one["speed_moving_cm_s"])  # never moving: no speed, not a sum of two files' means
    assert one["sleep_bouts"] == 2 and one["sleep_bout_mean_s"] == pytest.approx(one["sleep_bout_total_s"] / 2)
    assert one["sleep_bout_mean_s"] > 500  # each file one bout (a bout over a file's end counts twice)
    hourly = hm.hourly_series(df, "A", "m0", "recorded_s")
    assert len(hourly) == 24 and hourly[12] == pytest.approx(3600.0) and np.isnan(hourly[:12]).all()
