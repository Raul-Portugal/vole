"""The daily quality line of a cage (home cage, step H5)."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np

from vole.homecage.clock import LightSchedule
from vole.homecage.quality import day_quality, file_quality
from vole.homecage.series import CageTimeline, RecordingFile
from vole.tracks import FrameState, Tracks


def _tracks(seconds: float, found_share: float, heap_share: float, listed: int) -> Tracks:
    t = np.arange(int(seconds)) * 1.0
    tr = Tracks.empty(t, individuals=["a", "b"])
    T = len(t)
    nf = int(found_share * T)
    nh = int(heap_share * T)
    tr.state[:nf] = FrameState.GOOD
    tr.position[:nf] = 1.0
    tr.signals["heap_size"] = np.zeros((T, 2), np.float32)
    tr.signals["heap_size"][nf:nf + nh] = 3
    tr.signals["name_sure"] = np.zeros((T, 2), np.float32)
    tr.signals["name_sure"][: T // 2] = 1
    tr.attrs["contacts"] = [{"listed": True}] * listed + [{"listed": True, "kind": "cage changed"}]
    return tr


def test_file_and_day_quality():
    q = file_quality(_tracks(3600, 0.8, 0.15, 3))
    assert abs(q["accounted"] - 0.95) < 1e-3 and q["contacts_listed"] == 3 and q["cage_changes"] == 1
    assert abs(q["names_sure"] - 0.5 / 0.8) < 1e-3  # of the mouse-frames with a position
    sched = LightSchedule("07:00")
    start = dt.datetime(2026, 12, 2, 5, 0)  # ZT22 of the day that began 2026-12-01 07:00
    files = [RecordingFile(Path(f"c_{h}.mp4"), start + dt.timedelta(hours=h), 3600.0, "name") for h in range(4)]
    tl = CageTimeline(files=files)
    qs = {"c_0.mp4": q, "c_1.mp4": q, "c_2.mp4": q}  # the fourth hour is recorded, not tracked yet
    days = day_quality(tl, qs, sched, cage="A")
    assert [d["day"] for d in days] == ["2026-12-01", "2026-12-02"]
    d1, d2 = days
    assert d1["recorded_h"] == 2 and d1["hours"][22] == 1 and d1["hours"][23] == 1 and d1["contacts_to_check"] == 6
    assert d2["recorded_h"] == 2 and d2["tracked_h"] == 1 and d2["cage_changes"] == 1
    assert "2.0 of 24 h recorded" in d2["line"] and "1.0 h tracked" in d2["line"] and "95%" in d2["line"]


def test_overlapping_files_are_counted_once():
    sched = LightSchedule("07:00")
    start = dt.datetime(2026, 12, 2, 8, 0)
    files = [RecordingFile(Path("c_0.mp4"), start, 3600.0, "name"),
             RecordingFile(Path("c_1.mp4"), start + dt.timedelta(minutes=30), 3600.0, "name")]
    (day,) = day_quality(CageTimeline(files=files), {}, sched, cage="A")
    assert day["recorded_h"] == 1.5 and day["hours"][1] == 1.0 and day["hours"][2] == 0.5
