"""Home-cage study, room clock and file series (docs/HOMECAGE.md, step H1)."""

from __future__ import annotations

import datetime as dt
from fractions import Fraction

import av
import numpy as np
import pytest

from vole.homecage import (
    Cage,
    Event,
    HomeCageStudy,
    LightSchedule,
    Mouse,
    read_events_csv,
    scan_folder,
    start_from_name,
)


def _video(path, seconds=2.0, fps=5, creation=None):
    rate = Fraction(fps)
    with av.open(str(path), "w") as c:
        if creation:
            c.metadata["creation_time"] = creation
        s = c.add_stream("mpeg4", rate=rate)
        s.width, s.height, s.pix_fmt = 32, 32, "yuv420p"
        for k in range(int(seconds * fps)):
            f = av.VideoFrame.from_ndarray(np.full((32, 32), 100, np.uint8), format="gray").reformat(format="yuv420p")
            f.pts, f.time_base = k, 1 / rate
            for p in s.encode(f):
                c.mux(p)
        for p in s.encode():
            c.mux(p)
    return path


@pytest.mark.parametrize("name,expected", [
    ("rig01_20261201_140000.mp4", dt.datetime(2026, 12, 1, 14, 0, 0)),
    ("cage 3 2026-12-01_14-05-09.mp4", dt.datetime(2026, 12, 1, 14, 5, 9)),
    ("20261201T1405.mp4", dt.datetime(2026, 12, 1, 14, 5)),
    ("mouse_20260101_x_20261201_235959.mp4", dt.datetime(2026, 12, 1, 23, 59, 59)),
    ("video1.mp4", None),
    ("rig01_20261341_140000.mp4", None),  # not a date
])
def test_start_from_name(name, expected):
    assert start_from_name(name) == expected


def test_zeitgeber_time():
    lights = LightSchedule("07:00", 12)
    assert lights.zt_hours(dt.datetime(2026, 12, 1, 7, 0)) == 0
    assert lights.zt_hours(dt.datetime(2026, 12, 1, 19, 30)) == pytest.approx(12.5)
    assert lights.zt_hours(dt.datetime(2026, 12, 2, 6, 59)) == pytest.approx(23 + 59 / 60)
    assert lights.is_dark(dt.datetime(2026, 12, 2, 3, 0))
    assert lights.zt_day(dt.datetime(2026, 12, 2, 3, 0)) == dt.date(2026, 12, 1)  # the night of the 1st
    assert lights.lights_off() == "19:00"
    with pytest.raises(ValueError):
        LightSchedule("7h", 12)


def test_scan_places_files_with_gaps_and_overlaps(tmp_path):
    for name in ("cage01_20261201_100000.mp4", "cage01_20261201_100002.mp4",  # back to back
                 "cage01_20261201_100030.mp4",  # 28 s gap: recording stopped
                 "cage02_20261201_100030.mp4"):  # same start: two cameras, or the clock went back
        _video(tmp_path / name)
    _video(tmp_path / "noname.mp4")
    _video(tmp_path / "cam.mp4", creation="2026-12-01T09:00:00.000000Z")
    tl = scan_folder(tmp_path, now=2e12)
    names = [f.path.name for f in tl.files]
    assert names[0] == "cam.mp4" and tl.files[0].start_from == "container"
    assert [f.path.name for f in tl.unplaced] == ["noname.mp4"] and "rename" in tl.unplaced[0].problem
    kinds = [(j.before.name, j.kind, round(j.gap_s, 1)) for j in tl.junctions]
    assert kinds[1:] == [("cage01_20261201_100000.mp4", "normal", 0.0),
                         ("cage01_20261201_100002.mp4", "gap", 26.0),
                         ("cage01_20261201_100030.mp4", "overlap", -2.0)]
    assert [j.gap_s for j in tl.gaps()] == [pytest.approx(3598.0), pytest.approx(26.0)] and len(tl.overlaps()) == 1
    assert tl.locate(dt.datetime(2026, 12, 1, 10, 0, 3)) == (tl.files[2], pytest.approx(1.0))
    assert tl.locate(dt.datetime(2026, 12, 1, 10, 0, 10)) is None  # in the gap
    assert tl.recorded_s() == pytest.approx(10.0)


def test_newest_file_waits_until_settled(tmp_path):
    a = _video(tmp_path / "c_20261201_100000.mp4")
    b = _video(tmp_path / "c_20261201_100002.mp4")
    import time
    now = time.time()
    tl = scan_folder(tmp_path, now=now)
    assert [f.complete for f in tl.files] == [True, False]
    assert [f.path for f in tl.complete_files()] == [a]
    tl = scan_folder(tmp_path, now=now + 700, known={str(f.path): f for f in tl.files})
    assert [f.path for f in tl.complete_files()] == [a, b]


def test_study_round_trip_and_events(tmp_path):
    study = HomeCageStudy(name="CUS pilot", lights=LightSchedule("06:00", 12), cages=[
        Cage(name="cage01", folder="x", group="control",
             mice=[Mouse("m1", "shoulder patch"), Mouse("m2", "rump patch"), Mouse("m3", "two spots"),
                   Mouse("m4", "unmarked")])],
         events=[Event(start="2026-12-01 10:00", kind="cage_change", cage="cage01")])
    study.save(tmp_path)
    again = HomeCageStudy.load(tmp_path)
    assert again.to_dict() == study.to_dict()
    csv = tmp_path / "events.csv"
    csv.write_text("cage,start,end,kind,note\nall,2026-12-02 09:00,2026-12-02 10:00,stressor,tilted cage\n"
                   "cage01,03/12/2026 14:30,,weighing,\n", encoding="utf-8")
    ev = read_events_csv(csv)
    assert ev[0].cage == "" and ev[0].end == dt.datetime(2026, 12, 2, 10) and ev[1].start == dt.datetime(2026, 12, 3, 14, 30)
    again.events += ev
    assert [e.kind for e in again.events_for("cage01")] == ["cage_change", "stressor", "weighing"]
    bad = tmp_path / "bad.csv"
    bad.write_text("start,kind\nyesterday,stressor\n", encoding="utf-8")
    with pytest.raises(ValueError, match="row 2"):
        read_events_csv(bad)
    with pytest.raises(ValueError):
        Cage(name="c", mice=[Mouse("a"), Mouse("a")])
    with pytest.raises(ValueError):
        HomeCageStudy(bin_minutes=7)
