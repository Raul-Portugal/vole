"""Behaviour features, bouts and rules on scripted tracks with known answers."""

import numpy as np
import pytest

from vole.arena import Arena
from vole.behaviour.bouts import bouts_from_flags, flags_from_bouts, match_bouts, moment_kappa
from vole.behaviour.features import frame_features, time_grid, windowed
from vole.behaviour.rules import Grooming, NoseBeyondFloor, StretchAttend, detect
from vole.tracks import FrameState, Outlines, Tracks

BODY = 40.0  # px, length of the drawn body


def _ellipse(cx: float, cy: float, length: float, width: float, angle: float = 0.0) -> np.ndarray:
    t = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    x, y = length / 2 * np.cos(t), width / 2 * np.sin(t)
    c, s = np.cos(angle), np.sin(angle)
    return np.c_[cx + c * x - s * y, cy + s * x + c * y]


def _tracks(n: int = 300, fps: float = 30.0, speed_px_s=None, width=None, nose_out=None,
            motion=None, drop=None) -> Tracks:
    """One animal facing +x along y = 100 inside a 400x200 floor (x 0..400)."""
    time_s = np.arange(n) / fps
    if drop is not None:
        time_s = np.delete(time_s, drop)
        n = len(time_s)
    tr = Tracks.empty(time_s)
    tr.attrs["video"] = {"width": 500, "height": 300}
    speed = np.zeros(n) if speed_px_s is None else np.broadcast_to(speed_px_s, n)
    x = 100 + np.concatenate([[0], np.cumsum(speed[1:] * np.diff(time_s))])
    w = np.full(n, BODY / 2) if width is None else np.broadcast_to(width, n)
    polys = []
    for t in range(n):
        tr.position[t, 0, 0] = (x[t], 100)
        reach = 0.0 if nose_out is None else nose_out[t]
        tr.position[t, 0, 1] = (x[t] + BODY / 2 + reach, 100)
        tr.position[t, 0, 2] = (x[t] - BODY / 2, 100)
        tr.length[t, 0], tr.width[t, 0] = BODY, w[t]
        tr.area[t, 0] = np.pi * BODY * w[t] / 4
        tr.orientation[t, 0] = 0.0
        tr.state[t, 0] = FrameState.GOOD
        polys.append([_ellipse(x[t], 100, BODY, w[t])])
    tr.outlines = Outlines.from_polygons(polys)
    if motion is not None:
        tr.signals["body_motion"] = np.asarray(motion, np.float32).reshape(-1, 1)
    return tr


FLOOR = Arena("box", {"floor": np.array([[0, 0], [400, 0], [400, 200], [0, 200]], float)}, px_per_cm=4.0)


def test_grid_uses_timestamps_and_leaves_gaps():
    t = np.r_[np.arange(30) / 30, 2.0 + np.arange(30) / 30]  # a 1-s hole in the recording
    grid, rows = time_grid(t)
    assert abs(grid[1] - grid[0] - 1 / 30) < 1e-9
    hole = (grid > 1.0) & (grid < 1.95)
    assert (rows[hole] == -1).all()
    assert (rows[(grid < 0.97) | (grid >= 2.0)] >= 0).all()


def test_speed_is_in_body_lengths_per_second_and_shape_is_measured():
    ft = frame_features(_tracks(speed_px_s=80.0), 0, FLOOR)
    assert np.nanmedian(ft.column("speed")) == pytest.approx(2.0, rel=1e-3)  # 80 px/s, 40 px body
    assert np.nanmedian(ft.column("elongation")) == pytest.approx(2.0, rel=1e-3)
    assert np.nanmedian(ft.column("eccentricity")) == pytest.approx(np.sqrt(1 - 0.25), abs=0.01)
    assert ft.px_per_cm == 4.0


def test_missing_frames_stay_missing():
    tr = _tracks()
    tr.state[100:130, 0] = FrameState.NOT_FOUND
    tr.position[100:130] = np.nan
    ft = windowed(frame_features(tr, 0, FLOOR))
    lost = ~ft.known
    assert lost.sum() == 30
    assert np.isnan(ft.values[lost]).all()
    assert np.isfinite(ft.column("length")[~lost]).all()


def test_window_statistics():
    ft = windowed(frame_features(_tracks(speed_px_s=np.r_[np.zeros(150), np.full(150, 40.0)]), 0, FLOOR))
    m = ft.column("speed@1s:mean")
    assert m[30] == pytest.approx(0.0, abs=1e-6) and m[250] == pytest.approx(1.0, rel=1e-3)
    assert ft.column("speed@1s:max")[140] == pytest.approx(1.0, rel=1e-3)  # the window reaches ahead


def test_nose_beyond_the_floor_is_a_head_dip():
    reach = np.zeros(300)
    reach[100:160] = 10.0  # the animal sits at x 100; push it to the edge instead
    tr = _tracks(nose_out=reach)
    tr.position[:, 0, :, 0] += 260  # body centre at x 360, nose at 380 (+10 beyond 400 during the dip)
    for t in range(tr.n_frames):
        tr.outlines.points[tr.outlines.offsets[t]:tr.outlines.offsets[t + 1], 0] += 260
    reach[100:160] = 30.0
    tr.position[:, 0, 1, 0] = 380 + reach
    ft = frame_features(tr, 0, FLOOR)
    assert np.nanmax(ft.column("nose_beyond_floor")) == pytest.approx(10 / BODY, abs=0.03)
    res = detect(ft, NoseBeyondFloor())
    assert len(res["bouts"]) == 1
    a, b = res["bouts"][0]
    assert a == pytest.approx(100 / 30, abs=0.1) and b == pytest.approx(160 / 30, abs=0.1)


def test_stretch_attend_needs_slow_and_long():
    width = np.full(300, BODY / 2)
    width[60:120] = BODY / 4  # stretched: eccentricity 0.97
    ft = frame_features(_tracks(width=width), 0, FLOOR)
    bouts = detect(ft, StretchAttend())["bouts"]
    assert len(bouts) == 1 and bouts[0][1] - bouts[0][0] == pytest.approx(2.0, abs=0.15)
    fast = frame_features(_tracks(width=width, speed_px_s=4.0 * 20), 0, FLOOR)  # 20 cm/s
    assert detect(fast, StretchAttend())["bouts"] == []


def test_grooming_rule_and_missing_signal():
    width = np.full(300, BODY / 1.4)
    motion = np.zeros(300)
    motion[90:240] = 2.0
    ft = frame_features(_tracks(width=width, motion=motion), 0, FLOOR)
    bouts = detect(ft, Grooming(min_body_motion=1.0))["bouts"]
    assert len(bouts) == 1 and bouts[0][0] == pytest.approx(3.0, abs=0.6)
    with pytest.raises(ValueError, match="body_motion"):
        detect(frame_features(_tracks(width=width), 0, FLOOR), Grooming(min_body_motion=1.0))


def test_bouts_and_agreement():
    t = np.arange(100) / 10
    f = np.zeros(100, bool)
    f[10:20] = f[22:30] = f[50:52] = True
    assert bouts_from_flags(t, f, min_s=0.5, gap_s=0.25) == [(1.0, pytest.approx(3.0))]
    assert flags_from_bouts(t, [(1.0, 3.0)]).sum() == 20
    m = match_bouts([(0, 2), (5, 6), (8, 9)], [(1, 2.5), (5.8, 7), (8, 9)])
    assert (m["matched"], m["precision"], m["recall"]) == (2, 2 / 3, 2 / 3)
    assert moment_kappa(f, f) == 1.0


def test_behaviour_measures():
    from vole.behaviour.bouts import behaviour_measures

    m = behaviour_measures([(5.0, 15.0), (50.0, 70.0), (130.0, 200.0)], 10.0, 130.0)
    assert m["seconds"] == 25.0 and m["bouts"] == 2.0 and m["latency_s"] == 0.0
    assert m["longest_bout_s"] == 20.0 and m["mean_bout_s"] == 12.5
    assert m["seconds_per_minute"] == [25.0, 0.0]
    empty = behaviour_measures([], 0.0, 60.0)
    assert empty["latency_s"] == 60.0 and empty["bouts"] == 0.0 and np.isnan(empty["mean_bout_s"])
