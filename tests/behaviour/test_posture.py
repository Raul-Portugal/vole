"""Posture and gait from top-view pose points (docs/PARITY.md section 12, D5)."""

from __future__ import annotations

import numpy as np
import pytest

from vole.behaviour.posture import exported_values, gait, posture_measures, posture_signals
from vole.tracks import FrameState, Tracks

NAMES = ["body_centre", "nose", "tail_base", "neck", "mouse_center", "left_hip", "right_hip", "left_midside",
         "right_midside"]


def walking_mouse(stride_hz: float = 4.5, seconds: float = 120.0, fps: float = 25.0, length: float = 60.0,
                  speed_bl: float = 2.5, seed: int = 0, bend_deg: float = 0.0) -> Tracks:
    """A mouse that walks straight across a large floor for 4 s, rests 4 s, and so on; while walking its nose sways
    sideways and its hips swing fore and aft at ``stride_hz``; tracking jitter of 0.5 px everywhere."""
    rng = np.random.default_rng(seed)
    t = np.arange(0, seconds, 1 / fps)
    walking = (t % 8) < 4
    v = np.where(walking, speed_bl * length, 0.0)
    heading = np.repeat(rng.uniform(0, 2 * np.pi, int(seconds // 8) + 1), int(8 * fps))[: len(t)]
    pos = np.cumsum(np.stack([np.cos(heading) * v, np.sin(heading) * v], 1) / fps, 0)
    d = np.stack([np.cos(heading), np.sin(heading)], 1)
    side = np.stack([-d[:, 1], d[:, 0]], 1)
    phase = 2 * np.pi * stride_hz * t
    sway = np.where(walking, 0.04 * length * np.sin(phase), 0.0)
    swing = np.where(walking, 0.05 * length * np.sin(phase + 0.5), 0.0)
    b = np.radians(bend_deg) / 2  # head turned by bend_deg relative to the back half
    front = np.stack([np.cos(heading + b), np.sin(heading + b)], 1)
    back = np.stack([np.cos(heading - b), np.sin(heading - b)], 1)
    pts = {
        "mouse_center": pos,
        "neck": pos + 0.3 * length * front,
        "nose": pos + 0.5 * length * front + sway[:, None] * side,
        "tail_base": pos - 0.5 * length * back,
        "left_hip": pos - 0.3 * length * back + 0.18 * length * side + swing[:, None] * d,
        "right_hip": pos - 0.3 * length * back - 0.18 * length * side - swing[:, None] * d,
        "left_midside": pos + 0.2 * length * side,
        "right_midside": pos - 0.2 * length * side,
    }
    pts["body_centre"] = pts["mouse_center"]
    tr = Tracks.empty(t, keypoints=NAMES)
    for n, p in pts.items():
        tr.position[:, 0, tr.keypoint_index(n)] = p + rng.normal(0, 0.5, p.shape)
        tr.confidence[:, 0, tr.keypoint_index(n)] = 0.95
    tr.state[:, 0] = FrameState.GOOD
    tr.length[:, 0] = length
    return tr


@pytest.mark.parametrize("hz", [3.5, 4.5, 6.0])
def test_stride_frequency_is_the_sway_rhythm(hz: float) -> None:
    g = gait(walking_mouse(stride_hz=hz))
    assert g["stride_hz"] == pytest.approx(hz, abs=0.25)
    assert g["stride_length_bl"] == pytest.approx(g["walking_speed_bl_s"] / g["stride_hz"], rel=0.01)
    assert g["walking_speed_bl_s"] == pytest.approx(2.5, rel=0.1)
    assert g["walk_windows"] >= 20 and g["rest_windows"] >= 20 and g["peak_contrast"] > 2


def test_no_stride_without_straight_walking() -> None:
    tr = walking_mouse()
    tr.position[:, 0] = tr.position[0, 0]  # never moves
    g = gait(tr)
    assert g["stride_hz"] is None and "windows of straight walking" in g["why"]
    tr2 = Tracks.empty(tr.time_s)  # no pose points
    assert "neck" in gait(tr2)["why"] and posture_measures(tr2)["available"] is False


def test_spine_bend_sign_and_stretch() -> None:
    straight = posture_signals(walking_mouse(bend_deg=0.0))
    bent = posture_signals(walking_mouse(bend_deg=30.0))
    assert np.nanmedian(np.abs(straight["spine_bend"])) < 3
    # +30 degrees in image coordinates (y down) turns the head to the animal's right: negative by convention
    assert np.nanmedian(bent["spine_bend"]) == pytest.approx(-30, abs=3)
    assert np.nanmedian(straight["body_stretch"]) == pytest.approx(1.0, abs=0.01)
    assert np.nanmedian(straight["body_width"]) == pytest.approx(0.4, abs=0.02)


def test_measures_respect_the_analysis_window() -> None:
    tr = walking_mouse(seconds=120)
    whole = posture_measures(tr)
    half = posture_measures(tr, window_s=(0.0, 60.0))
    assert half["gait"]["walk_windows"] < whole["gait"]["walk_windows"]
    vals = exported_values(whole)
    assert vals["gait.stride_hz"] == pytest.approx(4.5, abs=0.25)
    assert vals["spine_bend_deg_median"] is not None and "_windows" not in whole["gait"]
