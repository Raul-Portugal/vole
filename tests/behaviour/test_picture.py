"""Movement inside the animal's own cut-out, by region (docs/PARITY.md section 12, D4)."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np

from vole.behaviour.features import frame_features
from vole.behaviour.picture import SIGNALS, with_picture_signals
from vole.tracks import FrameState, Tracks


def _video(path: Path, n: int = 60, heading_deg: float = 30.0) -> np.ndarray:
    """A still grey mouse whose front end flickers (a grooming head) on a dark floor; returns its centre."""
    centre = np.array([160.0, 120.0])
    rng = np.random.default_rng(0)
    with av.open(str(path), "w") as out:
        s = out.add_stream("mpeg4", rate=25)
        s.width, s.height, s.pix_fmt = 320, 240, "yuv420p"
        s.time_base = Fraction(1, 25)
        s.options = {"qscale": "2"}
        for i in range(n):
            img = np.full((240, 320), 40, np.uint8)
            cv2.ellipse(img, (160, 120), (30, 12), heading_deg, 0, 360, 170, -1)
            a = np.radians(heading_deg)
            head = centre + 22 * np.array([np.cos(a), np.sin(a)])
            cv2.circle(img, (int(head[0]), int(head[1])), 7, int(rng.integers(60, 250)), -1)
            f = av.VideoFrame.from_ndarray(np.dstack([img] * 3), format="rgb24")
            f.pts = i
            for pkt in s.encode(f):
                out.mux(pkt)
        for pkt in s.encode():
            out.mux(pkt)
    return centre


def test_movement_is_found_where_the_picture_changes(tmp_path: Path) -> None:
    from vole.video.index import load_or_build_index

    v = tmp_path / "v.mp4"
    centre = _video(v)
    idx = load_or_build_index(v)
    tr = Tracks.empty(idx.time_s)
    tr.position[:, 0, tr.keypoint_index("body_centre")] = centre
    tr.orientation[:, 0] = np.radians(30.0)
    tr.length[:, 0] = 60.0
    tr.state[:, 0] = FrameState.GOOD
    tr.state[30, 0] = FrameState.NOT_FOUND
    tr.position[30, 0] = np.nan
    out = with_picture_signals(tr, v)
    assert set(SIGNALS) <= set(out.signals) and not set(SIGNALS) & set(tr.signals)  # a copy; the input untouched
    front = np.nanmean(out.signals["motion_front_left"][:, 0] + out.signals["motion_front_right"][:, 0])
    rear = np.nanmean(out.signals["motion_rear_left"][:, 0] + out.signals["motion_rear_right"][:, 0])
    assert front > 5 * rear
    assert np.isnan(out.signals["motion_front_left"][:3, 0]).all()  # nothing 0.1 s earlier to compare with
    assert np.isnan(out.signals["motion_front_left"][30, 0])  # not found
    assert np.isnan(out.signals["motion_front_left"][31, 0])  # the gap: nothing to compare with yet
    ft = frame_features(out)
    assert "picture" in ft.tiers and "motion_front_left" in ft.names
