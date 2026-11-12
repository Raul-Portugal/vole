"""Shared test helpers."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
SAMPLES_DIR = REPO / "20261012"


def sample_videos() -> list[Path]:
    """The owner's sample videos, if present on this machine."""
    return sorted(SAMPLES_DIR.glob("*/*.mp4")) if SAMPLES_DIR.exists() else []


def numbered_frame(i: int, width: int = 160, height: int = 120) -> np.ndarray:
    """A grey picture that encodes the number ``i`` as 16 black/white blocks, so a decoded
    frame can be identified with certainty."""
    img = np.full((height, width), 128, np.uint8)
    bw, bh = width // 8, height // 4
    for bit in range(16):
        r, c = divmod(bit, 8)
        value = 235 if (i >> bit) & 1 else 20
        img[r * bh : (r + 1) * bh, c * bw : (c + 1) * bw] = value
    return img


def read_number(img: np.ndarray) -> int:
    """Recover the number drawn by :func:`numbered_frame`."""
    if img.ndim == 3:
        img = img.mean(axis=2)
    height, width = img.shape
    bw, bh = width // 8, height // 4
    n = 0
    for bit in range(16):
        r, c = divmod(bit, 8)
        block = img[r * bh + 3 : (r + 1) * bh - 3, c * bw + 3 : (c + 1) * bw - 3]
        if block.mean() > 128:
            n |= 1 << bit
    return n


def write_numbered_video(
    path: Path,
    n_frames: int = 120,
    fps: int = 30,
    drop: tuple[int, ...] = (),
    b_frames: int = 0,
    gop: int = 12,
    width: int = 160,
    height: int = 120,
) -> np.ndarray:
    """Write a test video whose k-th stored frame shows the number k.

    ``drop`` lists capture ticks that are missing, leaving real gaps in the timestamps.
    Returns the time in seconds of each stored frame.
    """
    ticks = [t for t in range(n_frames + len(drop)) if t not in set(drop)][:n_frames]
    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate=fps)
        stream.width, stream.height = width, height
        stream.pix_fmt = "yuv420p"
        stream.codec_context.time_base = Fraction(1, fps)
        stream.codec_context.gop_size = gop
        stream.codec_context.max_b_frames = b_frames
        stream.codec_context.options = {"qscale": "2"}
        for k, tick in enumerate(ticks):
            frame = av.VideoFrame.from_ndarray(numbered_frame(k, width, height), format="gray")
            frame = frame.reformat(format="yuv420p")
            frame.pts = tick
            frame.time_base = Fraction(1, fps)
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    return (np.array(ticks) - ticks[0]) / fps


@pytest.fixture
def numbered_video(tmp_path):
    path = tmp_path / "numbered.mp4"
    times = write_numbered_video(path)
    return path, times
