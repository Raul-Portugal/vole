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


@pytest.fixture(scope="session")
def tst_drawn_video(tmp_path_factory):
    """Two compartments on a cream background: a dark 'mouse' hung in the left one from frame
    15 (the empty compartment must show in a tenth of the video) that struggles (changes shape) for 3 s then hangs still, and one hung in the right one
    from frame 30 that stays still, red tape above both. 10 frames per second, 12 s, 160 x 120.
    Named like the owner's files, so the animal names come from the file name (M01, M02)."""
    folder = tmp_path_factory.mktemp("tst")
    path = folder / "TST_M01-02_test.mp4"
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=Fraction(10))
        stream.width, stream.height = 160, 120
        stream.pix_fmt = "yuv420p"
        stream.codec_context.qmin = stream.codec_context.qmax = 2
        stream.codec_context.max_b_frames = 0
        for k in range(120):
            img = np.full((120, 160, 3), (190, 215, 225), np.uint8)
            img[:, 78:82] = (60, 80, 100)
            if k >= 15:
                img[5:40, 37:41] = (30, 30, 200)
                if k < 40:  # struggling: the body grows and shrinks
                    w = 6 + 5 * (k % 2)
                    img[40:90, 39 - w:39 + w] = (25, 25, 25)
                else:
                    img[40:90, 31:47] = (25, 25, 25)
            if k >= 30:
                img[5:40, 118:122] = (30, 30, 200)
                img[40:90, 112:128] = (25, 25, 25)
            frame = av.VideoFrame.from_ndarray(img, format="bgr24").reformat(format="yuv420p")
            frame.pts = k
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return path


@pytest.fixture
def numbered_video(tmp_path):
    path = tmp_path / "numbered.mp4"
    times = write_numbered_video(path)
    return path, times
