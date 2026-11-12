import zlib

import numpy as np
import pytest

from tests.conftest import read_number, sample_videos, write_numbered_video
from vole.video import (
    VideoError,
    VideoIndex,
    VideoReader,
    build_index,
    fingerprint,
    load_or_build_index,
)


def test_index_times_come_from_timestamps(numbered_video):
    path, times = numbered_video
    index = build_index(path)
    assert index.n_frames == len(times)
    np.testing.assert_allclose(index.time_s, times, atol=1e-6)
    report = index.timing()
    assert report.is_regular and report.n_gaps == 0
    assert report.measured_fps == pytest.approx(30, rel=1e-3)


def test_dropped_frames_show_as_gaps_not_as_shorter_video(tmp_path):
    path = tmp_path / "gappy.mp4"
    drop = (10, 11, 40, 75)  # one double gap and two single gaps
    times = write_numbered_video(path, n_frames=100, drop=drop)
    index = build_index(path)
    report = index.timing()
    np.testing.assert_allclose(index.time_s, times, atol=1e-6)
    assert report.n_gaps == 3
    assert report.missing_s == pytest.approx(4 / 30, abs=1e-6)
    assert report.longest_gap_s == pytest.approx(3 / 30, abs=1e-6)
    # frame / fps would say 99/30 s for the last frame; the truth is 103/30 s
    assert index.time_s[-1] == pytest.approx(103 / 30, abs=1e-6)


@pytest.mark.parametrize("b_frames", [0, 2])
def test_sequential_read_gives_every_frame_once_in_order(tmp_path, b_frames):
    path = tmp_path / "v.mp4"
    write_numbered_video(path, n_frames=90, b_frames=b_frames)
    with VideoReader(path) as reader:
        seen = [(i, read_number(img)) for i, img in reader.frames()]
    assert [i for i, _ in seen] == list(range(90))
    assert [n for _, n in seen] == list(range(90))


@pytest.mark.parametrize("b_frames", [0, 2])
def test_random_access_returns_exactly_the_requested_frame(tmp_path, b_frames):
    path = tmp_path / "v.mp4"
    write_numbered_video(path, n_frames=150, b_frames=b_frames, drop=(20, 21, 90))
    rng = np.random.default_rng(1)
    with VideoReader(path) as reader:
        for i in rng.permutation(150):
            assert read_number(reader.read(int(i))) == i
        # stepping forward and backward one frame at a time
        for i in list(range(40, 60)) + list(range(59, 39, -1)):
            assert read_number(reader.read(i)) == i


def test_frames_from_the_middle_and_formats(numbered_video):
    path, _ = numbered_video
    with VideoReader(path) as reader:
        got = [(i, read_number(img)) for i, img in reader.frames(start=37, stop=52)]
        assert got == [(i, i) for i in range(37, 52)]
        assert reader.read(5, "gray").shape == (120, 160)
        assert reader.read(5, "rgb").shape == (120, 160, 3)
        assert reader.read(5, "bgr").shape == (120, 160, 3)
        with pytest.raises(IndexError):
            reader.read(10_000)
        with pytest.raises(ValueError):
            reader.read(5, "cmyk")


def test_read_at_time_uses_real_time(tmp_path):
    path = tmp_path / "gappy.mp4"
    write_numbered_video(path, n_frames=60, drop=(10, 11, 12))
    with VideoReader(path) as reader:
        # at 0.40 s, tick 12 would be showing; ticks 10-12 are missing, so frame 9 is on screen
        i, img = reader.read_at_time(0.40)
        assert i == 9 and read_number(img) == 9
        i, _ = reader.read_at_time(13 / 30 + 1e-9)
        assert i == 10


def test_index_cache_round_trip(numbered_video, tmp_path):
    path, _ = numbered_video
    cache = tmp_path / "cache"
    a = load_or_build_index(path, cache)
    assert len(list(cache.glob("*.npz"))) == 1
    b = load_or_build_index(path, cache)
    np.testing.assert_array_equal(a.pts, b.pts)
    np.testing.assert_array_equal(a.keyframe, b.keyframe)
    assert (a.time_base, a.width, a.height, a.codec, a.fingerprint) == (
        b.time_base, b.width, b.height, b.codec, b.fingerprint)
    assert isinstance(b, VideoIndex)


def test_fingerprint_changes_with_content(tmp_path):
    p1, p2 = tmp_path / "a.mp4", tmp_path / "b.mp4"
    write_numbered_video(p1, n_frames=30)
    write_numbered_video(p2, n_frames=31)
    assert fingerprint(p1) == fingerprint(p1)
    assert fingerprint(p1) != fingerprint(p2)


def test_clear_errors(tmp_path):
    with pytest.raises(VideoError, match="not found"):
        build_index(tmp_path / "missing.mp4")
    junk = tmp_path / "junk.mp4"
    junk.write_bytes(b"this is not a video" * 100)
    with pytest.raises(VideoError):
        build_index(junk)


# ---------------------------------------------------------------- the owner's sample videos

def _crc(img: np.ndarray) -> int:
    return zlib.crc32(img[::8, ::8].tobytes())


@pytest.mark.samples
@pytest.mark.slow
@pytest.mark.parametrize("video", sample_videos(), ids=lambda p: p.stem[:22])
def test_sample_video_exact_frames(video):
    """Every frame decodes once in order, and 200 random seeks each return the exact frame."""
    index = build_index(video)
    with VideoReader(video, index) as reader:
        crcs = np.full(index.n_frames, -1, np.int64)
        order = []
        for i, img in reader.frames():
            crcs[i] = _crc(img)
            order.append(i)
        assert order == list(range(index.n_frames)), "sequential read skipped or reordered frames"
        rng = np.random.default_rng(0)
        targets = rng.integers(0, index.n_frames, 200)
        wrong = [int(i) for i in targets if _crc(reader.read(int(i))) != crcs[i]]
        assert not wrong, f"{len(wrong)} of 200 seeks returned the wrong frame: {wrong[:10]}"


@pytest.mark.samples
def test_sample_video_timing_matches_what_was_measured_by_hand():
    """Dropped-frame figures recorded in docs/notes/time-comes-from-frame-timestamps.md."""
    expected = {
        "YMaze_MIR369": (14442, 464, 15.47),
        "YMaze_MIR370": (14389, 479, 15.97),
        "YMaze_MIR372": (14461, 419, 13.97),
        "TST_MIR357-360": (10959, 7, 0.23),
        "TST_MIR361-364": (10728, 91, 3.03),
        "TST_MIR365-368": (10732, 85, 2.83),
        "EPM_MIR369": (9943, 0, 0.0),
    }
    videos = {p.stem: p for p in sample_videos()}
    if not videos:
        pytest.skip("sample videos not present")
    for prefix, (n_frames, n_gaps, missing_s) in expected.items():
        path = next(p for stem, p in videos.items() if stem.startswith(prefix))
        report = build_index(path).timing()
        assert report.n_frames == n_frames
        assert report.n_gaps == n_gaps
        assert report.missing_s == pytest.approx(missing_s, abs=0.01)
