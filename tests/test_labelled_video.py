"""A copy of a video with the analysis drawn on it (second review, 2026-11-24)."""

from __future__ import annotations

import av
import numpy as np

from vole.labelled_video import ANIMAL_BGR, Label, draw_frame, write_labelled_video
from vole.tracks.model import FrameState, Tracks


def _tracks(time_s: np.ndarray, frame: np.ndarray) -> Tracks:
    tr = Tracks.empty(time_s, frame=frame, keypoints=["body_centre", "nose", "tail_base", "left_ear"],
                      individuals=["A", "B"])
    for i, (x, y) in enumerate([(30.0, 30.0), (90.0, 60.0)]):
        tr.position[:, i, 0] = (x, y)
        tr.position[:, i, 1] = (x + 15, y)
        tr.position[:, i, 2] = (x - 15, y)
        tr.position[:, i, 3] = (x + 8, y - 10)
        tr.state[:, i] = FrameState.GOOD
    return tr


def test_one_frame_is_drawn_for_every_animal():
    img = np.zeros((120, 160, 3), np.uint8)
    tr = _tracks(np.array([0.0]), np.array([0]))
    zones = {"left": np.array([[0, 0], [80, 0], [80, 120], [0, 120]], float)}
    draw_frame(img, tr, 0, zones=zones, filled=["left"], zone_bgr={"left": (0, 0, 255)},
               point_names=["nose", "left_ear"], labels=[Label(0.0, 1.0, "rearing", 1)], t=0.5)
    for i, (x, y) in enumerate([(30, 30), (90, 60)]):
        assert tuple(img[y, x]) == ANIMAL_BGR[i]  # each animal's body centre in its own colour
    assert img[100, 10, 2] > img[100, 150, 2]  # the zone it is in is tinted
    assert img[:, :, :].sum() > 0


def test_the_video_is_written_in_time_with_its_frames(numbered_video, tmp_path):
    from vole.video import build_index

    path, times = numbered_video
    index = build_index(path)
    tr = _tracks(index.time_s, np.arange(index.n_frames))
    out = write_labelled_video(path, tr, tmp_path / "labelled.mp4", point_names=["nose", "left_ear"],
                               labels=[Label(0.0, 1.0, "grooming", 0)], start_s=0.0, stop_s=1.0)
    assert out.is_file() and not (tmp_path / "labelled.writing.mp4").exists()
    with av.open(str(out)) as c:
        frames = list(c.decode(video=0))
    want = index.frame_at_time(1.0) + 1
    assert len(frames) == want
    t = np.array([f.time for f in frames])
    assert np.allclose(t - t[0], index.time_s[:want] - index.time_s[0], atol=0.002)


def test_an_unusable_encoder_falls_back(numbered_video, tmp_path, monkeypatch):
    from vole import labelled_video

    path, _ = numbered_video
    monkeypatch.setattr(labelled_video, "ENCODERS", ("no_such_encoder", "mpeg4"))
    from vole.video import build_index

    index = build_index(path)
    out = write_labelled_video(path, _tracks(index.time_s, np.arange(index.n_frames)), tmp_path / "b.mp4",
                               stop_s=0.5)
    with av.open(str(out)) as c:
        assert c.streams.video[0].codec_context.name == "mpeg4"


def test_a_stopped_video_is_not_kept(numbered_video, tmp_path):
    from vole.video import build_index

    path, _ = numbered_video
    index = build_index(path)
    out = write_labelled_video(path, _tracks(index.time_s, np.arange(index.n_frames)), tmp_path / "c.mp4",
                               should_stop=lambda: True)
    assert out is None and not list(tmp_path.glob("c*.mp4"))
