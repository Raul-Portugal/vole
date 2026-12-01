"""The Check step's gallery: close-ups on the animal, worst videos first, filters, the large view."""

from __future__ import annotations

import numpy as np
from PySide6.QtGui import QImage

from vole.app.page_check import (
    CheckedFrame,
    FrameViewer,
    filtered,
    order_worst_first,
    summary_words,
    zoom_on_animal,
)


def _frame(video: str, t: float, found: bool = True, hand: bool = False) -> CheckedFrame:
    img = QImage(64, 48, QImage.Format.Format_RGB888)
    img.fill(0)
    return CheckedFrame(int(t * 30), t, found, hand, img, video=video)


def test_zoom_is_centred_on_the_animal_and_padded_at_edges():
    maze = np.zeros((100, 200, 3), np.uint8)
    maze[40:60, 140:160] = 255  # the animal, in picture pixels
    out = zoom_on_animal(maze, crop_origin=(10, 20), scale=0.5, centre=(310, 120), size_px=80, out=40)
    # the video point (310, 120) is picture (150, 50): the white square fills the middle of the close-up
    assert out.shape == (40, 40, 3)
    assert out[20, 20].min() == 255 and out[2, 2].max() == 0
    edge = zoom_on_animal(maze, (0, 0), 1.0, (0.0, 0.0), 40, out=40)  # at the corner: black beyond the picture
    assert edge.shape == (40, 40, 3) and edge[0, 0].max() == 0
    nowhere = zoom_on_animal(maze, (0, 0), 1.0, None, 40, out=40)  # not found: the middle of the maze
    assert nowhere.shape == (40, 40, 3)


def test_worst_video_first_and_filters():
    frames = [_frame("a.mp4", 1), _frame("a.mp4", 2), _frame("b.mp4", 2, found=False), _frame("b.mp4", 1),
              _frame("c.mp4", 1, hand=True)]
    ordered = order_worst_first(frames)
    assert [c.video for c in ordered] == ["b.mp4", "b.mp4", "c.mp4", "a.mp4", "a.mp4"]
    assert [c.time_s for c in ordered[:2]] == [1, 2]  # time order within a video
    assert [c.video for c in filtered(frames, 1)] == ["b.mp4"]
    assert [c.video for c in filtered(frames, 2)] == ["c.mp4"]
    text = summary_words(frames)
    assert text.startswith("Animal found in 4 of 5 frames (3 videos).") and "Missed in: b.mp4." in text


def test_viewer_steps_through_the_frames(qapp):
    frames = [_frame("a.mp4", t) for t in (1, 2, 3)]
    v = FrameViewer(frames, 1)
    assert v.counter.text() == "2 of 3"
    v.step(1)
    v.step(1)  # stops at the last
    assert v.counter.text() == "3 of 3" and not v.next_button.isEnabled()
    v.step(-5)
    assert v.at == 0 and not v.prev_button.isEnabled()


def test_summary_says_when_the_animal_is_found_by_how_it_looks():
    from types import SimpleNamespace

    from vole.app.page_check import finder_words

    frames = [SimpleNamespace(found=True, foreign_object=False, n_compartments=0, video="a.mp4", finder="learned",
                              seen_length_cm=None)]
    assert "found by how it looks" in summary_words(frames)
    frames[0].finder = "brightness"
    assert finder_words(frames) == ""
