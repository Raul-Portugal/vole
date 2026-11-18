"""The Check step notices an animal length set far from the animal's (the tracker's size limits are
relative to it, so a length about twice the animal's loses the animal)."""

from __future__ import annotations

from vole.tracking.classical.tracker import FramePreview, length_mismatch


def frames(*lengths):
    return [FramePreview(frame=i, time_s=float(i), found=True, foreign_object=False, seen_length_cm=x)
            for i, x in enumerate(lengths)]


def test_a_length_near_the_animals_is_accepted():
    seen = frames(8.9, 9.5, 8.5, 10.3, 9.4, 9.1)  # the owner's first plus-maze video
    assert length_mismatch(seen, 9.0) is None
    assert length_mismatch(seen, 14.0) is None  # still tracked (98.5% found)


def test_a_length_far_off_either_way_is_noticed():
    seen = frames(8.9, 9.5, 8.5, 10.3, 9.4, 9.1)
    assert abs(length_mismatch(seen, 18.0) - 9.25) < 0.01  # found in 31% of frames at 18 cm
    assert length_mismatch(seen, 4.0) is not None


def test_too_few_frames_or_no_estimate_says_nothing():
    assert length_mismatch(frames(9.0, 9.0), 25.0) is None
    assert length_mismatch(frames(None, None, None, None), 25.0) is None


def test_the_check_step_says_it_in_words(qapp):
    from PySide6.QtGui import QImage

    from vole.app.page_check import CheckedFrame, summary_words

    checked = [CheckedFrame(i, float(i), False, False, QImage(), seen_length_cm=9.5) for i in range(6)]
    text = summary_words(checked, length_cm=20.0)
    assert "looks about 10 cm long" in text and "set to 20 cm" in text
    assert "looks about" not in summary_words(checked, length_cm=10.0)
