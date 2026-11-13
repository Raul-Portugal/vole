"""The two-minute check: which frames are shown, and what the user's answers add up to."""

import numpy as np
import pytest

from vole.arena import plus_maze
from vole.tracks import FrameState, Tracks
from vole.validation import (
    CANNOT_TELL,
    DOUBTFUL,
    NO_ANIMAL,
    POSITION,
    RANDOM,
    Answer,
    choose_check_frames,
    summarise,
    words,
)


def make_tracks(n: int = 3000) -> Tracks:
    """100 s at 30 frames per second, numbered from 50; the animal sits in the right open arm of
    a plus maze at (400, 240). Two doubtful stretches and one not-found stretch."""
    t = Tracks.empty(np.arange(n) / 30.0, frame=np.arange(n) + 50)
    t.position[:, 0, 0] = [400.0, 240.0]
    t.state[:] = FrameState.GOOD
    t.length[:] = 45.0
    t.state[600:620] = FrameState.DOUBTFUL
    t.state[1500:1510] = FrameState.DOUBTFUL
    t.state[2400:2430] = FrameState.NOT_FOUND
    t.position[2400:2430] = np.nan
    return t


ARENA = plus_maze((320, 240), 150, 30, arm_length_cm=30)  # 5 px per cm; open arms left and right


def test_random_frames_cover_the_window_evenly_and_doubtful_ones_come_from_separate_stretches():
    t = make_tracks()
    picks = choose_check_frames(t, (10.0, 90.0), n_random=20, n_doubtful=10, seed=3)
    random = [p.frame for p in picks if p.reason == RANDOM]
    doubtful = [p.frame for p in picks if p.reason == DOUBTFUL]
    assert len(random) == 20
    times = (np.array(random) - 50) / 30.0
    assert times.min() >= 10.0 and times.max() < 90.0
    # one per 4-second stretch of the 80-second window
    assert sorted(set(((times - 10.0) // 4.0).astype(int))) == list(range(20))
    # three stretches exist, so three doubtful frames, one from each
    rows = np.array(doubtful) - 50
    assert len(rows) == 3
    assert sum(600 <= r < 620 for r in rows) == 1 and sum(1500 <= r < 1510 for r in rows) == 1
    assert sum(2400 <= r < 2430 for r in rows) == 1
    assert [p.frame for p in picks] == sorted(p.frame for p in picks)
    assert len({p.frame for p in picks}) == len(picks)


def test_the_same_seed_gives_the_same_frames_and_another_seed_gives_others():
    t = make_tracks()
    a = choose_check_frames(t, (0.0, 100.0), seed=7)
    assert a == choose_check_frames(t, (0.0, 100.0), seed=7)
    assert a != choose_check_frames(t, (0.0, 100.0), seed=8)


def test_frames_outside_the_window_are_never_shown():
    t = make_tracks()
    picks = choose_check_frames(t, (30.0, 40.0), n_random=20, n_doubtful=10, seed=0)
    rows = np.array([p.frame for p in picks]) - 50
    assert ((rows >= 900) & (rows < 1200)).all()
    assert all(p.reason == RANDOM for p in picks)  # no doubtful stretch lies in this window
    assert choose_check_frames(t, (500.0, 600.0)) == []


def test_summary_by_hand():
    t = make_tracks()
    answers = [
        Answer(60, RANDOM, POSITION, 403.0, 244.0),  # 5 px away, same zone
        Answer(70, RANDOM, POSITION, 400.0, 250.0),  # 10 px
        Answer(80, RANDOM, POSITION, 415.0, 240.0),  # 15 px
        Answer(90, RANDOM, NO_ANIMAL),  # the tracker has a position: reported where there is none
        Answer(100, RANDOM, CANNOT_TELL),
        Answer(2460, RANDOM, POSITION, 400.0, 240.0),  # row 2410: not found by the tracker: missed
        Answer(2465, RANDOM, NO_ANIMAL),  # both agree there is no animal
        Answer(650, DOUBTFUL, POSITION, 400.0, 220.0),  # 20 px
    ]
    s = summarise(t, ARENA, answers)
    g = s[RANDOM]
    assert (g["n_shown"], g["n_cannot_tell"], g["n_both"]) == (7, 1, 3)
    assert (g["n_missed"], g["n_false"], g["n_agree_absent"]) == (1, 1, 1)
    assert g["error_px"]["median"] == pytest.approx(10.0)
    assert g["error_px"]["max"] == pytest.approx(15.0)
    assert g["error_cm"]["median"] == pytest.approx(2.0)  # 5 px per cm
    assert g["error_body_lengths"]["median"] == pytest.approx(10.0 / 45.0)
    assert g["zone"] == {"n_compared": 3, "n_same": 3, "n_different": 0, "n_different_near_line": 0}
    assert s[DOUBTFUL]["error_px"]["median"] == pytest.approx(20.0)
    assert len(s["frames"]) == 8 and s["frames"][0]["time_s"] == pytest.approx(10 / 30.0)
    # 2 cm median is over the 0.5 cm aim; one false report; one of six judged missed (> 5%)
    assert len(s["attention"]) == 3
    text = words(s)
    assert "median 2.00 cm" in text and "3 of 3" in text and "nan" not in text.lower()


def test_zone_disagreement_near_a_line_is_told_apart_from_a_clear_one():
    t = make_tracks(300)
    # the centre square spans x 305-335; the right open arm starts at x = 335
    t.position[:, 0, 0] = [338.0, 240.0]  # tracker: just inside the open arm
    near = Answer(60, RANDOM, POSITION, 332.0, 240.0)  # user: just inside the centre, 3 px from the line
    s = summarise(t, ARENA, [near])
    assert s[RANDOM]["zone"] == {"n_compared": 1, "n_same": 0, "n_different": 1, "n_different_near_line": 1}
    assert s["frames"][0]["zone_clicked"] == "centre" and s["frames"][0]["zone_tracked"].startswith("open")
    t.position[:, 0, 0] = [320.0, 300.0]  # tracker: well down a closed arm
    far = Answer(60, RANDOM, POSITION, 420.0, 240.0)  # user: well inside the open arm
    s = summarise(t, ARENA, [far])
    assert s[RANDOM]["zone"]["n_different"] == 1 and s[RANDOM]["zone"]["n_different_near_line"] == 0
    assert any("different" in line and "zones" in line for line in s["attention"])


def test_a_good_check_raises_nothing_and_an_empty_one_says_so():
    t = make_tracks()
    good = [Answer(60 + 10 * i, RANDOM, POSITION, 401.0, 241.0) for i in range(20)]
    s = summarise(t, ARENA, good)
    assert s["attention"] == []
    assert s[RANDOM]["error_cm"]["median"] == pytest.approx(np.hypot(1, 1) / 5)
    empty = summarise(t, ARENA, [])
    assert empty["attention"] and "not been checked" in words(empty)


def test_answers_round_trip_as_plain_data():
    a = Answer(60, RANDOM, POSITION, 1.5, 2.5)
    assert Answer.from_dict(a.to_dict()) == a
