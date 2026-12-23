"""Results that could mislead, and videos that could not be read: section 3 of the third review
(docs/REVIEW-3.md), the parts below the application."""

from __future__ import annotations

import csv
import math
import struct
from dataclasses import replace

import av
import numpy as np
import pytest

from tests.conftest import numbered_frame, read_number
from vole.arena import Arena
from vole.arena.model import open_field
from vole.measures import compute_assay, forced_swim, freezing, tail_suspension
from vole.measures import open_field as open_field_test
from vole.methods import methods_text
from vole.tracks import FrameState, Tracks
from vole.video import VideoReader, build_index


def _walk(n: int = 100, fps: float = 10.0) -> Tracks:
    t = Tracks.empty(np.arange(n) / fps)
    t.state[:] = FrameState.GOOD
    t.position[:, 0, 0] = np.c_[np.linspace(60, 140, n), np.full(n, 100.0)]
    return t


# ---------------------------------------------------------------- one animal is one animal
def test_the_group_table_counts_animals_not_videos(tmp_path):
    from vole.export import write_group_table

    rows = [{"video": f"{i}.mp4", "animal": a, "subject": s, "group": "g", "treatment": "", "status": "done", "m": v}
            for i, (a, s, v) in enumerate([("M1", "M1", 0.0), ("M1", "M1", 10.0), ("M2", "M2", 20.0), ("3", "", 35.0)])]
    p = write_group_table(tmp_path / "t.csv", rows, ["m"])
    with open(p, encoding="utf-8-sig", newline="") as f:
        table = {r[0]: r[-1] for r in csv.reader(f)}
    assert float(table["mean of group"]) == 20.0 and table["n of group"] == "3"  # 5, 20 and 35
    assert float(table["SD of group"]) == 15.0


def test_patterns_are_compared_animal_by_animal():
    from tests.test_behaviour_discover import FLOOR, _animal
    from vole.behaviour.discover import DiscoverSettings, compare_groups, discover_patterns

    res = discover_patterns({f"{a}{k}": (_animal(3 * a + k, 0.2 + 0.1 * (a > 1)), FLOOR) for a in range(4) for k in range(2)},
                            DiscoverSettings(n_patterns=3, n_runs=2))
    groups = {k: "x" if int(k[0]) < 2 else "y" for k in res.subjects}
    videos = compare_groups(res, groups, permutations=50)
    animals = compare_groups(res, groups, permutations=50, animals={k: k[0] for k in groups})
    assert videos["groups"] == {"x": 4, "y": 4} and animals["groups"] == {"x": 2, "y": 2}
    assert animals["overall"]["min_p"] == pytest.approx(1 / 6)  # four animals in two pairs, not eight


# ---------------------------------------------------------------- distances that cannot be trusted
def test_a_slanted_camera_is_said_beside_distances():
    straight = open_field([[10, 10], [210, 10], [210, 210], [10, 210]], side_cm=40)
    slanted = open_field([[60, 10], [160, 10], [210, 210], [10, 210]], side_cm=40)
    assert straight.scale_spread() == pytest.approx(1.0)
    assert slanted.scale_spread() == pytest.approx(2 ** 1.5, rel=0.01)  # width x2 along depth: area scale x2^3
    assert Arena.from_dict(slanted.to_dict()).scale_spread() == pytest.approx(slanted.scale_spread(), rel=0.01)
    said = [" ".join(compute_assay(_walk(), a, open_field_test()).warnings) for a in (straight, slanted)]
    assert "slant" not in said[0] and "slant" in said[1]


def test_pixels_that_are_not_square_are_read_and_said(tmp_path):
    from fractions import Fraction

    p = tmp_path / "pal.mkv"
    with av.open(str(p), "w") as c:
        s = c.add_stream("mpeg4", rate=25)
        s.width, s.height, s.pix_fmt = 160, 120, "yuv420p"
        s.codec_context.sample_aspect_ratio = Fraction(16, 15)
        for i in range(5):
            c.mux(s.encode(av.VideoFrame.from_ndarray(numbered_frame(i), format="gray")))
        c.mux(s.encode(None))
    index = build_index(p)
    assert index.pixel_aspect == pytest.approx(16 / 15, abs=0.001)
    index.save(tmp_path / "i.npz")
    assert type(index).load(tmp_path / "i.npz").pixel_aspect == index.pixel_aspect
    t = _walk()
    t.attrs["video"] = index.about()
    arena = open_field([[10, 10], [210, 10], [210, 210], [10, 210]], side_cm=40)
    assert "not square" in " ".join(compute_assay(t, arena, open_field_test()).warnings)


# ---------------------------------------------------------------- undefined is not zero
@pytest.mark.parametrize("make", [tail_suspension, forced_swim, freezing])
def test_a_mouse_never_found_has_no_immobile_time(make):
    from vole.tracking.compartments import even_compartments

    t = Tracks.empty(np.arange(200) / 10.0)
    t.state[:] = FrameState.NOT_FOUND
    for name in ("changed_share", "changed_share_30", "changed_share_lagged", "flow_residual"):
        t.signals[name] = np.full((200, 1), np.nan, np.float32)
    t.attrs["trial_starts_s"] = [0.0]
    r = compute_assay(t, even_compartments(0, 0, 10, 10, 1), make())
    got = {m.id: r.values[m.id] for m in r.definition.measures if m.kind.startswith("immobile")}
    assert got and all(math.isnan(v) for v in got.values()), got


# ---------------------------------------------------------------- a threshold suggested from scoring
def test_the_threshold_in_use_is_always_a_candidate_and_a_mouse_without_scored_time_is_left_out():
    from tests.test_calibration import PATTERN, _mouse
    from vole.calibration import ScoredMouse, candidate_thresholds, suggest_threshold
    from vole.scoring import IMMOBILE, MOBILE

    assert 0.225 in candidate_thresholds("flow_residual", 0.225)
    rule = replace(forced_swim().immobility_rule, threshold=0.225)
    mice = [ScoredMouse("a", *(lambda t, lay, st: (t, 0, lay, st))(*_mouse(PATTERN))),
            ScoredMouse("b", *(lambda t, lay, st: (t, 0, lay, st))(*_mouse([(1, 0.6, MOBILE), (1, 0.1, IMMOBILE)] * 5)))]
    s = suggest_threshold(mice, rule)
    assert s is not None and s.n_mice == 1 and s.agree >= s.agree_current


# ---------------------------------------------------------------- entries, by hand and by software
def test_being_lost_inside_an_arm_is_no_new_entry():
    from vole.scoring import compare_layers, layer_onsets
    from vole.tracks import IntervalLayer

    auto = IntervalLayer("zones", "auto:zones", np.array([0.0, 4.0, 7.0, 10.0]), np.array([3.0, 6.0, 9.0, 20.0]),
                         ["centre", "open", "open", "open"], [""] * 4)
    assert layer_onsets(auto, "open", 0.0, 20.0) == [4.0]
    assert compare_layers(auto, auto, 0.0, 20.0)["labels"]["open"]["automatic_events"] == 1


# ---------------------------------------------------------------- the methods paragraph says what was done
def _tst_record(definition, rule: dict) -> dict:
    return {"version": "x", "video": {"width": 640, "height": 480}, "tracker": {"name": "compartments", "params": {}},
            "assay": definition.to_dict(), "arena": {}, "analysis": {"duration_s": 360.0, "immobility_rule": rule},
            "animals": [{"name": "m", "window_s": [0, 360], "quality": {"found_share": 1.0}}]}


def test_the_methods_paragraph_describes_the_rule_used_and_only_its_own_checks():
    d = tail_suspension()
    default = d.immobility_rule.to_dict()
    text = methods_text(_tst_record(d, default))
    assert "optical flow" in text and "8.2 s" in text and "chosen on the same mice" in text
    own = methods_text(_tst_record(d, {**default, "threshold": 0.4}))
    assert "below 0.4" in own and "8.2 s" not in own and "not Vole's default" in own
    old = methods_text(_tst_record(d, {**default, "signal": "changed_share", "threshold": 3.5}))
    assert "optical flow" not in old and "below 3.5" in old and "8.2 s" not in old
    hand = {"n_videos": 1, "labels": {"immobile": {"seconds": {"manual": [100.0], "automatic": [110.0], "bias": 10.0}}}}
    scored = methods_text(_tst_record(d, default), hand)
    assert "110 s against 100 s by hand" in scored and "not checked against scoring by hand" not in scored


def test_the_methods_paragraph_names_imported_points():
    from vole.pipeline import measure

    t = _walk()
    t.attrs.update(tracker="import:DeepLabCut", import_mapping={"body_centre": "spine"}, import_min_score=0.6,
                   import_frame_offset=2)
    arena = open_field([[10, 10], [210, 10], [210, 210], [10, 210]], side_cm=40)
    text = methods_text(measure("v.mp4", t, arena, open_field_test()).record)
    assert "results files of DeepLabCut" in text and "body centre from its point spine" in text and "2 frames" in text


# ---------------------------------------------------------------- reading videos
def _write_stream(path, b_frames: int, noise: int) -> None:
    rng = np.random.default_rng(0)
    with av.open(str(path), "w") as c:
        s = c.add_stream("mpeg2video", rate=25)
        s.width, s.height, s.pix_fmt, s.bit_rate = 160, 120, "yuv420p", 4_000_000
        s.codec_context.gop_size, s.codec_context.max_b_frames = 15, b_frames
        s.codec_context.thread_count = 1  # the same file on every computer
        for i in range(90):
            picture = numbered_frame(i).astype(int)
            if noise:
                picture += rng.integers(-noise, noise + 1, picture.shape)
            c.mux(s.encode(av.VideoFrame.from_ndarray(np.clip(picture, 0, 255).astype(np.uint8), format="gray")))
        c.mux(s.encode(None))


@pytest.mark.parametrize("b_frames", [0, 2])
def test_frames_sharing_a_packet_of_an_mpg_file_keep_their_time_to_one_frame(tmp_path, b_frames):
    """In a still, noiseless picture several frames fit in one packet of an .mpg file, and FFmpeg then gives two of
    them the same time. One may be left out; no other may be more than one frame off."""
    p = tmp_path / "still.mpg"
    _write_stream(p, b_frames, noise=0)
    with VideoReader(p) as r:
        assert r.n_frames >= 89
        seen = [(r.index.time_s[i], read_number(g)) for i, g in r.frames()]
    assert len({n for _, n in seen}) >= 89
    assert max(abs(t - n / 25) for t, n in seen) <= 1 / 25 + 1e-6


@pytest.mark.parametrize("ext", ["mpg", "ts", "mts"])
@pytest.mark.parametrize("b_frames", [0, 2])
def test_every_frame_of_a_program_or_transport_stream_is_read(tmp_path, ext, b_frames):
    p = tmp_path / f"v.{ext}"
    _write_stream(p, b_frames, noise=20)  # as a camera's picture: every frame larger than one packet
    with VideoReader(p) as r:
        assert r.n_frames == 90
        assert [read_number(g) for _, g in r.frames()] == list(range(90))
        for i in (0, 7, 14, 15, 44, 89, 3):
            assert read_number(r.read(i)) == i


def test_points_from_a_program_that_turned_a_phone_video_are_turned_back(tmp_path):
    from vole.pose.importers import import_pose_results

    p = tmp_path / "phone.mp4"
    with av.open(str(p), "w") as c:
        s = c.add_stream("mpeg4", rate=25)
        s.width, s.height, s.pix_fmt = 160, 120, "yuv420p"
        for i in range(12):
            c.mux(s.encode(av.VideoFrame.from_ndarray(numbered_frame(i), format="gray")))
        c.mux(s.encode(None))
    plain = p.read_bytes()
    where = plain.index(b"tkhd") + 4 + 4 + 20 + 16  # the display matrix
    spot = np.zeros((120, 160), np.uint8)
    spot[30:34, 100:104] = 255
    # the matrices phones write for a quarter turn either way and upside down, and the points as seen upright
    for matrix, turn in (((0, 65536, 0, -65536, 0, 0, 120 * 65536, 0, 1 << 30), -1),
                         ((0, -65536, 0, 65536, 0, 0, 0, 160 * 65536, 1 << 30), 1),
                         ((-65536, 0, 0, 0, -65536, 0, 160 * 65536, 120 * 65536, 1 << 30), 2)):
        turned = bytearray(plain)
        struct.pack_into(">9i", turned, where, *matrix)
        p.write_bytes(turned)
        import cv2

        cap = cv2.VideoCapture(str(p))  # what DeepLabCut reads the video with
        seen = cap.read()[1][:, :, 0].astype(float)
        cap.release()
        with VideoReader(p, build_index(p)) as r:
            stored = r.read(0).astype(float)
        assert np.abs(np.rot90(stored, turn) - seen).mean() < 5  # the turn assumed here is the one the program sees
        y, x = (v.mean() for v in np.nonzero(np.rot90(spot, turn)))
        f = tmp_path / "phoneDLC.csv"
        f.write_text("scorer,m,m,m\nbodyparts,bodycentre,bodycentre,bodycentre\ncoords,x,y,likelihood\n"
                     + "".join(f"{i},{x},{y},0.99\n" for i in range(12)))
        t = import_pose_results(f, p)
        assert t.point("body_centre")[5] == pytest.approx([101.5, 31.5], abs=0.6), turn
        assert "turned" in " ".join(t.attrs["import_notes"])


def test_a_fault_of_the_graphics_card_is_told_from_a_mistake():
    from vole.identity.learn import card_fault

    assert card_fault(RuntimeError("CUDA error: unknown error")) and not card_fault(RuntimeError("shapes differ"))
