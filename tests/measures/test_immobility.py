"""Immobility from how much of the animal changes between frames (tail suspension), checked
against hand-worked answers on scripted signals, and the compartment tracker on a drawn video."""

from __future__ import annotations

import math
from dataclasses import replace
from fractions import Fraction

import av
import cv2
import numpy as np
import pytest

from vole.measures import (
    AssayDefinition,
    ImmobilityRule,
    compute_assay,
    immobility,
    tail_suspension,
)
from vole.measures.immobility import immobility_measures
from vole.tracking.compartments import even_compartments, track_compartments, trial_starts
from vole.tracks import FrameState, Tracks, load_tracks, save_tracks


def scripted(rates_per_s: list[float], fps: float = 10.0, found: list[bool] | None = None) -> Tracks:
    """One animal; ``changed_share`` such that the share changing per second is as given."""
    n = len(rates_per_s)
    t = Tracks.empty(np.arange(n) / fps)
    t.state[:] = FrameState.GOOD
    t.position[:, 0, :, :] = 1.0
    share = np.asarray(rates_per_s, np.float32) / fps
    share[0] = np.nan  # no previous frame
    t.signals["changed_share"] = share[:, None]
    if found is not None:
        lost = ~np.asarray(found)
        t.state[lost, 0] = FrameState.NOT_FOUND
        t.position[lost] = np.nan
        t.signals["changed_share"][lost] = np.nan
    return t


RULE = ImmobilityRule(threshold=0.5, smooth_s=0.0, min_bout_s=1.0)  # no smoothing: easy to work by hand


def test_immobile_stretches_and_the_measures_by_hand():
    # 10 frames per second: moving 2 s, still 3 s, moving 0.5 s, still 0.5 s (too short), moving 1 s, still 2 s
    rates = [2.0] * 20 + [0.1] * 30 + [2.0] * 5 + [0.1] * 5 + [2.0] * 10 + [0.1] * 20
    t = scripted(rates)
    imm = immobility(t, RULE)
    assert imm.bouts == [(pytest.approx(2.0), pytest.approx(5.0)), (pytest.approx(7.0), pytest.approx(9.0))]
    m = immobility_measures(imm, t.time_s, 0.0, 9.0)
    assert m["immobile_time"] == pytest.approx(5.0)
    assert m["mobile_time"] == pytest.approx(4.0)  # the 0.5 s still stretch counts as movement
    assert m["immobile_latency"] == pytest.approx(2.0)
    assert m["immobile_longest"] == pytest.approx(3.0)
    assert m["immobile_bouts"] == 2
    # a window opening in the middle of a still stretch: latency 0, the stretch cut at the edge
    m = immobility_measures(imm, t.time_s, 3.0, 6.0)
    assert m["immobile_latency"] == 0.0 and m["immobile_longest"] == pytest.approx(2.0)
    assert m["immobile_time"] == pytest.approx(2.0) and m["immobile_bouts"] == 1


def test_never_still_gives_no_latency_and_unfound_frames_are_neither():
    t = scripted([2.0] * 30 + [0.1] * 30, found=[True] * 30 + [False] * 30)
    m = immobility_measures(immobility(t, RULE), t.time_s, 0.0, 6.0)
    assert m["immobile_time"] == 0.0 and math.isnan(m["immobile_latency"]) and m["immobile_bouts"] == 0
    assert m["mobile_time"] == pytest.approx(3.0)  # the 3 s without the animal are neither


def test_the_threshold_is_per_second_so_a_dropped_frame_is_not_a_burst():
    t = scripted([0.3] * 40)
    keep = np.ones(40, bool)
    keep[20] = False  # a dropped frame: the next frame's change covers 0.2 s
    t2 = Tracks.empty(t.time_s[keep])
    t2.state[:] = FrameState.GOOD
    t2.position[:, 0, :, :] = 1.0
    share = np.full(39, 0.03, np.float32)
    share[0] = np.nan
    share[20] = 0.06  # twice the change over twice the time
    t2.signals["changed_share"] = share[:, None]
    assert immobility(t2, RULE).immobile[1:].all()


def test_smoothing_averages_over_the_stated_seconds():
    rates = [0.1] * 10 + [3.0] + [0.1] * 10  # one jerk among stillness
    t = scripted(rates)
    rough = immobility(t, ImmobilityRule(threshold=0.5, smooth_s=0.0, min_bout_s=0.0))
    smooth = immobility(t, ImmobilityRule(threshold=0.5, smooth_s=1.0, min_bout_s=0.0))
    assert not rough.immobile[10] and smooth.immobile[10]  # (3.0 + 10 * 0.1) / 11 = 0.36 < 0.5


def test_the_tail_suspension_definition_survives_a_file_and_uses_each_animals_start():
    d = tail_suspension()
    assert AssayDefinition.from_dict(d.to_dict()) == d and d.duration_s == 360.0
    assert all(m.definition for m in d.measures)
    t = scripted([8.0] * 20 + [0.1] * 80)
    t.attrs["trial_starts_s"] = [1.0]
    arena = even_compartments(0, 0, 10, 10, 1)
    r = compute_assay(t, arena, d, duration_s=5.0)
    assert r.window_s == (1.0, 6.0)
    # still from 2 s; averaging over 1 s centred delays the start by up to 0.3 s here
    assert r.values["immobile_latency"] == pytest.approx(1.0, abs=0.35)
    assert r.values["immobile_pct"] == pytest.approx(100 * r.values["immobile_time"] / 5.0)
    # these tracks hold only the oldest movement signal: the settings say the rule that was used, not the current one
    assert r.settings["immobility_rule"]["signal"] == "changed_share" and "earlier one" in " ".join(r.warnings)


def test_trial_start_is_the_first_unbroken_presence():
    time_s = np.arange(100) / 10.0
    found = np.zeros((100, 2), bool)
    found[10:30, 0] = True  # 2 s: the hand, or a mouse taken down again
    found[40:, 0] = True
    assert trial_starts(found, time_s, 5.0) == [pytest.approx(4.0), None]


def _write_video(path, frames, fps=10, pts=None):
    """``pts``: each frame's time in frame periods (default 0, 1, 2, ...; a jump is a gap in the clock)."""
    rate = Fraction(fps)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=rate)
        stream.width, stream.height = frames[0].shape[1], frames[0].shape[0]
        stream.pix_fmt = "yuv420p"
        stream.codec_context.qmin = stream.codec_context.qmax = 2
        stream.codec_context.max_b_frames = 0
        for k, img in enumerate(frames):
            frame = av.VideoFrame.from_ndarray(img, format="bgr24").reformat(format="yuv420p")
            frame.pts = k if pts is None else pts[k]
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def test_the_compartment_tracker_finds_each_mouse_and_how_much_it_moves(tmp_path):
    """Two compartments on a cream background: a dark 'mouse' hung in the left one from frame 10
    and swinging, a still one in the right one from frame 30, red tape above both."""
    frames = []
    for k in range(100):
        img = np.full((120, 160, 3), (190, 215, 225), np.uint8)  # cream (BGR)
        img[:, 78:82] = (60, 80, 100)  # the wall between the compartments
        if k >= 10:
            x = 35 + int(round(8 * np.sin(k / 3.0)))
            img[5:40, x + 2:x + 6] = (30, 30, 200)  # red tape
            img[40:90, x - 6:x + 10] = (25, 25, 25)
        if k >= 30:
            img[5:40, 118:122] = (30, 30, 200)
            img[40:90, 112:128] = (25, 25, 25)
        frames.append(img)
    video = tmp_path / "tst.mp4"
    _write_video(video, frames)
    arena = even_compartments(2, 2, 158, 118, 2, gap=8)
    tracks = track_compartments(video, arena)
    path = save_tracks(tracks, tmp_path / "tst_tracks.h5")
    tracks = load_tracks(path)
    assert tracks.individuals == ["compartment_1", "compartment_2"]
    found = tracks.state == FrameState.GOOD
    assert not found[:10, 0].any() and found[11:, 0].all()
    assert not found[:30, 1].any() and found[31:, 1].all()
    area = np.nanmedian(tracks.area, axis=0)
    assert area == pytest.approx([16 * 50, 16 * 50], rel=0.15)  # the tape is not part of the animal
    share = tracks.signals["changed_share"]
    assert np.nanmedian(share[12:, 0]) > 0.05  # the swinging one changes
    assert np.nanmax(share[32:, 1]) < 0.02  # the still one hardly at all
    # the swing moves the whole body without changing its shape: lined up, almost nothing changes
    assert np.nanmedian(tracks.signals["shape_change"][12:, 0]) < 0.02
    assert tracks.attrs["trial_starts_s"] == [pytest.approx(1.0), pytest.approx(3.0)]


def test_the_last_four_minutes_are_measured_from_two_minutes_after_the_window_opens():
    # 1 frame per second for 7 minutes; hung at 10 s; still from 60 to 200 s and from 300 to 330 s
    rates = [2.0] * 420
    for a, b in ((60, 200), (300, 330)):
        rates[a:b] = [0.1] * (b - a)
    t = scripted(rates, fps=1.0)
    t.attrs["trial_starts_s"] = [10.0]
    from vole.measures import forced_swim

    for d in (tail_suspension(), forced_swim()):
        rule = replace(d, immobility_rule=ImmobilityRule(threshold=0.5, smooth_s=0.0, min_bout_s=1.0))
        assert AssayDefinition.from_dict(rule.to_dict()) == rule
        r = compute_assay(t, even_compartments(0, 0, 10, 10, 1), rule)
        assert r.window_s == (10.0, 370.0)
        assert r.values["immobile_time"] == pytest.approx(140 + 30)
        assert r.values["immobile_time_last4"] == pytest.approx((200 - 130) + 30)  # from 130 s
        assert r.values["immobile_pct_last4"] == pytest.approx(100 * 100 / 240)
        # a window cut short by the end of the video: the share is of what is there
        r = compute_assay(t, even_compartments(0, 0, 10, 10, 1), rule, duration_s=300.0)
        assert r.values["immobile_pct_last4"] == pytest.approx(100 * (70 + 10) / 180)  # window 10-310 s


def test_only_immobility_measures_can_start_later():
    from vole.measures.engine import MeasureSpec

    with pytest.raises(ValueError):
        MeasureSpec("x", "x", "time_in", "s", "x", zones=("a",), from_s=120.0)


def test_freezing_per_minute_by_hand():
    # 1 frame per second for 3.5 minutes, in the chamber at 0 s; frozen 30-90 s and 150-200 s
    from vole.measures import freezing

    rates = [2.0] * 210
    for a, b in ((30, 90), (150, 200)):
        rates[a:b] = [0.1] * (b - a)
    t = scripted(rates, fps=1.0)
    t.attrs["trial_starts_s"] = [0.0]
    d = freezing(210.0)
    assert [m.id for m in d.measures if m.id.startswith("freezing_pct_min_")] == [
        f"freezing_pct_min_{k}" for k in (1, 2, 3, 4)]
    d = replace(d, immobility_rule=ImmobilityRule(threshold=0.5, smooth_s=0.0, min_bout_s=1.0))
    assert AssayDefinition.from_dict(d.to_dict()) == d
    r = compute_assay(t, even_compartments(0, 0, 10, 10, 1), d)
    v = r.values
    assert v["freezing_time"] == pytest.approx(110.0)
    assert v["freezing_pct"] == pytest.approx(100 * 110 / 210)
    assert (v["freezing_min_1"], v["freezing_min_2"], v["freezing_min_3"]) == pytest.approx((30.0, 30.0, 30.0))
    assert v["freezing_min_4"] == pytest.approx(20.0)  # 180-200 s
    assert v["freezing_pct_min_4"] == pytest.approx(100 * 20 / 30)  # the last minute is half a minute
    assert v["freezing_latency"] == pytest.approx(30.0) and v["freezing_bouts"] == 2


def test_only_immobility_measures_can_stop_early_and_after_they_start():
    from vole.measures.engine import MeasureSpec

    with pytest.raises(ValueError):
        MeasureSpec("x", "x", "time_in", "s", "x", zones=("a",), to_s=60.0)
    with pytest.raises(ValueError):
        MeasureSpec("x", "x", "immobile_time", "s", "x", from_s=60.0, to_s=30.0)


def test_the_lagged_signal_compares_frames_a_fifth_of_a_second_apart(tmp_path):
    """A dark block sliding 1 pixel per frame at 10 frames per second: against the frame 0.2 s
    (2 frames) earlier, 2 columns on each side change (4 x 50 of 800 pixels), so 0.25 per 0.2 s,
    1.25 per second, already divided; the first frames have nothing 0.2 s back."""
    frames = []
    for k in range(40):
        img = np.full((120, 160, 3), (190, 215, 225), np.uint8)
        img[40:90, 30 + k:46 + k] = (25, 25, 25)
        frames.append(img)
    video = tmp_path / "slide.mp4"
    _write_video(video, frames)
    tracks = track_compartments(video, even_compartments(2, 2, 158, 118, 1))
    lagged = tracks.signals["changed_share_lagged"][:, 0]
    assert np.isnan(lagged[:2]).all() and np.isfinite(lagged[2:]).all()
    assert np.nanmedian(lagged[2:]) == pytest.approx(1.25, rel=0.15)
    # used as a rate as it is (not divided again by the time between frames)
    imm = immobility(tracks, ImmobilityRule(threshold=1.0, signal="changed_share_lagged", smooth_s=0.0))
    assert not imm.immobile.any()
    imm = immobility(tracks, ImmobilityRule(threshold=2.0, signal="changed_share_lagged", smooth_s=0.0))
    assert imm.immobile[3:].all()


def test_freezing_uses_the_lagged_signal():
    from vole.measures import BUILT_IN

    rule = BUILT_IN["freezing"]().immobility_rule
    assert rule.signal == "changed_share_lagged" and rule.threshold == 0.9 and rule.min_bout_s == 1.0


def _slide(tmp_path, name, fps, step_px, n, repeat_every=0, two=False):
    """A dark block moving ``step_px`` pixels per frame (with ``two``, a second one in a second
    compartment); with ``repeat_every`` every so many frames is a copy of the one before (a camera's
    repeated frame)."""
    frames, x = [], 10
    for k in range(n):
        x += step_px  # the animal keeps moving; a repeated frame only fails to show it
        if repeat_every and k and k % repeat_every == 0:
            frames.append(frames[-1].copy())
            continue
        img = np.full((120, 320 if two else 160, 3), (190, 215, 225), np.uint8)
        img[40:90, x:x + 16] = (25, 25, 25)
        if two:
            img[40:90, 155 + x:171 + x] = (25, 25, 25)
        frames.append(img)
    video = tmp_path / name
    _write_video(video, frames, fps=fps)
    return track_compartments(video, even_compartments(2, 2, 318 if two else 158, 118, 2 if two else 1, gap=4))


def test_the_30_signal_is_the_same_at_30_and_60_frames_per_second(tmp_path):
    """The same movement filmed at 30 fps (2 px per frame) and at 60 fps (1 px per frame): consecutive
    frames give twice the rate at 60 fps (edge flicker per comparison), frames 1/30 s apart give the same."""
    t30 = _slide(tmp_path, "a.mp4", 30, 2, 40)
    t60 = _slide(tmp_path, "b.mp4", 60, 1, 80)
    r30 = np.nanmedian(t30.signals["changed_share_30"][:, 0])
    r60 = np.nanmedian(t60.signals["changed_share_30"][:, 0])
    assert r30 == pytest.approx(4 * 50 / 800 * 30, rel=0.15)  # 4 columns of 50 of 800 pixels per 1/30 s
    assert r60 == pytest.approx(r30, rel=0.1)
    # at 30 fps without repeated frames it is the consecutive-frame signal per second
    dt = np.diff(t30.time_s, prepend=np.nan)
    plain = t30.signals["changed_share"][:, 0] / dt
    ok = np.isfinite(plain) & np.isfinite(t30.signals["changed_share_30"][:, 0])
    assert np.allclose(plain[ok], t30.signals["changed_share_30"][ok, 0], rtol=1e-5)
    assert t30.attrs["repeated_frames"] == 0


def test_a_slower_video_is_scaled_to_the_30_signal(tmp_path):
    """At 10 fps the frames compared are 0.1 s apart: the rate is multiplied by 3 ** 0.32."""
    from vole.tracking.compartments import FRAME_RATE_EXPONENT

    t = _slide(tmp_path, "c.mp4", 10, 1, 30)
    dt = np.diff(t.time_s, prepend=np.nan)
    plain = t.signals["changed_share"][:, 0] / dt
    ok = np.isfinite(plain) & np.isfinite(t.signals["changed_share_30"][:, 0])
    assert ok.sum() > 20
    assert np.allclose(t.signals["changed_share_30"][ok, 0], plain[ok] * 3 ** FRAME_RATE_EXPONENT, rtol=1e-4)


def test_repeated_frames_are_left_out_not_read_as_stillness(tmp_path):
    """Two compartments: a frame where both animals are exactly as before is a repeated frame."""
    t = _slide(tmp_path, "d.mp4", 30, 2, 60, repeat_every=5, two=True)
    assert t.attrs["repeated_frames"] == 11
    single = _slide(tmp_path, "e.mp4", 30, 2, 60, repeat_every=5)
    assert single.attrs["repeated_frames"] == 0  # one compartment: cannot be told from a still animal
    s30 = t.signals["changed_share_30"][:, 0]
    plain = t.signals["changed_share"][:, 0]
    rep = np.array([k % 5 == 0 for k in range(60)]) & (np.arange(60) > 0)
    assert np.isnan(s30[rep]).all()
    assert (plain[rep] == 0).all()  # the old signal reads them as perfectly still
    # the frame after a repeat is compared with the last distinct frame, 2/30 s back
    after = np.flatnonzero(rep) + 1
    after = after[after < 60]
    assert np.nanmedian(s30[after]) == pytest.approx(np.nanmedian(s30[~rep & ~np.isin(np.arange(60), after)]) * 2 ** 0.32,
                                                     rel=0.15)


def test_tail_suspension_uses_the_flow_signal_and_old_tracks_still_work():
    """Version 4 uses the flow; tracks with only the consecutive-frame signal fall back through version 3's rule
    (changed_share_30 at 3.5) to the consecutive frames, with the rule saying so."""
    from vole.measures import tail_suspension

    rule = tail_suspension().immobility_rule
    assert rule.signal == "flow_residual" and rule.threshold == 0.30 and tail_suspension().version == 5
    old = scripted([1.0] * 20 + [6.0] * 20)  # tracks from before either signal existed
    imm = immobility(old, rule)
    assert imm.rule.signal == "changed_share" and imm.rule.threshold == 3.5
    assert imm.immobile[:15].all() and not imm.immobile[25:].any()


def test_a_jump_in_the_clock_is_not_read_as_stillness(tmp_path):
    """A moving animal with the video's clock jumping 2 s between two frames (a camera that paused):
    the change across the jump is bounded, so divided by 2 s it would read as stillness; no comparison is
    made across it, and no immobile stretch appears."""
    from vole.tracking.compartments import changed_share_per_second

    frames = []
    for k in range(60):
        img = np.full((120, 160, 3), (190, 215, 225), np.uint8)
        x = 10 + 2 * (k % 30)
        img[40:90, x:x + 16] = (25, 25, 25)
        frames.append(img)
    pts = [k if k < 30 else k + 60 for k in range(60)]
    video = tmp_path / "jump.mp4"
    _write_video(video, frames, fps=30, pts=pts)
    tracks = track_compartments(video, even_compartments(2, 2, 158, 118, 1, gap=4))
    jump = int(np.flatnonzero(np.diff(tracks.time_s) > 1.0)[0]) + 1
    assert tracks.time_s[jump] - tracks.time_s[jump - 1] == pytest.approx(61 / 30, abs=0.01)
    assert np.isnan(tracks.signals["changed_share_30"][jump, 0])
    assert np.isnan(changed_share_per_second(tracks, 0)[jump])
    for signal in ("changed_share_30", "changed_share"):
        imm = immobility(tracks, ImmobilityRule(signal=signal), 0)
        assert not imm.immobile.any(), signal


def test_a_slow_video_is_warned_about(tmp_path):
    """Under 12 frames per second the immobility of a tail suspension carries a warning."""
    frames = []
    for k in range(40):
        img = np.full((120, 160, 3), (190, 215, 225), np.uint8)
        img[40:90, 10 + k:26 + k] = (25, 25, 25)
        frames.append(img)
    out = {}
    for fps in (8, 30):
        video = tmp_path / f"v{fps}.mp4"
        _write_video(video, frames, fps=fps)
        arena = even_compartments(2, 2, 158, 118, 1, gap=4)
        tracks = track_compartments(video, arena)
        out[fps] = compute_assay(tracks, arena, tail_suspension(), start_s=0.0, duration_s=3.0).warnings
    assert any("8 frames per second" in w for w in out[8])
    assert not any("frames per second" in w for w in out[30])


def test_specks_are_scaled_to_the_picture():
    """40 pixels at 720 rows is 90 at 1080 (the same share of the picture); records from before have no
    speck_height and are not scaled."""
    from vole.tracking.compartments import CompartmentParams, for_size

    p = CompartmentParams()
    assert for_size(p, 720).speck_px == 40 and for_size(p, 1080).speck_px == 90 and for_size(p, 360).speck_px == 10
    old = {k: v for k, v in p.to_dict().items() if k != "speck_height"}
    assert for_size(CompartmentParams(**{"speck_height": None, **old}), 1080).speck_px == 40


def _hanging(tmp_path, name, swing_deg, paw_px, n=60, fps=30):
    """A dark block with a smooth texture (40 x 120 px, about a mouse at 720 rows) hanging from a point at its
    top: swinging rigidly by ``swing_deg`` (a passive pendulum, 1.2 Hz), or still with a small 'paw' under it
    moving ``paw_px`` sideways (3 Hz). The first quarter of the video is empty (the mouse is hung later)."""
    rng = np.random.default_rng(3)
    w, h = 40, 120
    tex = cv2.GaussianBlur(rng.normal(0, 1, (h + 40, w)).astype(np.float32), (0, 0), 2.0)
    tex = (40 + 25 * tex / tex.std()).clip(5, 90).astype(np.uint8)
    fh, fw = h + 100, w + 200
    px, py = fw // 2, 20
    frames = [np.full((fh, fw, 3), 205, np.uint8) for _ in range(n // 4)]
    for k in range(n):
        t = k / fps
        canvas = np.zeros((fh, fw), np.uint8)
        mask = np.zeros((fh, fw), np.uint8)
        canvas[py:py + h, px - w // 2:px + w // 2] = tex[:h]
        mask[py:py + h, px - w // 2:px + w // 2] = 1
        if paw_px:
            dx = int(round(paw_px * math.sin(2 * math.pi * 3.0 * t)))
            pw, ph = 2 * (w // 6), h // 6
            canvas[py + h:py + h + ph, px - pw // 2 + dx:px + pw // 2 + dx] = tex[h:h + ph, :pw]
            mask[py + h:py + h + ph, px - pw // 2 + dx:px + pw // 2 + dx] = 1
        turn = cv2.getRotationMatrix2D((px, py), swing_deg * math.sin(2 * math.pi * 1.2 * t), 1.0)
        canvas = cv2.warpAffine(canvas, turn, (fw, fh), flags=cv2.INTER_LINEAR)
        mask = cv2.warpAffine(mask, turn, (fw, fh), flags=cv2.INTER_NEAREST)
        img = np.full((fh, fw, 3), 205, np.uint8)
        img[mask > 0] = canvas[mask > 0, None]
        frames.append(img)
    video = tmp_path / name
    _write_video(video, frames, fps=fps)
    return track_compartments(video, even_compartments(2, 2, fw - 2, fh - 2, 1, gap=4))


def test_the_flow_signal_takes_a_rigid_swing_out_and_keeps_a_paw(tmp_path):
    """The outline changes more for a rigid swing than for a paw moving under a still body; the flow left after
    the rigid move is the other way round: the swing reads as nearly still, the paw as movement."""
    swing = _hanging(tmp_path, "swing.mp4", 12.0, 0)
    paw = _hanging(tmp_path, "paw.mp4", 0.0, 6)
    med = lambda tr, s: float(np.nanmedian(tr.signals[s][:, 0]))  # noqa: E731
    assert med(swing, "changed_share_30") > 3 * med(paw, "changed_share_30")  # measured 3.08 against 0.48
    assert med(swing, "flow_residual") < 0.8 * med(paw, "flow_residual")  # measured 0.066 against 0.127


def test_the_flow_signal_is_only_computed_when_asked(tmp_path):
    from vole.tracking.compartments import CompartmentParams

    frames = [np.full((60, 80, 3), 200, np.uint8) for _ in range(5)]
    for k, img in enumerate(frames):
        img[20:40, 10 + k:30 + k] = 30
    video = tmp_path / "v.mp4"
    _write_video(video, frames, fps=30)
    arena = even_compartments(2, 2, 78, 58, 1, gap=4)
    assert "flow_residual" in track_compartments(video, arena).signals
    assert "flow_residual" not in track_compartments(video, arena, CompartmentParams(flow=False)).signals


def test_old_tracks_without_flow_use_the_rule_before_it(tmp_path):
    """Tracks made before the flow signal: the version 3 rule (changed_share_30 at 3.5) is used and says so."""
    t = _slide(tmp_path, "s.mp4", 30, 2, 40)
    del t.signals["flow_residual"]
    imm = immobility(t, ImmobilityRule(signal="flow_residual", threshold=0.12), 0)
    assert imm.rule.signal == "changed_share_30" and imm.rule.threshold == 3.5


def _held(tmp_path, name, held_by):
    """A dark 'mouse' (16 x 50 px) in one compartment from frame 130 (10 frames per second, 24 s; the empty
    frames first, so that the still mouse is not learned as part of the background). Until frame 180
    either a dark hand (30 x 30 px) holds it from above, joined to it ("hand"), or the mouse is curled up, the same
    area but half as tall and twice as wide ("curl"); then it hangs freely."""
    frames = []
    for k in range(240):
        img = np.full((160, 120, 3), (190, 215, 225), np.uint8)
        if k >= 130:
            if k < 180 and held_by == "curl":
                img[50:75, 44:76] = (25, 25, 25)
            else:
                img[50:100, 52:68] = (25, 25, 25)
            if k < 180 and held_by == "hand":
                img[20:50, 45:75] = (40, 40, 40)
        frames.append(img)
    video = tmp_path / name
    _write_video(video, frames)
    return video, even_compartments(1, 1, 118, 158, 1, gap=4)


def test_the_start_moves_to_when_the_hand_lets_go(tmp_path):
    from vole.tracking.compartments import CompartmentParams

    video, arena = _held(tmp_path, "hand.mp4", "hand")
    tracks = track_compartments(video, arena)
    assert tracks.attrs["presence_starts_s"] == [pytest.approx(13.0)]
    assert tracks.attrs["trial_starts_s"] == [pytest.approx(18.0, abs=0.15)]
    assert tracks.attrs["released_s"] == tracks.attrs["trial_starts_s"]
    kept = track_compartments(video, arena, CompartmentParams(start_at_release=False))  # old records
    assert kept.attrs["trial_starts_s"] == [pytest.approx(13.0)] and kept.attrs["released_s"] == [None]


def test_a_mouse_dropping_back_after_curling_up_does_not_move_the_start(tmp_path):
    video, arena = _held(tmp_path, "curl.mp4", "curl")
    tracks = track_compartments(video, arena)
    assert tracks.attrs["released_s"] == [None]
    assert tracks.attrs["trial_starts_s"] == [pytest.approx(13.0)]


def test_a_body_under_half_its_height_for_over_two_seconds_is_flagged():
    from vole.measures.immobility import shortened

    t = scripted([1.0] * 600)  # 10 frames per second, 60 s
    h = np.full((600, 1), 50.0, np.float32)
    h[20:50] = 20.0  # 3 s shortened: possibly climbing
    h[60:70] = 20.0  # 1 s: curled up in a struggle, not flagged
    h[100:250] = 20.0  # 15 s: climbed and holding on
    assert shortened(t, 0) is None  # tracks from before the height was kept
    t.signals["body_height"] = h
    s = shortened(t, 0)
    assert s[20:50].all() and not s[60:70].any() and s[100:250].all() and s.sum() == 180
    r = compute_assay(t, even_compartments(0, 0, 10, 10, 1), tail_suspension(), start_s=0.0)
    assert r.values["shortened_time"] == pytest.approx(18.0)
    assert any("climbed its tail" in w for w in r.warnings)
    del t.signals["body_height"]
    r = compute_assay(t, even_compartments(0, 0, 10, 10, 1), tail_suspension(), start_s=0.0)
    assert math.isnan(r.values["shortened_time"]) and not any("climbed" in w for w in r.warnings)



def test_time_near_the_threshold_and_the_result_at_either_end():
    from vole.measures.immobility import borderline

    t = scripted([0.2] * 100 + [0.45] * 100 + [2.0] * 100)  # still, close to the threshold (0.5), moving
    b = borderline(t, RULE, 0, 0.0, 30.0)
    assert b["low"] == pytest.approx(0.4) and b["high"] == pytest.approx(0.6)
    assert b["near_s"] == pytest.approx(10.0, abs=0.3)
    assert b["low_s"] == pytest.approx(10.0, abs=0.3) and b["high_s"] == pytest.approx(20.0, abs=0.3)
