"""Two to four animals sharing an arena (milestone 6): finding every animal, splitting touching ones,
keeping names through contacts, listing the contacts, and the identity measures."""

from __future__ import annotations

import numpy as np
import pytest

from vole.evaluation.identity import identity_metrics, position_metrics
from vole.tracking.classical.background import BackgroundModel
from vole.tracking.classical.multi import ContactEvent, _label_map, _not_faint, track_video_multi
from vole.tracking.classical.segment import Candidate, scan_frame
from vole.tracks import CLASSICAL_KEYPOINTS, FrameState, IntervalLayer, Tracks


@pytest.fixture(scope="module")
def pair(tmp_path_factory):
    from vole.evaluation.harness import context_for
    from vole.synth import ArenaSpec, MouseSpec, Scenario, render_scenario

    sc = Scenario(name="pair", duration_s=12.0, seed=301, arena=ArenaSpec.open_field(), animals=(
        MouseSpec(name="a", unstick=True, min_separation_lengths=0.4),
        MouseSpec(name="b", unstick=True, min_separation_lengths=0.4, follow=0, follow_share=1.0)))
    res = render_scenario(sc, tmp_path_factory.mktemp("pair"))
    tracks = track_video_multi(res.video_path, context_for(res, n_animals=2), names=["left", "right"])
    return res, tracks


def test_pair_found_named_and_contacts_listed(pair):
    res, tracks = pair
    tracks.validate()
    assert tracks.individuals == ["left", "right"]
    assert tracks.attrs["tracker"] == "classical_multi" and tracks.attrs["n_animals"] == 2
    body = 9 * res.px_per_cm
    pos = position_metrics(tracks, res.truth, body, res.px_per_cm)
    assert pos["found"]["rate_when_present"] > 0.98
    assert pos["found"]["positions_when_absent"] == 0
    assert pos["centre_error"]["mm"]["median"] < 2.0
    ident = identity_metrics(tracks, res.truth, body)
    assert ident["unlisted_name_changes"] == 0
    # the follower reaches the other mouse: at least one contact, each in the layer and the record
    layer = tracks.layers["contacts"]
    assert len(layer.start_s) == len(tracks.attrs["contacts"]) >= 1
    for c in tracks.attrs["contacts"]:
        assert c["kind"] in ("merged", "hidden", "close")
        assert c["listed"] == (c["decided_by"] == "")
        assert set(c["animal_names"]) <= {"left", "right"}
    # frames in contact are doubtful, never claimed as good
    in_contact = np.zeros(tracks.n_frames, bool)
    for s, e in zip(layer.start_s, layer.stop_s, strict=True):
        in_contact |= (tracks.time_s >= s) & (tracks.time_s <= e)
    states = tracks.state[in_contact]
    assert not np.any(states == FrameState.GOOD)


def test_single_animal_tracker_hands_over(pair, tmp_path):
    """``track_video`` with several animals in the context runs the several-animal tracker."""
    from vole.evaluation.harness import context_for
    from vole.tracking.classical.tracker import track_video

    res, _ = pair
    out = track_video(res.video_path, context_for(res, n_animals=2))
    assert out.n_individuals == 2


def test_wrong_number_of_animals_refused(pair):
    from vole.evaluation.harness import context_for

    res, _ = pair
    with pytest.raises(ValueError):
        track_video_multi(res.video_path, context_for(res, n_animals=5))
    with pytest.raises(ValueError):
        track_video_multi(res.video_path, context_for(res, n_animals=2), names=["x", "x"])


def test_two_bodies_joined_by_a_tail_are_two_candidates():
    """A tail touching another animal joins the two into one region; with ``pieces`` each body is a
    candidate (the one-animal tracker keeps the larger only, and lost the other: drawn pair, 57 s)."""
    h, w = 60, 120
    level = np.full((h, w), 200.0, np.float32)
    bg = BackgroundModel(level=level, noise=np.full((h, w), 2.0, np.float32), polarity="dark",
                         n_samples=10, usual_change=None)
    frame = np.full((h, w), 200, np.uint8)
    frame[20:36, 10:40] = 80  # body one
    frame[22:34, 70:100] = 80  # body two
    frame[28:30, 40:70] = 150  # a faint tail between them
    one = scan_frame(frame, bg)
    many = scan_frame(frame, bg, pieces=True, min_piece=50)
    assert len(one.candidates) == 1
    assert len(many.candidates) == 2
    xs = sorted(c.centroid[0] for c in many.candidates)
    assert xs[0] == pytest.approx(24.5, abs=1.5) and xs[1] == pytest.approx(84.5, abs=1.5)
    assert all(isinstance(c, Candidate) and c.core_area > 300 for c in many.candidates)


def test_label_map_applies_exchanges_from_the_end_of_each_contact():
    t = np.arange(10, dtype=float)
    ev = ContactEvent(start_s=2, stop_s=3, animals=[0, 1], kind="merged", exchange=[1, 0])
    ev2 = ContactEvent(start_s=6, stop_s=6, animals=[1, 2], kind="merged", exchange=[2, 1])
    perm = _label_map([ev, ev2], t, 3)
    assert perm[:4].tolist() == [[0, 1, 2]] * 4
    # after the first contact the animal labelled 0 is carried by label 1 and the other way round
    assert perm[4].tolist() == [1, 0, 2]
    # after the second, labels 1 and 2 exchange: animal 0 (label 1) now label 2
    assert perm[7].tolist() == [2, 0, 1]


def _tracks(xy: np.ndarray, names, contacts=()):
    """Tracks with body centres ``xy`` (T, I, 2) and contact intervals (start, stop, label, who)."""
    T, n = xy.shape[:2]
    tr = Tracks.empty(np.arange(T) / 10.0, individuals=names, keypoints=CLASSICAL_KEYPOINTS)
    tr.position[:, :, 0] = xy
    tr.state[:] = FrameState.GOOD
    if contacts:
        s, e, lab, who = zip(*contacts, strict=True)
        tr.layers["contacts"] = IntervalLayer(name="contacts", source="test", start_s=np.array(s),
                                              stop_s=np.array(e), label=list(lab), individual=list(who))
    return tr


def test_identity_metrics_count_listed_and_unlisted_name_changes():
    T = 40
    truth_xy = np.zeros((T, 2, 2))
    truth_xy[:, 0] = [10, 10]
    truth_xy[:, 1] = [100, 100]
    truth = _tracks(truth_xy, ["p", "q"])
    pred_xy = truth_xy.copy()
    pred_xy[20:] = truth_xy[20:, ::-1]  # names exchanged from 2.0 s
    body = 40.0
    listed = _tracks(pred_xy, ["a", "b"], [(1.9, 2.0, "listed", "a+b")])
    m = identity_metrics(listed, truth, body)
    assert m["name_changes"] == 2 and m["unlisted_name_changes"] == 0
    assert m["identity_accuracy"] == pytest.approx(0.5)
    decided = _tracks(pred_xy, ["a", "b"], [(1.9, 2.0, "decided by tracking", "a+b")])
    assert identity_metrics(decided, truth, body)["unlisted_name_changes"] == 2
    none = _tracks(pred_xy, ["a", "b"])
    m = identity_metrics(none, truth, body)
    assert m["unlisted_name_changes"] == 2 and m["contacts"] == 0
    pos = position_metrics(none, truth, body, px_per_cm=10.0)
    assert pos["found"]["rate_when_present"] == 1.0 and pos["centre_error"]["mm"]["median"] == 0.0


def test_a_faint_patch_is_not_an_animal():
    """UDMT's five mice: a shadow on the wall (strength 8-10) beside mice of 139-187 was taken for a mouse."""
    from types import SimpleNamespace

    regions = [SimpleNamespace(strength=v) for v in (145.9, 163.8, 10.4, 187.0)]
    assert [r.strength for r in _not_faint(regions)] == [145.9, 163.8, 187.0]
    dim = [SimpleNamespace(strength=v) for v in (60.0, 150.0)]  # an unevenly lit mouse stays
    assert len(_not_faint(dim)) == 2
    assert _not_faint([]) == []


def test_both_polarity_finds_a_dark_and_a_light_animal_and_tells_them_apart():
    """A black and a white mouse on a grey floor: with polarity "both" both are found, and each region's
    tone says which is which (dark positive). With "dark" only the black one is found."""
    h, w = 60, 120
    level = np.full((h, w), 128.0, np.float32)
    frame = np.full((h, w), 128, np.uint8)
    frame[20:36, 10:40] = 40  # black mouse
    frame[22:34, 70:100] = 230  # white mouse
    bg = {p: BackgroundModel(level=level, noise=np.full((h, w), 2.0, np.float32), polarity=p, n_samples=10,
                             usual_change=None) for p in ("dark", "both")}
    assert len(scan_frame(frame, bg["dark"], pieces=True, min_piece=50).candidates) == 1
    both = sorted(scan_frame(frame, bg["both"], pieces=True, min_piece=50).candidates, key=lambda c: c.centroid[0])
    assert len(both) == 2
    assert both[0].strength > 50 and both[1].strength > 50  # size of the difference either way
    assert both[0].tone() > 50 and both[1].tone() < -50


def test_both_polarity_background_uncovers_a_resting_animal_of_either_coat():
    from vole.tracking.classical.background import build_background

    rng = np.random.default_rng(0)
    stack = np.full((20, 30, 30), 128, np.uint8) + rng.integers(-2, 3, (20, 30, 30)).astype(np.uint8)
    stack[:12, 3:10, 3:10] = 40  # a dark animal resting here in most frames
    stack[:13, 18:26, 18:26] = 230  # and a light one here
    bgm = build_background(stack, "both")
    assert bgm.polarity == "both"
    # the floor is the group nearer the floor around it, whichever side the animal is on
    assert abs(float(bgm.level[6, 6]) - 128) < 5 and abs(float(bgm.level[22, 22]) - 128) < 5


@pytest.mark.slow
def test_black_and_white_pair_tracked_and_named_by_coat(tmp_path):
    import dataclasses

    from vole.evaluation.harness import context_for
    from vole.synth import ArenaSpec, MouseSpec, Scenario, render_scenario

    sc = Scenario(name="coats", duration_s=12.0, seed=302, arena=ArenaSpec.open_field(floor_grey=128.0), animals=(
        MouseSpec(name="black", grey=35.0, unstick=True, min_separation_lengths=0.4),
        MouseSpec(name="white", grey=225.0, unstick=True, min_separation_lengths=0.4, follow=0, follow_share=1.0)))
    res = render_scenario(sc, tmp_path)
    ctx = dataclasses.replace(context_for(res, n_animals=2), polarity="both")
    tracks = track_video_multi(res.video_path, ctx)
    body = 9 * res.px_per_cm
    pos = position_metrics(tracks, res.truth, body, res.px_per_cm)
    assert pos["found"]["rate_when_present"] > 0.98
    ident = identity_metrics(tracks, res.truth, body)
    assert ident["identity_accuracy"] > 0.99 and ident["unlisted_name_changes"] == 0
    assert tracks.attrs["contacts"], "the follower reaches the other mouse"
    assert all(c["decided_by"] == "appearance" for c in tracks.attrs["contacts"])


def test_preview_of_several_animals_outlines_each_and_takes_no_pair_for_a_hand(pair):
    """The Check step's preview with two animals: every frame of the drawn pair finds an animal, none is taken
    for a hand (two mice touching were "a hand or other large object" on the owner's social videos,
    2026-12-03), and the other mouse is outlined too wherever the two are apart."""
    from dataclasses import replace

    from vole.evaluation.harness import context_for
    from vole.tracking.classical.tracker import preview_frames

    res, _ = pair
    ctx = context_for(res, n_animals=2)
    frames = list(range(0, 300, 15))
    previews = preview_frames(res.video_path, ctx, frames)
    assert all(p.found and not p.foreign_object for p in previews)
    assert sum(len(p.others) == 1 for p in previews) >= len(previews) // 2
    assert all(len(p.others) <= 1 for p in previews)
    single = preview_frames(res.video_path, replace(ctx, n_animals=1), frames)
    assert all(not p.others for p in single)
