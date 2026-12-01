"""Learned identity (vole.identity): pictures, fragments, grouping, contact verdicts."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from vole.identity import CROP_PX, assign_identities, build_fragments, crop_animal
from vole.identity.fragments import contact_verdict, global_moment, kmeans, silhouette


def _body(theta: float, centre=(100.0, 100.0)):
    c = np.array(centre)
    d = np.array([np.cos(theta), np.sin(theta)])
    n = np.array([-d[1], d[0]])
    pts = np.array([c + d * t + n * w for t, w in [(-30, 0), (0, 10), (30, 0), (0, -10)]])
    g = np.full((200, 200), 200, np.uint8)
    cv2.fillPoly(g, [pts.astype(np.int32)], 50)
    cv2.circle(g, tuple((c + d * 22).astype(int)), 3, 255, -1)  # a pale spot near the nose
    return g, c, pts


@pytest.mark.parametrize("deg", [0, 30, 135, -100])
def test_crop_turns_the_nose_to_the_right_and_blanks_the_floor(deg):
    g, c, pts = _body(np.radians(deg))
    pic = crop_animal(g, c, np.radians(deg), 60, pts)
    assert pic.shape == (CROP_PX, CROP_PX) and pic.dtype == np.int8
    r, col = np.unravel_index(np.argmax(pic), pic.shape)
    assert abs(r - CROP_PX / 2) <= 2 and col > CROP_PX * 0.7
    assert pic[0, 0] == 0 and pic[-1, -1] == 0  # floor blanked
    assert pic[CROP_PX // 2, CROP_PX // 2] < -40  # the dark body, relative to the floor


def test_fragments_cut_at_contacts_and_gaps():
    t = np.r_[np.arange(0, 10, 0.1), np.arange(0, 10, 0.1)]
    label = np.r_[np.zeros(100, int), np.ones(100, int)]
    contacts = [(3.0, 3.5, [0, 1])]
    t0 = t.copy()
    t0[70:100] += 2.0  # a gap of 2 s in track 0 from 7 s
    fr = build_fragments(label, t0, contacts)
    # track 0: 0-2.9, 3.6-6.9, 9.0-11.9; track 1: 0-2.9, 3.6-9.9
    assert sorted(zip(fr.label.tolist(), np.round(fr.start_s, 1).tolist(), strict=True)) == [
        (0, 0.0), (0, 3.6), (0, 9.0), (1, 0.0), (1, 3.6)]
    assert np.all(fr.of[(t0 >= 3.0) & (t0 <= 3.5)] == -1)
    pairs = {(min(f, g), max(f, g)) for f, g, _ in fr.coexisting()}
    assert len(pairs) == 3  # before with before; track 1 after with each of track 0's two later fragments


def test_kmeans_and_silhouette_on_clear_groups():
    rng = np.random.default_rng(0)
    x = np.r_[rng.normal(0, 0.1, (50, 8)), rng.normal(5, 0.1, (50, 8))]
    c, g = kmeans(x, 2)
    assert len(set(g[:50])) == 1 and len(set(g[50:])) == 1 and g[0] != g[50]
    assert silhouette(x, g) > 0.9
    assert silhouette(x, rng.integers(0, 2, 100)) < 0.1


def _two_animals(swap_after: bool, noise: float = 0.1, seed: int = 0):
    """Two tracks, a contact at 5 s; the animals' points lie at 0 and 5; if swap_after, the tracks
    carry the other animal after the contact."""
    rng = np.random.default_rng(seed)
    t = np.r_[np.arange(0, 10, 0.1), np.arange(0, 10, 0.1)]
    label = np.r_[np.zeros(100, int), np.ones(100, int)]
    animal = label.copy()
    if swap_after:
        animal[t > 5.5] = 1 - animal[t > 5.5]
    emb = np.where(animal[:, None] == 0, 0.0, 5.0) + rng.normal(0, noise, (200, 8))
    contacts = [(5.0, 5.5, [0, 1])]
    fr = build_fragments(label, t, contacts)
    return emb, fr, contacts


@pytest.mark.parametrize("swap", [False, True])
def test_contact_verdict_follows_the_look(swap):
    emb, fr, contacts = _two_animals(swap)
    res = assign_identities(emb, fr, 2)
    assert res.silhouette > 0.9 and res.collisions == 0
    verdict, sure = contact_verdict(fr, res, 5.0, 5.5, [0, 1], contacts)
    assert verdict == ([1, 0] if swap else [0, 1])
    assert sure > 0.99


def test_look_alike_animals_give_no_sure_verdict():
    rng = np.random.default_rng(1)
    emb, fr, contacts = _two_animals(False)
    emb = rng.normal(0, 1, emb.shape)  # nothing to tell them apart
    res = assign_identities(emb, fr, 2)
    assert res.silhouette < 0.5  # the tracker does not use the look below 0.5


def test_global_moment_finds_all_tracks_apart():
    _, fr, _ = _two_animals(False)
    m = global_moment(fr, 2)
    assert m is not None and sorted(fr.label[m].tolist()) == [0, 1]


def test_learning_separates_marked_animals():
    pytest.importorskip("torch")
    from vole.identity.learn import LearnSettings, learn_embeddings

    rng = np.random.default_rng(0)
    pics, labels, times = [], [], []
    for t in np.arange(0, 20, 0.1):
        for a in range(2):
            g, c, pts = _body(rng.uniform(-np.pi, np.pi), centre=(100 + rng.normal(0, 3), 100 + rng.normal(0, 3)))
            if a == 1:  # animal 1 has a pale spot near its tail
                d = pts[2] - pts[0]
                cv2.circle(g, tuple((c - d / np.hypot(*d) * 18).astype(int)), 4, 180, -1)
            theta = np.arctan2(*(pts[2] - pts[0])[::-1])
            pics.append(crop_animal(g, c, theta, 60, pts))
            labels.append(a)
            times.append(t)
    label, times = np.array(labels), np.array(times)
    contacts = [(s, s + 0.3, [0, 1]) for s in np.arange(2, 20, 2.0)]
    fr = build_fragments(label, times, contacts)
    res = learn_embeddings(np.stack(pics), fr, 2, LearnSettings(max_batches=300, check_every=50, device="cpu"))
    ident = assign_identities(res.embeddings, fr, 2)
    assert ident.silhouette > 0.8
    for f in range(len(fr)):  # every fragment of track a is animal a (tracks never swapped here)
        same = [g for g in range(len(fr)) if fr.label[g] == fr.label[f]]
        assert len({int(ident.fragment_group[g]) for g in same}) == 1


def test_chain_exam_compares_stretches_far_apart():
    from vole.identity.fragments import IdentityResult, chain_exam

    # two tracks, a certain contact every 10 s for 100 s: each track is a chain of 10 fragments
    t = np.r_[np.arange(0, 100, 0.5), np.arange(0, 100, 0.5)]
    label = np.r_[np.zeros(200, int), np.ones(200, int)]
    contacts = [(s, s + 0.4, [0, 1]) for s in np.arange(10, 100, 10.0)]
    fr = build_fragments(label, t, contacts)
    groups = fr.label.copy()  # the look follows the tracks: every chain agrees with itself
    ident = IdentityResult(fragment_group=groups, fragment_sure=np.ones(len(fr)), silhouette=0.9, collisions=0.0)
    agreed, compared = chain_exam(fr, ident, contacts, contacts)
    assert compared > 0 and agreed == compared
    # fragments starting 20 s or more after the end of each chain's first (9.5 s): 30.5 ... 90.5, both tracks
    assert compared == 2 * 7
    # a look that flips at random between neighbouring stretches fails
    rng = np.random.default_rng(0)
    ident.fragment_group = rng.integers(0, 2, len(fr))
    agreed, compared = chain_exam(fr, ident, contacts, contacts)
    assert agreed < 0.95 * compared
    # with no certain contact, nothing is compared
    assert chain_exam(fr, ident, [], contacts) == (0, 0)


def test_status_says_where_learning_runs():
    from vole.identity.learn import available, status

    s = status()
    assert s["available"] == available()
    if s["available"]:
        assert ("processor" in s["words"]) != s["gpu"]
    else:
        assert "add-on" in s["words"]


def test_pooled_chain_lends_a_short_stretch_the_evidence_of_long_ones():
    from vole.identity.fragments import contact_links, pool_chains

    # two tracks, contacts at 4, 4.6 and 9 s; the stretch 4.1-4.5 is short and its pictures are ambiguous
    rng = np.random.default_rng(3)
    t = np.r_[np.arange(0, 14, 0.1), np.arange(0, 14, 0.1)]
    label = np.r_[np.zeros(140, int), np.ones(140, int)]
    emb = np.where(label[:, None] == 0, 0.0, 5.0) + rng.normal(0, 0.3, (280, 8))
    short = (t > 4.05) & (t < 4.55)
    emb[short] = 2.5 + rng.normal(0, 0.3, (int(short.sum()), 8))  # half way between the animals
    contacts = [(4.0, 4.05, [0, 1]), (4.55, 4.6, [0, 1]), (9.0, 9.3, [0, 1])]
    fr = build_fragments(label, t, contacts)
    ident = assign_identities(emb, fr, 2)
    f_short = [f for f in range(len(fr)) if fr.start_s[f] > 4.0 and fr.stop_s[f] < 4.6]
    assert f_short and all(ident.fragment_sure[f] < 0.99 or ident.fragment_margin[f] < 4 for f in f_short)
    certain = contacts[:2]  # the two contacts round the short stretch were certain
    pooled, rec = pool_chains(emb, fr, ident, contact_links(fr, certain, contacts), 2)
    assert rec["pooled_fragments"] >= 6 and rec["dissolved"] == 0
    for f in f_short:
        assert pooled.fragment_sure[f] > 0.99 and pooled.fragment_margin[f] >= 1
        same = [g for g in range(len(fr)) if fr.label[g] == fr.label[f] and fr.stop_s[g] < 4.0]
        assert pooled.fragment_group[f] == ident.fragment_group[same[0]]
    # the contact at 9 s was not certain: the fragments after it are not joined to the chain
    after = [f for f in range(len(fr)) if fr.start_s[f] > 9.0]
    assert all(pooled.fragment_sure[f] == pytest.approx(ident.fragment_sure[f]) for f in after)


def test_pooling_leaves_a_chain_alone_when_a_link_is_suspect():
    from vole.identity.fragments import pool_chains

    emb, fr, contacts = _two_animals(True)  # the tracks did exchange animals at 5 s
    ident = assign_identities(emb, fr, 2)
    # a wrong "certain" link: track 0 before joined to track 0 after (which is really the other animal)
    f0 = [f for f in range(len(fr)) if fr.label[f] == 0]
    pooled, rec = pool_chains(emb, fr, ident, [(f0[0], f0[1])], 2)
    assert rec["dissolved"] == 1
    assert np.array_equal(pooled.fragment_group, ident.fragment_group)
