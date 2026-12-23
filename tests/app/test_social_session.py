"""The social test in the session (no screens): animals sharing an open field, their names, the contacts
listed for review and the answers to them, the measures per animal, saving and opening again."""

from __future__ import annotations

import numpy as np
import pytest

from vole.app.session import Session


@pytest.fixture(scope="module")
def social_video(tmp_path_factory):
    """A drawn 15 s open field with two look-alike mice, one seeking the other, and its tracks."""
    from vole.evaluation.harness import context_for
    from vole.synth import ArenaSpec, MouseSpec, Scenario, render_scenario
    from vole.tracking.classical import multi
    from vole.tracking.classical.multi import track_video_multi

    sc = Scenario(name="pair", duration_s=15.0, seed=307, arena=ArenaSpec.open_field(), animals=(
        MouseSpec(name="a", unstick=True, min_separation_lengths=0.4),
        MouseSpec(name="b", unstick=True, min_separation_lengths=0.4, follow=0, follow_share=1.0)))
    res = render_scenario(sc, tmp_path_factory.mktemp("social"))
    # a listed contact is needed: the classical split, whose contacts this video was chosen for
    keep, multi.LEARNED_SPLIT = multi.LEARNED_SPLIT, False
    try:
        tracks = track_video_multi(res.video_path, context_for(res, n_animals=2))
    finally:
        multi.LEARNED_SPLIT = keep
    return res, tracks


def _session(qapp, social_video, tmp_path) -> tuple[Session, str]:
    from vole.app.arena_fit import OpenFieldFit
    from vole.video import build_index

    res, tracks = social_video
    s = Session()
    s.set_assay_choice("social_interaction")
    s.out_dir = tmp_path / "results"
    v = s.add_video(res.video_path)
    s.set_index(v.key, build_index(v.path))
    # the drawn floor: 40 cm square centred in the 640 x 480 picture, 10 px per cm
    c = np.array([[120, 40], [520, 40], [520, 440], [120, 440]], float) - 0.5
    s.set_fit(OpenFieldFit(corners=c, side_cm=40.0))
    s.duration_min = 0.0  # the whole video
    s.set_subject(v.key, animal="Rex, Tom")
    s.set_tracks(v.key, tracks)
    return s, v.key


def test_choice_animals_and_names(qapp, social_video, tmp_path):
    s, key = _session(qapp, social_video, tmp_path)
    assert s.is_social and s.shared_animals == 2 and s.compartment_count() == 2
    assert s.animal_names(key) == ["Rex", "Tom"]
    a = s.results[key].analysis
    assert [n for n, _ in a.results_by_animal] == ["Rex", "Tom"]
    for _, r in a.results_by_animal:
        assert "contact_time" in r.values and "nose_tail_time" in r.values
    # the group measures do not depend on the names: the same for both
    (_, r1), (_, r2) = a.results_by_animal
    assert r1.values["contact_time"] == r2.values["contact_time"] > 0
    assert a.record["tracker"]["n_animals"] == 2
    with pytest.raises(ValueError):
        s.set_shared_animals(5)
    other = Session()
    assert other.shared_animals == 1  # not a social test


def test_contacts_answered_right_or_exchanged(qapp, social_video, tmp_path):
    s, key = _session(qapp, social_video, tmp_path)
    contacts = s.contacts(key)
    assert contacts and all(set(c["names"]) == {"Rex", "Tom"} for c in contacts)
    listed = [i for i, c in enumerate(contacts) if c["listed"]]
    before = s.contacts_to_check(key)
    assert before == len(listed)
    i = listed[0] if listed else 0
    rex_before = s.results[key].analysis.tracks.point("body_centre", 0).copy()
    s.answer_contact(key, i, "exchanged")
    assert s.contacts(key)[i]["answer"] == "exchanged"
    after = s.results[key].analysis.tracks.point("body_centre", 0)
    f = int(np.searchsorted(s.results[key].tracks.frame, contacts[i]["frame"]))
    tom_tracker = s.results[key].tracks.point("body_centre", 1)
    assert np.allclose(after[f:], tom_tracker[f:], equal_nan=True)  # Rex now carries what was Tom's
    assert np.allclose(after[:f], rex_before[:f], equal_nan=True)
    # answering again replaces the first answer
    s.answer_contact(key, i, "right")
    assert s.contacts(key)[i]["answer"] == "right"
    assert np.allclose(s.results[key].analysis.tracks.point("body_centre", 0), rex_before, equal_nan=True)
    assert len(s.results[key].corrections) == 1
    assert s.contacts_to_check(key) == max(before - (1 if listed else 0), 0)
    with pytest.raises(ValueError):
        s.answer_contact(key, i, "maybe")


def test_saved_and_opened_again(qapp, social_video, tmp_path):
    from vole.app.saved_session import apply_state, read_state, save_session
    from vole.tracks import save_tracks

    s, key = _session(qapp, social_video, tmp_path)
    s.set_shared_animals(3)
    s.set_shared_animals(2)  # back: results reset
    s.set_tracks(key, social_video[1])
    path = s.results[key]
    track_file = tmp_path / "tracks.h5"
    save_tracks(social_video[1], track_file)
    path.paths = {"tracks": str(track_file)}
    s.answer_contact(key, 0, "right")
    saved = save_session(s)
    t = Session()
    problems = apply_state(t, read_state(saved), saved.parent)
    assert not problems
    assert t.is_social and t.shared_animals == 2
    assert t.contacts(key)[0]["answer"] == "right"


def test_methods_text_describes_animals_sharing_the_arena(qapp, social_video, tmp_path):
    from vole.methods import methods_text

    s, key = _session(qapp, social_video, tmp_path)
    text = methods_text(s.results[key].analysis.record)
    assert "2 animals shared the apparatus" in text
    assert "listed for checking" in text and "had not been checked" in text
    assert "The centre was the square" not in text and "A change of zone" not in text


def test_methods_text_after_every_contact_was_checked(qapp, social_video, tmp_path):
    from vole.methods import methods_text

    s, key = _session(qapp, social_video, tmp_path)
    for i, c in enumerate(s.contacts(key)):
        if c["listed"]:
            s.answer_contact(key, i, "right")
    text = methods_text(s.results[key].analysis.record)
    assert "found the names right" in text and "exchanged the names" not in text


def test_methods_text_describes_learned_identity_when_used(qapp, social_video, tmp_path):
    import copy

    from vole.methods import methods_text

    s, key = _session(qapp, social_video, tmp_path)
    record = copy.deepcopy(s.results[key].analysis.record)
    record["learned_identity"] = {"used": False, "why": "turned off"}
    assert "idtracker.ai" not in methods_text(record)
    record["learned_identity"] = {"used": True, "mode": "confirm"}
    text = methods_text(record)
    assert "idtracker.ai" in text and "only confirm names kept" in text and "this was the case" in text
    record["learned_identity"] = {"used": True, "mode": "full"}
    assert "this was the case" not in methods_text(record)


def test_behaviours_per_animal_of_a_pair(qapp, social_video, tmp_path):
    from vole.tracks import IntervalLayer

    s, key = _session(qapp, social_video, tmp_path)
    assert s.behaviours_problem() is None
    subjects = s.behaviour_subjects()
    assert [n for _, n in subjects] == [f"{s.video(key).name}, Rex", f"{s.video(key).name}, Tom"]
    s.add_behaviour_to_train("following", "f")
    for k, _ in subjects:
        w0, w1 = s.behaviour_window(k)
        layer = IntervalLayer("manual", "manual:t", np.array([w0 + 2.0, w0 + 8.0]), np.array([w0 + 4.0, w0 + 10.0]),
                              ["following", "following"], ["", ""])
        s.set_behaviour_score(k, layer, w1)
    # two animals of one video are one video: not enough to train and check on videos kept aside
    assert "at least 2 videos" in s.behaviours.training_problem("following")
    with pytest.raises(ValueError):
        s.train_behaviour("following")
    # as if the two animals came from two videos (the per-animal pair features are what is checked here)
    from vole.behaviour.classify import TrainSettings, train

    exs = s.behaviours.examples("following", s.behaviour_features)
    for i, ex in enumerate(exs):
        ex.video = f"video {i}"
    s.behaviours.classifiers["following"] = train(exs, "following", TrainSettings(max_iter=30, folds=2))
    s.behaviours.trained_on["following"] = [subjects[0][0]]
    assert any(c.split("@")[0].endswith(":other") for c in s.behaviours.classifiers["following"].columns)
    s.behaviour_trained("following")
    rows = s.behaviour_rows()
    assert {(r["animal"], r["towards"]) for r in rows} == {("Rex", "Tom"), ("Tom", "Rex")}
    if s.contacts_to_check(key):
        assert all("names not checked" in r.get("note", "") for r in rows)


def test_motifs_of_the_pair(qapp, social_video, tmp_path):
    """Motifs of the pair (docs/PARITY.md section 12): one subject per video, lanes shown for both animals, the
    groups compared video by video, exported as motif files with the videos' names."""
    import csv
    import shutil

    from vole.app.arena_fit import OpenFieldFit
    from vole.video import build_index

    res, tracks = social_video
    s = Session()
    s.set_assay_choice("social_interaction")
    s.out_dir = tmp_path / "results"
    c = np.array([[120, 40], [520, 40], [520, 440], [120, 440]], float) - 0.5
    keys = []
    for i in range(6):
        copy = tmp_path / f"pair{i}.mp4"
        shutil.copy(res.video_path, copy)
        v = s.add_video(copy)
        s.set_index(v.key, build_index(v.path))
        keys.append(v.key)
    s.set_fit(OpenFieldFit(corners=c, side_cm=40.0))
    s.duration_min = 0.0
    for i, k in enumerate(keys):
        s.set_subject(k, animal=f"Rex{i}, Tom{i}", group="a" if i < 3 else "b")
    import copy as _copy

    for i, k in enumerate(keys):  # each copy a little different, so the pairs differ
        t = _copy.deepcopy(tracks)
        t.position[:] += np.random.default_rng(i).normal(0, 3.0, t.position.shape)
        s.set_tracks(k, t)
    assert s.pairs_unavailable() == ""
    s.run_discovery(n_patterns=4, n_runs=2, method="pairs")
    assert s.discovery_method() == "pairs" and set(s.discovery.subjects) == set(keys)
    assert s.pattern_label(1) == "Motif 1"
    lanes0, lanes1 = s.pattern_lanes(f"{keys[0]}::0"), s.pattern_lanes(f"{keys[0]}::1")
    assert lanes0 and lanes0 == lanes1  # both animals show the pair's motifs
    assert "motifs of the pair" in s.discovery_words()
    assert s.discovery_comparison is not None and set(s.discovery_comparison["groups"]) == {"a", "b"}
    files = s.write_behaviour_files_in(tmp_path / "out")
    use = next(f for f in files if f.name == "motif_use.csv")
    rows = list(csv.reader(use.open(encoding="utf-8")))
    assert rows[0][:3] == ["recording", "group", "motif_1"] and rows[1][0] == "pair0.mp4" and rows[1][1] == "a"
    assert any("Motifs of the pair were found" in m for m in s.behaviour_methods())
    # the Groups step compares the pairs video by video
    assert s.comparable_groups() == ["a", "b"]
    c = s.compare_two_groups("a", "b", permutations=50)
    motif = next(r for r in c.rows if r.name.startswith("Motif"))
    dots = s.subject_group_values(motif)
    assert len(dots) == 6 and dots[0][0] == "Rex0 + Tom0"
    lone = Session()
    assert lone.pairs_unavailable()  # nothing analysed


def test_renaming_the_animals_renames_them_in_the_corrections(qapp, social_video, tmp_path):
    from vole.app.saved_session import open_session, save_session
    from vole.corrections import exchange_names

    s, key = _session(qapp, social_video, tmp_path)
    s.add_correction(key, exchange_names(100, "Rex", "Tom"))
    before = [dict(r.values) for _, r in s.results[key].analysis.results_by_animal]
    s.set_subject(key, animal="Ada, Bob")
    c = s.results[key].corrections[0]
    assert (c.individual, c.other) == ("Ada", "Bob")
    assert [n for n, _ in s.results[key].analysis.results_by_animal] == ["Ada", "Bob"]
    assert [r.values["distance_total"] for _, r in s.results[key].analysis.results_by_animal] == [b["distance_total"] for b in before]
    s.results[key].paths = {"tracks": str(tmp_path / "t.h5")}
    from vole.tracks import save_tracks

    save_tracks(s.results[key].tracks, tmp_path / "t.h5")
    t = Session()
    assert open_session(t, save_session(s)) == [] and len(t.results[key].corrections) == 1
    assert s.results[key].analysis.record["tracker"].get("splitter", "missing") is None
