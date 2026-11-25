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
    from vole.tracking.classical.multi import track_video_multi

    sc = Scenario(name="pair", duration_s=15.0, seed=307, arena=ArenaSpec.open_field(), animals=(
        MouseSpec(name="a", unstick=True, min_separation_lengths=0.4),
        MouseSpec(name="b", unstick=True, min_separation_lengths=0.4, follow=0, follow_share=1.0)))
    res = render_scenario(sc, tmp_path_factory.mktemp("social"))
    tracks = track_video_multi(res.video_path, context_for(res, n_animals=2))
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
