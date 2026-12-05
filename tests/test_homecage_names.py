"""Names across files (home cage, step H3): the cage's names given to one file's animals."""

from __future__ import annotations

import numpy as np
import pytest

from vole.homecage import names as hn
from vole.identity.crops import CROP_PX
from vole.tracks import FrameState, Tracks

FPS = 10.0
T = 600
TRUE = np.array([2, 0, 3, 1])  # the cage mouse each tracked animal is, before the listed contact


def _contact(s, e, who, listed, certain=False):  # noqa: ANN001, ANN202
    return {"start_s": s, "stop_s": e, "animals": who, "listed": listed,
            "online_margin": 0.95 if certain else 0.1, "backward": "agree" if certain else ""}


def _file(exchanged_at: float | None = 20.0, noise: float = 0.05):  # noqa: ANN202
    """Four tracked animals. With ``exchanged_at``, the tracker exchanged animals 0 and 1 in a listed contact
    there (so the file's names are wrong after it)."""
    t = np.arange(T) / FPS
    tr = Tracks.empty(t, individuals=[f"animal_{i + 1}" for i in range(4)])
    who = np.tile(TRUE, (T, 1))
    contacts = [_contact(5.0, 5.5, [2, 3], False, True), _contact(35.0, 35.5, [2, 3], False, True),
                _contact(50.0, 50.5, [2, 3], False, True)]
    if exchanged_at is not None:
        who[t > exchanged_at + 1.0, 0], who[t > exchanged_at + 1.0, 1] = TRUE[1], TRUE[0]
        contacts.append(_contact(exchanged_at, exchanged_at + 1.0, [0, 1], True))
    for a in range(4):
        tr.position[:, a, 0, 0] = 100.0 * who[:, a] + 10
        tr.position[:, a, 0, 1] = 50.0
        tr.state[:, a] = FrameState.GOOD
    for c in contacts:  # in a contact the animals are side by side
        inside = (t >= c["start_s"]) & (t <= c["stop_s"])
        mid = tr.position[inside][:, c["animals"], 0, 0].mean(1)
        for a in c["animals"]:
            tr.position[inside, a, 0, 0] = mid
    tr.attrs.update(contacts=contacts, animal_length_cm=9.0, px_per_cm=10.0)
    # five pictures a second of each animal, none during its contacts; a picture shows its mouse's mark (value)
    pics, animal, when, frame = [], [], [], []
    for f in range(0, T, 2):
        for a in range(4):
            if any(c["start_s"] <= t[f] <= c["stop_s"] and a in c["animals"] for c in contacts):
                continue
            pics.append(np.full((CROP_PX, CROP_PX), 10 * who[f, a] + 1, np.int8))
            animal.append(a)
            when.append(t[f])
            frame.append(f)
    fp = hn.FilePictures(np.stack(pics), np.array(animal), np.array(when), np.array(frame))
    return tr, fp, who


def _model(noise: float, monkeypatch):  # noqa: ANN001, ANN202
    centres = np.zeros((4, 8))
    centres[np.arange(4), np.arange(4)] = 5.0
    rng = np.random.default_rng(0)

    def fake_embed(net, pics, device="cpu"):  # noqa: ANN001, ANN202, ARG001
        k = (pics[:, 0, 0].astype(int) - 1) // 10
        return centres[k] + rng.normal(0, noise, (len(pics), 8))

    monkeypatch.setattr("vole.identity.learn.embed", fake_embed)
    return hn.CageModel(names=["a", "b", "c", "d"], centres=centres.copy(), spread=0.05 * np.sqrt(8),
                        network="light", baseline=1.0)


def test_names_follow_the_mice_across_a_listed_exchange(monkeypatch):
    tr, fp, who = _file()
    model = _model(0.05, monkeypatch)
    res = hn.name_file(model, fp, hn.file_fragments(fp, tr), tr, file="f")
    assert res.passed
    t = tr.time_s
    outside = ~((t >= 19.9) & (t <= 21.1))  # the listed contact and the frames bordering it
    assert np.array_equal(res.name[outside], who[outside])  # the listed exchange put right by the look
    assert (res.how[outside] > 0).mean() > 0.95
    assert (res.name[res.how > 0] == who[res.how > 0]).all()  # no sure name wrong, contact frames included
    shown = hn.cage_tracks(tr, res, model)
    assert shown.individuals == ["a", "b", "c", "d"]
    apart = outside.copy()
    for c in tr.attrs["contacts"]:
        apart &= ~((t >= c["start_s"]) & (t <= c["stop_s"]))
    for k in range(4):  # each cage mouse's track is that mouse all along
        assert np.allclose(shown.position[apart, k, 0, 0], 100.0 * k + 10)
    assert np.allclose(tr.position[apart, 0, 0, 0], 100.0 * who[apart, 0] + 10)  # the tracker's tracks unchanged


def test_a_file_whose_look_disagrees_with_certain_contacts_names_nothing_sure(monkeypatch):
    tr, fp, who = _file(exchanged_at=None)
    model = _model(0.05, monkeypatch)
    # pictures of animals 2 and 3 exchanged between the certain contacts: the look contradicts the tracking
    t = fp.time_s
    swap = ((t > 5.5) & (t < 35.0)) | (t > 50.5)
    a2, a3 = (fp.animal == 2) & swap, (fp.animal == 3) & swap
    fp.pics[a2], fp.pics[a3] = 10 * TRUE[3] + 1, 10 * TRUE[2] + 1
    res = hn.name_file(model, fp, hn.file_fragments(fp, tr), tr, file="f")
    assert not res.passed and (res.how == 0).all()
    assert model.name_again(res)


def test_elimination_and_drift(monkeypatch):
    tr, fp, who = _file(exchanged_at=None)
    model = _model(0.05, monkeypatch)
    keep = fp.animal != 1  # animal 1 is never seen apart (in the shelter all along, say)
    fp = hn.FilePictures(fp.pics[keep], fp.animal[keep], fp.time_s[keep], fp.frame[keep])
    res = hn.name_file(model, fp, hn.file_fragments(fp, tr), tr, file="f")
    assert (res.name[:, 1] == TRUE[1]).all() and (res.how[:, 1] == 2).all()  # the one name left
    far = _model(0.3, monkeypatch)  # marks grown out: pictures much further from the centres
    res2 = hn.name_file(far, *_with_frags(_file(exchanged_at=None)), file="g")
    assert res2.drift > hn.DRIFT_WARN * far.baseline and far.name_again(res2)


def _with_frags(f):  # noqa: ANN001, ANN202
    tr, fp, _ = f
    return fp, hn.file_fragments(fp, tr), tr


def test_cage_model_needs_distinct_names():
    m = hn.CageModel(names=["group_1", "group_2"], centres=np.zeros((2, 8)), spread=1.0, network="light")
    assert m.named({1: "rump", 0: "unmarked"}).names == ["rump", "unmarked"]
    with pytest.raises(ValueError):
        m.named(["x", "x"])


def test_a_name_no_animal_carries_leaves_that_mouse_unfound(monkeypatch):
    """When the names on a frame are not all known, each cage mouse still shows only the animal named as it
    (review H8: a kept permutation once put a sure name on another mouse's track)."""
    tr, fp, who = _file(exchanged_at=None)
    model = _model(0.05, monkeypatch)
    name = np.tile(TRUE, (T, 1))
    how = np.ones((T, 4), np.int8)
    name[300:, 0], how[300:, 0] = -1, 0  # animal 0 (mouse c) not named in the second half
    name[300:, 1], how[300:, 1] = 2, 0  # animal 1 (mouse a) guessed as mouse c, not sure
    res = hn.FileNames(file="f", name=name, how=how, passed=True, exam={}, drift=0.0, sure_share=0.0,
                       sure_means=None, record={})
    shown = hn.cage_tracks(tr, res, model)
    a, b, c, d = range(4)
    assert np.allclose(shown.position[:300, c, 0, 0], tr.position[:300, 0, 0, 0])  # first half: animal 0 is c
    assert np.allclose(shown.position[300:, c, 0, 0], tr.position[300:, 1, 0, 0])  # then the guess, not sure
    assert (shown.signals["name_sure"][300:, c] == 0).all()
    assert np.isnan(shown.position[300:, a, 0, 0]).all() and (shown.state[300:, a] == FrameState.NOT_FOUND).all()
    assert (shown.signals["name_sure"][300:, a] == 0).all()
    for k, animal in ((b, 3), (d, 2)):  # the sure ones keep their own tracks
        assert np.allclose(shown.position[:, k, 0, 0], tr.position[:, animal, 0, 0])
        assert (shown.signals["name_sure"][:, k] == 1).all()
