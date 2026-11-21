"""Behaviour classifiers: NumPy trees equal scikit-learn's, training learns a scripted behaviour,
the file round-trips."""

import numpy as np
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier

from tests.test_behaviour import BODY, FLOOR, _tracks
from vole.behaviour.bouts import flags_from_bouts
from vole.behaviour.classify import BehaviourClassifier, Example, TrainSettings, TreeModel, train
from vole.behaviour.features import frame_features, windowed


def test_numpy_trees_equal_scikit_learn_with_missing_values():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(3000, 6))
    y = (x[:, 0] + np.abs(x[:, 1]) > 1).astype(int)
    x[rng.random(x.shape) < 0.1] = np.nan
    m = HistGradientBoostingClassifier(max_iter=30, class_weight="balanced", random_state=0).fit(x, y)
    tm = TreeModel.from_sklearn(m)
    assert np.abs(tm.proba(x) - m.predict_proba(x)[:, 1]).max() < 1e-9
    again = TreeModel.from_json(tm.to_json())
    assert np.abs(again.proba(x) - tm.proba(x)).max() == 0


def _example(seed: int) -> Example:
    """An animal that now and then stretches (narrow outline) for 1-2 s: the 'behaviour'."""
    rng = np.random.default_rng(seed)
    n = 1800
    width = np.full(n, BODY / 2) + rng.normal(0, 0.5, n)
    truth = np.zeros(n, bool)
    t = 30
    while t < n - 90:
        d = int(rng.integers(30, 60))
        truth[t:t + d] = True
        width[t:t + d] = BODY / 4 + rng.normal(0, 0.5, d)
        t += d + int(rng.integers(60, 200))
    tr = _tracks(n=n, width=width, speed_px_s=rng.normal(20, 5, n).clip(0))
    ft = windowed(frame_features(tr, 0, FLOOR))
    flags = flags_from_bouts(ft.time_s, [(a / 30, b / 30) for a, b in _runs(truth)])
    return Example(ft, flags, np.ones(len(flags), bool), f"video {seed}")


def _runs(flag):
    padded = np.r_[False, flag, False]
    return list(zip(np.flatnonzero(~padded[:-1] & padded[1:]), np.flatnonzero(padded[:-1] & ~padded[1:]), strict=True))


def test_training_learns_a_scripted_behaviour_and_round_trips(tmp_path):
    examples = [_example(s) for s in range(3)]
    clf = train(examples, "stretch", TrainSettings(max_iter=40, folds=3))
    assert clf.card["held_out"]["mean_kappa"] > 0.9
    assert clf.card["labelled_bouts"] > 10
    new = _example(7)
    bouts = clf.detect(new.features)
    detected = flags_from_bouts(new.features.time_s, bouts)
    assert (detected == new.flags).mean() > 0.95
    path = tmp_path / "stretch.vole-classifier.json"
    fp = clf.save(path)
    loaded = BehaviourClassifier.load(path)
    assert loaded.detect(new.features) == bouts
    assert loaded.fingerprint == fp


def test_refuses_what_it_cannot_do():
    ex = _example(0)
    with pytest.raises(ValueError, match="two videos"):
        train([ex], "stretch")
    clf = train([ex, _example(1)], "stretch", TrainSettings(max_iter=10, folds=2))
    base = frame_features(_tracks(n=100), 0, FLOOR)  # not windowed: columns missing
    with pytest.raises(ValueError, match="lack features"):
        clf.probability(base)


def test_a_feature_never_known_is_left_out():
    exs = [_example(0), _example(1)]
    for ex in exs:
        ex.features.values[:, ex.features.names.index("area")] = np.nan
    clf = train(exs, "stretch", TrainSettings(max_iter=10, folds=2))
    assert "area" not in clf.columns and "length" in clf.columns
