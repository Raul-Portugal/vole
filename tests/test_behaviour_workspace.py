"""The Behaviours workspace: sources, hand scoring, training, detection, comparison, saving."""

import numpy as np
import pytest

from tests.test_behaviour import BODY, FLOOR, _tracks
from vole.behaviour.classify import TrainSettings
from vole.behaviour.workspace import RULES, Workspace, rules_for

FAST = TrainSettings(max_iter=40, folds=2)


def _video(seed: int):
    """Tracks of an animal that stretches now and then, and the true stretching bouts (seconds)."""
    rng = np.random.default_rng(seed)
    n = 1800
    width = np.full(n, BODY / 2) + rng.normal(0, 0.5, n)
    bouts = []
    t = 30
    while t < n - 90:
        d = int(rng.integers(30, 60))
        width[t:t + d] = BODY / 4 + rng.normal(0, 0.5, d)
        bouts.append((t / 30, (t + d) / 30))
        t += d + int(rng.integers(60, 200))
    return _tracks(n=n, width=width, speed_px_s=rng.normal(20, 5, n).clip(0)), bouts


def _trained(tmp_path=None):
    ws = Workspace()
    ws.add_behaviour_to_train("stretching")
    videos = {f"v{s}": _video(s) for s in range(3)}
    for k in ("v0", "v1"):
        tr, bouts = videos[k]
        ws.set_scoring(k, "stretching", bouts, (0.0, 60.0))
    feats = {k: ws.features(k, tr, FLOOR) for k, (tr, _) in videos.items()}
    ws.train("stretching", feats.__getitem__, FAST)
    return ws, videos


def test_sources_keys_and_rules():
    ws = Workspace()
    a = ws.add_rule("head_dip")
    b = ws.add_behaviour_to_train("Grooming")
    c = ws.add_behaviour_to_train("grooming slowly", key="g")
    assert len({a.key, b.key, c.key}) == 3
    with pytest.raises(ValueError, match="already"):
        ws.add_behaviour_to_train("head dip")
    assert {r.rule_id for r in rules_for("open_field")} == {"wall_rearing", "grooming", "stretch_attend"}
    zero = {r.rule_id: r for r in rules_for("zero_maze")}
    assert "head_dip_zero_maze" in zero and zero["head_dip_zero_maze"].standing == "unknown"  # checked on plus mazes only
    assert "head_dip" in {r.rule_id for r in rules_for("plus_maze")}
    assert all(r.standing in ("agrees", "rough", "poor", "unknown") for r in RULES.values())
    ws.remove("head dip")
    assert ws.behaviours() == ["Grooming", "grooming slowly"]


def test_training_needs_two_scored_videos_with_the_behaviour():
    ws = Workspace()
    ws.add_behaviour_to_train("stretching")
    assert "at least 2 videos" in ws.training_problem("stretching")
    ws.set_scoring("a", "stretching", [], (0, 30))
    ws.set_scoring("b", "stretching", [], (0, 30))
    assert "none of the scored stretches" in ws.training_problem("stretching")
    with pytest.raises(ValueError, match="empty"):
        ws.set_scoring("a", "stretching", [], (5, 5))


def test_train_detect_and_compare_honestly():
    ws, videos = _trained()
    assert "kappa" in ws.card_words("stretching")
    for k, (tr, _) in videos.items():
        res = ws.detect(k, tr, FLOOR, (0.0, 60.0))["stretching"]
        assert res["measures"]["bouts"] > 3
    # v2 was never scored: score it now and compare (the classifier did not learn from it)
    tr, truth = videos["v2"]
    ws.set_scoring("v2", "stretching", truth, (0.0, 60.0))
    c = ws.comparison("v2", "stretching")
    assert not c["trained_here"] and c["kappa"] > 0.85
    assert "kappa" in ws.comparison_words("v2", "stretching")
    assert ws.comparison("v0", "stretching")["trained_here"]
    assert "learned from this video" in ws.comparison_words("v0", "stretching")
    rows = ws.rows()
    assert {r["video"] for r in rows} == {"v0", "v1", "v2"} and all("seconds" in r for r in rows)
    assert "gradient-boosted" in " ".join(ws.methods_sentences())


def test_save_and_open_again(tmp_path):
    ws, videos = _trained()
    tr, _ = videos["v2"]
    before = ws.detect("v2", tr, FLOOR, (0.0, 60.0))["stretching"]["bouts"]
    d = ws.to_dict(tmp_path)
    again = Workspace.from_dict(d)
    assert again.scored_videos("stretching") == ["v0", "v1"]
    assert again.trained_on == ws.trained_on
    assert again.detect("v2", tr, FLOOR, (0.0, 60.0))["stretching"]["bouts"] == before
    with pytest.raises(ValueError, match="folder"):
        ws.to_dict(None)


def test_rule_and_untrained_behaviour_in_one_run():
    ws = Workspace()
    ws.add_rule("grooming")
    ws.add_behaviour_to_train("rearing")
    tr, _ = _video(0)
    res = ws.detect("v", tr, FLOOR, (0.0, 60.0))
    assert res["rearing"] == {"error": "not trained yet"}
    assert "bouts" in res["grooming"]
    assert ws.rows()[1]["note"] == "not trained yet"


def test_suggestions_avoid_what_is_scored():
    ws, videos = _trained()
    for k, (tr, _) in videos.items():
        ws.features(k, tr, FLOOR)
    picks = ws.suggestions("stretching", list(videos), n=4)
    assert len(picks) == 4
    for k, a, _b in picks:
        if k in ("v0", "v1"):
            assert a >= 60.0 - 1e-9  # scored up to 60 s


def test_two_animals_of_one_video_count_as_one_video():
    """Animals sharing a recording share its light and day: one must not be held out while the other trains."""
    from vole.behaviour.classify import assign_folds
    from vole.behaviour.workspace import video_of

    assert video_of("C:/a/b.mp4::1") == "C:/a/b.mp4" and video_of("C:/a/b.mp4") == "C:/a/b.mp4"
    ws = Workspace()
    ws.add_behaviour_to_train("stretching")
    ws.set_scoring("v.mp4::0", "stretching", [(1, 2)], (0, 30))
    ws.set_scoring("v.mp4::1", "stretching", [(3, 4)], (0, 30))
    assert "at least 2 videos" in ws.training_problem("stretching")
    ws.set_scoring("w.mp4::0", "stretching", [], (0, 30))
    assert "one video only" in ws.training_problem("stretching")
    ws.set_scoring("w.mp4::1", "stretching", [(5, 6)], (0, 30))
    assert ws.training_problem("stretching") is None
    videos = {k: _video(i)[0] for i, k in enumerate(["v.mp4::0", "v.mp4::1", "w.mp4::0", "w.mp4::1"])}
    exs = ws.examples("stretching", lambda k: ws.features(k, videos[k], FLOOR))
    fold = assign_folds(exs, 5)
    assert fold[0] == fold[1] and fold[2] == fold[3] and fold[0] != fold[2]
    ws.trained_on["stretching"] = ["v.mp4::0"]
    assert ws.trained_here("v.mp4::1", "stretching") and not ws.trained_here("w.mp4::0", "stretching")


def test_folds_spread_the_videos_with_the_behaviour():
    from vole.behaviour.classify import Example, assign_folds

    ft = Workspace().features("x", _video(0)[0], FLOOR)
    n = len(ft.time_s)
    on, off = np.zeros(n, bool), np.zeros(n, bool)
    on[100:200] = True
    exs = [Example(ft, off, np.ones(n, bool), f"n{i}") for i in range(4)] +           [Example(ft, on, np.ones(n, bool), f"p{i}") for i in range(2)]
    fold = assign_folds(exs, 5)
    assert fold[4] != fold[5]  # each training set sees the behaviour


def test_card_kappa_is_not_flattered_by_choosing_the_smoothing():
    ws, _ = _trained()
    held = ws.classifiers["stretching"].card["held_out"]
    assert held["smoothing_nested"] is True and np.isfinite(held["mean_kappa"])


def test_a_missing_classifier_file_keeps_everything_else(tmp_path):
    ws, videos = _trained()
    path = tmp_path / "shared.vole-classifier.json"
    clf = ws.classifiers["stretching"]
    clf.behaviour = "rearing"
    clf.save(path)
    clf.behaviour = "stretching"
    ws.add_classifier_file(path)
    ws.add_rule("grooming")
    d = ws.to_dict(tmp_path / "kept")
    assert any("opened" in p for p in d["trained"].values())  # a copy beside the results
    path.unlink()
    back = Workspace.from_dict(d)
    assert "rearing" in back.classifiers and back.scorings == ws.scorings  # read from the copy
    for f in (tmp_path / "kept").iterdir():
        f.unlink()
    back = Workspace.from_dict(d)
    assert back.behaviours() == ws.behaviours() and back.scorings == ws.scorings
    assert "rearing" not in back.classifiers and "moved" in back.missing["rearing"]
    tr, _ = videos["v2"]
    res = back.detect("v2", tr, FLOOR, (0.0, 60.0))
    assert "moved" in res["rearing"]["error"] and "bouts" in res["grooming"]


def test_exports_mark_videos_the_classifier_learned_from():
    ws, videos = _trained()
    for k, (tr, _) in videos.items():
        ws.detect(k, tr, FLOOR, (0.0, 60.0))
    rows = {r["video"]: r for r in ws.rows()}
    assert rows["v0"]["learned_from_this_video"] == "yes" and rows["v2"]["learned_from_this_video"] == ""
