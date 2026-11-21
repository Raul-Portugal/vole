"""Discovery without labels on scripted animals whose behaviour is known."""

import numpy as np

from tests.test_behaviour import BODY, FLOOR, _tracks
from vole.behaviour.discover import (
    DiscoverSettings,
    adjusted_rand,
    compare_groups,
    discover_patterns,
    pattern_table,
)


def _animal(seed: int, stretched_share: float):
    """Walks normally, and for ``stretched_share`` of the time creeps stretched and slow (2-4 s bouts)."""
    rng = np.random.default_rng(seed)
    n = 3600
    width = np.full(n, BODY / 2) + rng.normal(0, 0.4, n)
    speed = rng.normal(60, 8, n).clip(0)
    t = 0
    while t < n - 120:
        d = int(rng.integers(60, 120))
        if rng.random() < stretched_share:
            width[t:t + d] = BODY / 4 + rng.normal(0, 0.4, d)
            speed[t:t + d] = rng.normal(5, 2, d).clip(0)
        t += d
    return _tracks(n=n, width=width, speed_px_s=speed)


SETTINGS = DiscoverSettings(n_patterns=3, n_runs=3, max_iter=25)


def test_patterns_recover_the_scripted_states_and_are_stable():
    subjects = {f"a{i}": (_animal(i, 0.4), FLOOR) for i in range(4)}
    res = discover_patterns(subjects, SETTINGS)
    assert res.n_patterns == 3 and len(res.subjects) == 4
    two = discover_patterns(subjects, DiscoverSettings(n_patterns=2, n_runs=3, max_iter=25))
    assert two.stability["agreement_between_runs_ari_mean"] > 0.8
    rows = pattern_table(res)
    assert abs(sum(r["share"] for r in rows) - 1) < 1e-6
    slow = [r for r in rows if r["means"]["speed"] < 0.5]  # body lengths per second
    assert slow and all(r["means"]["elongation"] > 2.5 for r in slow)
    assert adjusted_rand(np.array([0, 0, 1, 1]), np.array([5, 5, 2, 2])) == 1.0


def test_groups_differ_only_where_they_do():
    subjects = {f"low{i}": (_animal(i, 0.15), FLOOR) for i in range(5)}
    subjects |= {f"high{i}": (_animal(10 + i, 0.6), FLOOR) for i in range(5)}
    res = discover_patterns(subjects, SETTINGS)
    real = compare_groups(res, {k: k.rstrip("0123456789") for k in subjects}, permutations=500)
    assert min(p["p"] for p in real["patterns"]) < 0.05 and real["overall"]["p"] < 0.05
    low = [k for k in subjects if k.startswith("low")]
    null = compare_groups(res, {k: ("x" if i < 2 else "y") for i, k in enumerate(low)}, permutations=200)
    assert null["warning"]  # 2 against 3 animals: no pattern can be significant after correction
    assert null["overall"]["min_p"] == 0.1


def test_pattern_examples_spread_over_recordings_and_use_by_group():
    from vole.behaviour.discover import DiscoverResult, pattern_examples, pattern_use_by_group

    t = np.arange(40) / 10.0
    lab_a = np.array([0] * 10 + [1] * 5 + [0] * 25)  # pattern 0: 1.0 s, then 2.5 s
    lab_b = np.array([1] * 20 + [0] * 8 + [1] * 12)  # pattern 0: 0.8 s
    res = DiscoverResult(subjects=["a", "b"], features=["x"], times={"a": t, "b": t},
                         labels={"a": lab_a, "b": lab_b}, segments={"a": np.zeros(40, int), "b": np.zeros(40, int)},
                         means=np.zeros((2, 1)), raw_means=np.zeros((2, 1)), settings={"rate_hz": 10.0})
    ex = pattern_examples(res, 0, k=3)
    assert {e[0] for e in ex[:2]} == {"a", "b"}  # one per recording first
    assert len(ex) == 3 and all(b > a for _, a, b in ex)
    assert pattern_examples(res, 5) == []
    use = pattern_use_by_group(res, {"a": "saline", "b": "drug"}, 0)
    assert [g for g, *_ in use] == ["drug", "saline"]
    assert abs(use[1][1] - 35 / 40) < 1e-9 and use[0][3] == 1
