"""What separates two groups: effect sizes with intervals against the largest difference chance gives."""

from __future__ import annotations

import numpy as np
import pytest

from vole.behaviour.groups import group_differences, hedges_g, words


def _data(n_per_group: int, n_measures: int, shift: float, seed: int = 1):
    rng = np.random.default_rng(seed)
    animals = [f"a{i}" for i in range(2 * n_per_group)]
    groups = {k: ("saline" if i < n_per_group else "drug") for i, k in enumerate(animals)}
    measures = {}
    for m in range(n_measures):
        v = rng.normal(size=len(animals))
        if m == 0:
            v[n_per_group:] += shift  # only the first measure truly differs
        measures[f"m{m}"] = dict(zip(animals, v.tolist(), strict=True))
    return measures, groups


def test_hedges_g_matches_a_hand_calculation():
    a, b = np.array([1.0, 2.0, 3.0]), np.array([3.0, 4.0, 5.0])
    # pooled SD 1, difference 2, correction 1 - 3 / (4 * 6 - 9) = 0.8
    assert hedges_g(a, b) == pytest.approx(1.6)


def test_a_true_difference_ranks_first_and_beats_chance():
    measures, groups = _data(10, 20, shift=2.5)
    d = group_differences(measures, groups, "saline", "drug", permutations=4000, resamples=500)
    top = d.rows[0]
    assert top.name == "m0" and top.hedges_g > 1.5 and top.g_low > 0 and top.above_chance
    assert top.q < 0.05
    assert len(top.values_a) == 10 and len(top.values_b) == 10
    assert sum(r.above_chance for r in d.rows) <= 2
    assert "differ more than that: m0" in words(d)


def test_without_a_difference_nothing_beats_chance_usually():
    hits = 0
    for seed in range(10):
        measures, groups = _data(8, 20, shift=0.0, seed=seed)
        d = group_differences(measures, groups, "saline", "drug", permutations=300, resamples=100, seed=seed)
        hits += any(r.above_chance for r in d.rows)
        assert d.chance_max_g > 0.8  # 20 measures, 8 + 8 animals: the best of them looks large by chance
    assert hits <= 2  # about 5% expected


def test_too_few_animals_is_refused_in_words():
    measures, groups = _data(2, 3, shift=0.0)
    with pytest.raises(ValueError, match="at least three animals"):
        group_differences(measures, groups, "saline", "drug")


def test_a_measure_without_spread_gets_no_p_and_does_not_lower_the_others():
    measures, groups = _data(5, 5, shift=0.0, seed=3)
    before = group_differences(measures, groups, "saline", "drug", permutations=500, resamples=100)
    measures["flat"] = {k: 0.0 for k in groups}
    after = group_differences(measures, groups, "saline", "drug", permutations=500, resamples=100)
    flat = next(r for r in after.rows if r.name == "flat")
    assert np.isnan(flat.p) and np.isnan(flat.q) and not flat.above_chance
    q_before = {r.name: r.q for r in before.rows}
    assert all(abs(r.q - q_before[r.name]) < 1e-9 for r in after.rows if r.name != "flat")


def test_rounding_is_not_spread():
    """Values equal but for rounding (as when a resample draws one animal three times) give no effect size, not an
    enormous one; a real difference is unaffected."""
    x = 0.21
    a = np.array([x, np.nextafter(x, 1.0), x])
    assert np.isnan(hedges_g(a, a + 0.01))
    measures = {"m": {"a1": 0.20, "a2": 0.21, "a3": 0.21, "b1": 0.22, "b2": 0.22, "b3": 0.23}}
    groups = {k: k[0] for k in measures["m"]}
    r = group_differences(measures, groups, "a", "b", permutations=50, resamples=500).rows[0]
    assert np.isfinite(r.hedges_g) and abs(r.g_low) < 100 and abs(r.g_high) < 100
