"""What separates two groups of animals: every per-animal measure (a discovered pattern's share of time, a named
behaviour's time, a classic measure such as centre time) ranked by how far apart the two groups are, with what
chance alone would give.

Searching many measures for the one that "best separates" the groups finds a large difference by chance alone
when groups are small (8-12 animals, 20-40 measures). So each row carries its effect size (Hedges' g) with a 95%
interval from resampling the animals, a permutation p (group labels shuffled between animals) and the
Benjamini-Hochberg q over all the rows; and the table carries the *largest* |g| seen when the labels are shuffled
(its 95th percentile over the same permutations): a measure whose |g| is below that line is no larger than the
best of many measures would be by chance. No Qt.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .discover import _bh


@dataclass
class Difference:
    """One measure compared between two groups (B minus A, in pooled standard deviations)."""

    name: str
    kind: str  # "pattern", "behaviour", "measure"
    mean_a: float
    mean_b: float
    n_a: int
    n_b: int
    hedges_g: float
    g_low: float  # 95% interval from resampling animals within each group
    g_high: float
    p: float  # permutation p (two-sided, on |g|)
    q: float = float("nan")  # Benjamini-Hochberg over every row of the table
    above_chance: bool = False  # |g| above the 95th percentile of the largest |g| with labels shuffled
    values_a: list[float] = field(default_factory=list)  # each animal's value, for a dot per animal
    values_b: list[float] = field(default_factory=list)
    note: str = ""  # e.g. "pattern not stable across fits"

    def to_row(self) -> dict:
        return {"measure": self.name, "kind": self.kind, "mean_a": _r(self.mean_a), "mean_b": _r(self.mean_b),
                "n_a": self.n_a, "n_b": self.n_b, "hedges_g": _r(self.hedges_g), "g_95_low": _r(self.g_low),
                "g_95_high": _r(self.g_high), "p": _r(self.p), "q": _r(self.q),
                "above_chance": self.above_chance, "note": self.note}


@dataclass
class GroupDifferences:
    group_a: str
    group_b: str
    rows: list[Difference]  # largest |g| first
    chance_max_g: float  # 95th percentile of the largest |g| over all rows when the group labels are shuffled
    permutations: int
    min_p: float  # the smallest p-value these group sizes allow
    warning: str = ""


def _r(x: float) -> float | None:
    return None if x is None or not np.isfinite(x) else round(float(x), 4)


NO_SPREAD = 1e-9  # a pooled SD below this share of the values' size is rounding, not spread (equal values)


def hedges_g(a: np.ndarray, b: np.ndarray) -> float:
    """(mean b - mean a) / pooled SD, with the small-sample correction. NaN when it cannot be computed."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return float("nan")
    pooled = math.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    if pooled <= NO_SPREAD * max(float(np.abs(np.concatenate([a, b])).max()), 1e-300):
        return float("nan")
    return float((b.mean() - a.mean()) / pooled * (1 - 3 / (4 * (na + nb) - 9)))


def _g_matrix(values: np.ndarray, is_b: np.ndarray) -> np.ndarray:
    """Hedges' g of every column at once (rows: animals)."""
    a, b = values[~is_b], values[is_b]
    na, nb = len(a), len(b)
    va = a.var(axis=0, ddof=1) if na > 1 else np.full(values.shape[1], np.nan)
    vb = b.var(axis=0, ddof=1) if nb > 1 else np.full(values.shape[1], np.nan)
    pooled = np.sqrt(((na - 1) * va + (nb - 1) * vb) / max(na + nb - 2, 1))
    with np.errstate(divide="ignore", invalid="ignore"):
        g = (b.mean(axis=0) - a.mean(axis=0)) / pooled
    g[~np.isfinite(g) | (pooled <= NO_SPREAD * np.abs(values).max(axis=0))] = np.nan
    return g * (1 - 3 / (4 * (na + nb) - 9))


def group_differences(measures: dict[str, dict[str, float]], groups: dict[str, str], group_a: str, group_b: str,
                      kinds: dict[str, str] | None = None, notes: dict[str, str] | None = None,
                      permutations: int = 2000, resamples: int = 2000, seed: int = 0) -> GroupDifferences:
    """``measures``: measure name -> {animal: value}; ``groups``: animal -> group. Only animals of ``group_a`` and
    ``group_b`` with a value for every measure are used (a measure missing for many animals is better left
    out by the caller). Rows are sorted by |g|, largest first."""
    names = list(measures)
    animals = [k for k, g in groups.items() if g in (group_a, group_b)
               and all(k in measures[m] and np.isfinite(measures[m][k]) for m in names)]
    is_b = np.array([groups[k] == group_b for k in animals])
    na, nb = int((~is_b).sum()), int(is_b.sum())
    if na < 3 or nb < 3:
        raise ValueError(f"comparing needs at least three animals in each group ({group_a}: {na}, {group_b}: {nb}): "
                         "with two, a group's spread, and so the effect size, means nothing")
    values = np.array([[measures[m][k] for m in names] for k in animals], float)
    g = _g_matrix(values, is_b)
    rng = np.random.default_rng(seed)
    ge = np.zeros(len(names))
    max_null = np.zeros(permutations)
    for i in range(permutations):
        perm = rng.permutation(is_b)
        gp = np.abs(_g_matrix(values, perm))
        ge += np.nan_to_num(gp, nan=0.0) >= np.abs(np.nan_to_num(g, nan=np.inf)) - 1e-12
        max_null[i] = np.nanmax(gp) if np.isfinite(gp).any() else 0.0
    p = (ge + 1) / (permutations + 1)
    # a measure without spread in the two groups has no effect size: no p either, and it is left out of the
    # correction (it would lower every other row's q)
    defined = np.isfinite(g)
    p[~defined] = np.nan
    q = np.full(len(names), np.nan)
    if defined.any():
        q[defined] = _bh(p[defined])
    chance = float(np.percentile(max_null, 95))
    # intervals: resample animals within each group
    ia, ib = np.flatnonzero(~is_b), np.flatnonzero(is_b)
    boot = np.empty((resamples, len(names)))
    for i in range(resamples):
        pick = np.concatenate([rng.choice(ia, na), rng.choice(ib, nb)])
        boot[i] = _g_matrix(values[pick], is_b[pick])
    low, high = np.full(len(names), np.nan), np.full(len(names), np.nan)
    some = np.isfinite(boot).any(axis=0)  # a measure without spread in every resample has no interval
    if some.any():
        low[some] = np.nanpercentile(boot[:, some], 2.5, axis=0)
        high[some] = np.nanpercentile(boot[:, some], 97.5, axis=0)
    distinct = math.comb(na + nb, nb)
    min_p = max(1.0 / (permutations + 1), 1.0 / distinct)
    rows = []
    for j, m in enumerate(names):
        a, b = values[~is_b, j], values[is_b, j]
        rows.append(Difference(m, (kinds or {}).get(m, "measure"), float(a.mean()), float(b.mean()), na, nb,
                               float(g[j]), float(low[j]), float(high[j]), float(p[j]), float(q[j]),
                               bool(np.isfinite(g[j]) and abs(g[j]) > chance), a.tolist(), b.tolist(),
                               (notes or {}).get(m, "")))
    rows.sort(key=lambda d: -abs(d.hedges_g) if np.isfinite(d.hedges_g) else 0.0)
    warning = ""
    if min(na, nb) < 8:
        warning = (f"With {min(na, nb)} animals in the smaller group the effect sizes and their intervals are rough "
                   "(the intervals are likely too narrow). ")
    if min_p * int(defined.sum()) > 0.05:
        warning += (f"With {na} and {nb} animals the smallest possible p-value is {min_p:.3g}; after correcting for "
                    f"{int(defined.sum())} measures none can be significant on its own. Read the effect sizes against "
                    "the chance line.")
    return GroupDifferences(group_a, group_b, rows, chance, permutations, min_p, warning)


def words(d: GroupDifferences) -> str:
    """One plain sentence on the table, for the top of the Groups view and the methods text."""
    n = len(d.rows)
    above = [r for r in d.rows if r.above_chance]
    head = (f"{n} measures compared between {d.group_a} ({d.rows[0].n_a if d.rows else 0} animals) and "
            f"{d.group_b} ({d.rows[0].n_b if d.rows else 0} animals). By chance alone the largest of {n} differences "
            f"would reach |g| = {d.chance_max_g:.2f} (95th percentile, group labels shuffled {d.permutations} times). ")
    if not above:
        return head + "No measure differs more than that."
    names = ", ".join(r.name for r in above[:5]) + ("..." if len(above) > 5 else "")
    return head + f"{len(above)} differ more than that: {names}."
