"""Discovery without labels: recurring patterns of movement, and how groups of animals differ in them.

Plan: `docs/PHENOTYPING.md` section 4.6. Exploratory by design: patterns are numbered, never named by
the software, and described by their posture and movement and by example moments.

Method (reimplemented from published ideas; no code copied, see `docs/notes/licence-boundaries.md`):

* **Input**: posture and movement features of each animal (`vole.behaviour.features`, in body lengths and
  seconds; nothing about place in the arena), averaged over ``smooth_s``, on a ``rate_hz`` grid inside the
  analysis window. Moments with any feature unknown are left out; the recording is cut there.
* **Reduction**: z-scored over all animals together, then principal components keeping ``variance_kept``.
* **Patterns**: a hidden Markov model with one Gaussian (diagonal covariance) per pattern, fitted by EM over
  all animals at once. Self-transitions get extra prior weight (``stickiness``), so patterns last a
  behavioural timescale rather than flicker, the idea of MoSeq's sticky models (Wiltschko et al. 2015,
  Weinreb et al. 2024). Each moment then takes its most likely pattern (Viterbi).
* **Stability is part of the result** (keypoint-MoSeq's authors found runs differ between random starts):
  ``n_runs`` fits from different starts; the best by likelihood is kept; agreement between runs is the
  adjusted Rand index; a pattern is *stable* when, in most other runs, some pattern covers at least half of
  the same moments (Jaccard >= 0.5).
* **Groups** (:func:`compare_groups`): per animal, the share of time in each pattern and the transitions
  between patterns. Permutation tests shuffle *animals* between groups; effect sizes beside p-values;
  Benjamini-Hochberg across patterns; one overall test of the transitions (the idea of BehaviorFlow,
  von Ziegler et al. 2024: the whole pattern of transitions gains power with small groups). The smallest
  p-value the group sizes allow is reported, with a warning when no single pattern could be significant.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from itertools import combinations

import numpy as np

from .features import frame_features

FEATURES = ("speed", "turning", "length", "width", "elongation", "eccentricity", "length_change", "area_change",
            "nose_to_centre", "tail_to_centre", "nose_speed_own", "body_motion", "head_angle", "ear_spread")
GRID_HZ = 30.0
# Social motifs (docs/PARITY.md section 12; the idea of SBeA, Han et al. 2024, and DeepOF, Miranda et al. 2023, from
# their papers): a pair of animals is one subject, described by what the two do together, each feature taken for both
# animals and sorted (the nearer / farther, the slower / faster) so the animals' names do not matter.
PAIR_FEATURES = ("pair_distance", "nose_to_nose", "relative_heading", "closing_speed",
                 "nose_to_body_near", "nose_to_body_far", "nose_to_tail_near", "nose_to_tail_far",
                 "facing_near", "facing_far", "speed_low", "speed_high", "length_low", "length_high",
                 "body_motion_low", "body_motion_high", "head_angle_low", "head_angle_high")


@dataclass(frozen=True)
class DiscoverSettings:
    n_patterns: int = 20
    rate_hz: float = 10.0
    smooth_s: float = 0.2
    variance_kept: float = 0.9
    stickiness: float = 1.0  # self-transitions get this many times each pattern's weight extra (1: the
    # chance of leaving a pattern about halves, so typical durations about double)
    n_runs: int = 5
    max_iter: int = 40
    tolerance: float = 1e-4  # stop when the log-likelihood per moment improves less than this
    window_s: tuple[float, float] | None = None  # analysis window (None: whole recording)
    seed: int = 0
    pairs: bool = False  # True: each subject is a pair of animals (social motifs, PAIR_FEATURES)
    features: tuple[str, ...] | None = None  # override the feature list (evaluation)


@dataclass
class DiscoverResult:
    subjects: list[str]
    features: list[str]
    times: dict[str, np.ndarray]  # subject -> moments used (s)
    labels: dict[str, np.ndarray]  # subject -> pattern per moment
    segments: dict[str, np.ndarray]  # subject -> index of the unbroken stretch each moment belongs to
    means: np.ndarray  # (K, F) pattern means of the features, in z-units
    raw_means: np.ndarray  # (K, F) in the features' own units
    stability: dict = field(default_factory=dict)
    settings: dict = field(default_factory=dict)

    @property
    def n_patterns(self) -> int:
        return self.means.shape[0]

    def usage(self, subject: str) -> np.ndarray:
        lab = self.labels[subject]
        return np.bincount(lab, minlength=self.n_patterns) / max(len(lab), 1)

    def transitions(self, subject: str) -> np.ndarray:
        """(K, K) counts of changes from one pattern to another (within unbroken stretches)."""
        lab, seg = self.labels[subject], self.segments[subject]
        k = self.n_patterns
        out = np.zeros((k, k))
        change = (lab[1:] != lab[:-1]) & (seg[1:] == seg[:-1])
        np.add.at(out, (lab[:-1][change], lab[1:][change]), 1)
        return out

    def bouts(self, subject: str) -> list[tuple[float, float, int]]:
        """(start, stop, pattern) of every bout."""
        lab, t, seg = self.labels[subject], self.times[subject], self.segments[subject]
        if not len(lab):
            return []
        step = 1.0 / self.settings.get("rate_hz", 10.0)
        cut = np.flatnonzero((lab[1:] != lab[:-1]) | (seg[1:] != seg[:-1])) + 1
        starts = np.r_[0, cut]
        stops = np.r_[cut, len(lab)]
        return [(float(t[a]), float(t[b - 1] + step), int(lab[a])) for a, b in zip(starts, stops, strict=True)]


# ----------------------------------------------------------------------------------------- data
def _usable_features(ft, wanted: tuple[str, ...] = FEATURES) -> list[str]:  # noqa: ANN001
    return [n for n in wanted if n in ft.names and np.isfinite(ft.column(n)).mean() > 0.5]


def pair_features(tracks, arena=None, rate_hz: float = GRID_HZ):  # noqa: ANN001, ANN201 - FeatureTable
    """The features of a pair of animals (the first two of ``tracks``) as one subject: shared ones (distance, nose
    to nose, relative heading, closing speed) and, for each animal's own or directed feature, the lower and the
    higher of the two (``PAIR_FEATURES``). Body lengths are each animal's own; NaN where either is not found."""
    from .features import FeatureTable

    if tracks.n_individuals < 2:
        raise ValueError("social motifs need two animals in the video")
    a, b = frame_features(tracks, 0, arena, rate_hz), frame_features(tracks, 1, arena, rate_hz)

    def col(ft, name: str) -> np.ndarray:  # noqa: ANN001
        for n in (name, f"{name}:other", f"{name}:{tracks.individuals[1 - tracks.individuals.index(ft.individual)]}"):
            if n in ft.names:
                return ft.column(n).astype(float)
        return np.full(len(ft.time_s), np.nan)

    cols: dict[str, np.ndarray] = {
        "pair_distance": 0.5 * (col(a, "pair_distance") + col(b, "pair_distance")),
        "nose_to_nose": 0.5 * (col(a, "nose_to_nose") + col(b, "nose_to_nose")),
        "relative_heading": col(a, "relative_heading"),
        "closing_speed": 0.5 * (col(a, "closing_speed") + col(b, "closing_speed")),
    }
    for name, low, high in (("nose_to_body", "near", "far"), ("nose_to_tail", "near", "far"), ("facing", "near", "far"),
                            ("speed", "low", "high"), ("length", "low", "high"), ("body_motion", "low", "high"),
                            ("head_angle", "low", "high")):
        x, y = col(a, name), col(b, name)
        if name == "head_angle":
            x, y = np.abs(x), np.abs(y)
        with np.errstate(invalid="ignore"):
            cols[f"{name}_{low}"] = np.fmin(x, y) if np.isfinite(x).any() and np.isfinite(y).any() else x * np.nan
            cols[f"{name}_{high}"] = np.fmax(x, y) if np.isfinite(x).any() and np.isfinite(y).any() else x * np.nan
    known = a.known & b.known
    names = [n for n in PAIR_FEATURES if n in cols]
    values = np.stack([cols[n] for n in names], 1).astype(np.float32)
    values[~known] = np.nan
    frame = np.where(known, a.frame, -1)
    return FeatureTable(a.time_s, frame, names, values, f"{tracks.individuals[0]} + {tracks.individuals[1]}",
                        a.body_length_px, ["pair"], units={n: "" for n in names}, px_per_cm=a.px_per_cm)


def _subject_matrix(tracks, arena, individual: int, s: DiscoverSettings, names: list[str] | None,  # noqa: ANN001
                    ft=None, window_abs: tuple[float, float] | None = None):  # noqa: ANN001
    """``window_abs``: the subject's own analysis window in the video's timestamps (as the application
    has it); ``s.window_s`` is relative to the first frame (the evaluation tools')."""
    ft = ft if ft is not None else frame_features(tracks, individual, arena)
    names = names or _usable_features(ft)
    from .features import _rolling

    n = max(1, int(round(s.smooth_s * GRID_HZ)))
    n += 1 - n % 2
    cols = []
    for name in names:
        x = ft.column(name).astype(float) if name in ft.names else np.full(len(ft.time_s), np.nan)
        cols.append(_rolling(x, n)[0])
    x = np.stack(cols, axis=1)
    step = max(1, int(round(GRID_HZ / s.rate_hz)))
    keep = np.zeros(len(ft.time_s), bool)
    keep[::step] = True
    if s.window_s is not None:
        t0 = ft.time_s[0] + 0.0
        keep &= (ft.time_s >= t0 + s.window_s[0]) & (ft.time_s < t0 + s.window_s[1])
        trial = tracks.attrs.get("trial_start_s")
        if trial is not None:
            keep &= ft.time_s >= float(trial)
    if window_abs is not None:
        keep &= (ft.time_s >= float(window_abs[0])) & (ft.time_s < float(window_abs[1]))
    ok = keep & np.isfinite(x).all(axis=1) & ft.known
    idx = np.flatnonzero(ok)
    seg = np.cumsum(np.r_[1, np.diff(idx) > step]) - 1 if len(idx) else np.zeros(0, int)
    return names, x[idx], ft.time_s[idx], seg


def _kmeans_pp(x: np.ndarray, k: int, rng: np.random.Generator, iterations: int = 20) -> np.ndarray:
    centres = [x[rng.integers(len(x))]]
    d2 = ((x - centres[0]) ** 2).sum(axis=1)
    for _ in range(1, k):
        p = d2 / d2.sum() if d2.sum() > 0 else None
        centres.append(x[rng.choice(len(x), p=p)])
        d2 = np.minimum(d2, ((x - centres[-1]) ** 2).sum(axis=1))
    c = np.array(centres)
    for _ in range(iterations):
        lab = np.argmin(((x[:, None, :] - c[None]) ** 2).sum(axis=2), axis=1)
        for j in range(k):
            if (lab == j).any():
                c[j] = x[lab == j].mean(axis=0)
    return c


# ----------------------------------------------------------------------------------------- the model
def _log_emission(x: np.ndarray, mu: np.ndarray, var: np.ndarray) -> np.ndarray:
    return -0.5 * (((x[:, None, :] - mu[None]) ** 2 / var[None]).sum(axis=2)
                   + np.log(2 * np.pi * var).sum(axis=1)[None])


def _forward_backward(logb: np.ndarray, log_a: np.ndarray, log_pi: np.ndarray, starts: np.ndarray):  # noqa: ANN202
    """Posteriors (T, K), expected transition counts (K, K) and log-likelihood, over independent stretches."""
    t_all, k = logb.shape
    a = np.exp(log_a)
    gamma = np.zeros((t_all, k))
    xi = np.zeros((k, k))
    loglik = 0.0
    bounds = np.r_[starts, t_all]
    for s0, s1 in zip(bounds[:-1], bounds[1:], strict=True):
        m = logb[s0:s1].max(axis=1, keepdims=True)
        b = np.exp(logb[s0:s1] - m)
        n = s1 - s0
        alpha = np.zeros((n, k))
        c = np.zeros(n)
        alpha[0] = np.exp(log_pi) * b[0]
        c[0] = alpha[0].sum()
        alpha[0] /= c[0]
        for t in range(1, n):
            alpha[t] = (alpha[t - 1] @ a) * b[t]
            c[t] = alpha[t].sum()
            alpha[t] /= c[t]
        beta = np.ones((n, k))
        for t in range(n - 2, -1, -1):
            beta[t] = (a @ (b[t + 1] * beta[t + 1])) / c[t + 1]
            xi += a * np.outer(alpha[t], b[t + 1] * beta[t + 1]) / c[t + 1]
        gamma[s0:s1] = alpha * beta
        loglik += float(np.log(c).sum() + m.sum())
    return gamma, xi, loglik


def _viterbi(logb: np.ndarray, log_a: np.ndarray, log_pi: np.ndarray, starts: np.ndarray) -> np.ndarray:
    t_all, k = logb.shape
    out = np.zeros(t_all, int)
    bounds = np.r_[starts, t_all]
    for s0, s1 in zip(bounds[:-1], bounds[1:], strict=True):
        n = s1 - s0
        delta = log_pi + logb[s0]
        back = np.zeros((n, k), int)
        for t in range(1, n):
            cand = delta[:, None] + log_a
            back[t] = np.argmax(cand, axis=0)
            delta = cand[back[t], np.arange(k)] + logb[s0 + t]
        path = np.zeros(n, int)
        path[-1] = int(np.argmax(delta))
        for t in range(n - 1, 0, -1):
            path[t - 1] = back[t, path[t]]
        out[s0:s1] = path
    return out


def _fit(x: np.ndarray, starts: np.ndarray, s: DiscoverSettings, seed: int) -> tuple[np.ndarray, float, tuple]:
    rng = np.random.default_rng(seed)
    k = s.n_patterns
    sample = x if len(x) <= 50000 else x[rng.choice(len(x), 50000, replace=False)]
    best = None
    for _ in range(5):  # the start decides where EM ends up: keep the tightest of several k-means++ starts
        c = _kmeans_pp(sample, k, rng)
        inertia = float(((sample[:, None, :] - c[None]) ** 2).sum(axis=2).min(axis=1).sum())
        if best is None or inertia < best[0]:
            best = (inertia, c)
    mu = best[1]
    var = np.tile(x.var(axis=0) + 1e-3, (k, 1))
    a = np.full((k, k), 0.1 / (k - 1))
    np.fill_diagonal(a, 0.9)
    pi = np.full(k, 1.0 / k)
    last = -np.inf
    for _ in range(s.max_iter):
        logb = _log_emission(x, mu, var)
        gamma, xi, ll = _forward_backward(logb, np.log(a), np.log(pi), starts)
        w = gamma.sum(axis=0) + 1e-9
        mu = (gamma.T @ x) / w[:, None]
        var = (gamma.T @ (x**2)) / w[:, None] - mu**2
        var = np.maximum(var, 1e-3)
        counts = xi + 1e-3 + np.diag(s.stickiness * w)
        a = counts / counts.sum(axis=1, keepdims=True)
        pi = gamma[starts].sum(axis=0) + 1e-3
        pi /= pi.sum()
        if ll - last < s.tolerance * len(x):
            last = ll
            break
        last = ll
    labels = _viterbi(_log_emission(x, mu, var), np.log(a), np.log(pi), starts)
    return labels, last, (mu, var, a, pi)


def adjusted_rand(a: np.ndarray, b: np.ndarray) -> float:
    """Adjusted Rand index of two labellings of the same moments (1: identical up to renaming; about 0: chance)."""
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    table = np.zeros((ai.max() + 1, bi.max() + 1))
    np.add.at(table, (ai, bi), 1)

    def pairs(v: np.ndarray) -> float:
        return float((v * (v - 1) / 2).sum())

    n = len(a)
    index = pairs(table)
    expected = pairs(table.sum(axis=1)) * pairs(table.sum(axis=0)) / (n * (n - 1) / 2)
    top = 0.5 * (pairs(table.sum(axis=1)) + pairs(table.sum(axis=0)))
    return float((index - expected) / (top - expected)) if top != expected else 1.0


def _stable_patterns(best: np.ndarray, others: list[np.ndarray], k: int) -> list[bool]:
    out = []
    for j in range(k):
        mine = best == j
        if not mine.any():
            out.append(False)
            continue
        hits = 0
        for o in others:
            jac = max((np.sum(mine & (o == m)) / np.sum(mine | (o == m))) for m in np.unique(o[mine]))
            hits += jac >= 0.5
        out.append(hits >= max(1, math.ceil(len(others) / 2)))
    return out


def discover_patterns(subjects: dict[str, tuple], settings: DiscoverSettings | None = None,
                      progress=None) -> DiscoverResult:  # noqa: ANN001
    """``subjects``: name -> (tracks, arena), (tracks, arena, individual) or (tracks, arena, individual,
    window) with the window in the video's own timestamps. Fits ``n_runs`` models. The features used are
    those every subject has (a subject lacking one would otherwise drop out unseen)."""
    s = settings or DiscoverSettings()
    wanted = s.features or (PAIR_FEATURES if s.pairs else FEATURES)
    fts = {}
    for subj, spec in subjects.items():
        tracks, arena, *rest = spec
        fts[subj] = pair_features(tracks, arena) if s.pairs else frame_features(tracks, rest[0] if rest else 0, arena)
    usable = [set(_usable_features(ft, wanted)) for ft in fts.values()]
    names: list[str] | None = [n for n in wanted if all(n in u for u in usable)] if usable else None
    if not names:
        raise ValueError("the recordings have no posture or movement feature in common")
    data = {}
    for subj, spec in subjects.items():
        tracks, arena, *rest = spec
        window = rest[1] if len(rest) > 1 else None
        names, x, t, seg = _subject_matrix(tracks, arena, rest[0] if rest else 0, s, names, fts[subj], window)
        data[subj] = (x, t, seg)
    order = [k for k in subjects if len(data[k][0]) > 1]
    if len(order) < 2:
        raise ValueError("discovery needs at least two recordings with the animal found")
    x_all = np.concatenate([data[k][0] for k in order])
    seg_offset = 0
    starts = []
    pos = 0
    for k in order:
        seg = data[k][2]
        firsts = np.flatnonzero(np.r_[True, seg[1:] != seg[:-1]])
        starts += list(pos + firsts)
        pos += len(seg)
        seg_offset += 1
    starts = np.array(starts)
    varies = x_all.std(axis=0) > 1e-6  # a feature that never changes says nothing
    names = [n for n, v in zip(names, varies, strict=True) if v]
    x_all = x_all[:, varies]
    mean, sd = x_all.mean(axis=0), x_all.std(axis=0)
    z = (x_all - mean) / sd
    u, sv, vt = np.linalg.svd(z[:: max(1, len(z) // 100000)], full_matrices=False)
    share = np.cumsum(sv**2) / np.sum(sv**2)
    n_comp = int(np.searchsorted(share, s.variance_kept) + 1)
    pcs = z @ vt[:n_comp].T
    runs = []
    for r in range(s.n_runs):
        labels, ll, params = _fit(pcs, starts, s, s.seed + r)
        runs.append((ll, labels, params))
        if progress is not None:
            progress((r + 1) / s.n_runs)
    runs.sort(key=lambda r: -r[0])
    best = runs[0][1]
    others = [r[1] for r in runs[1:]]
    aris = [adjusted_rand(best, o) for o in others]
    pair_aris = [adjusted_rand(a[1], b[1]) for a, b in combinations(runs, 2)]
    k = s.n_patterns
    stable = _stable_patterns(best, others, k) if others else [True] * k
    means = np.array([z[best == j].mean(axis=0) if (best == j).any() else np.full(z.shape[1], np.nan) for j in range(k)])
    raw = means * sd + mean
    labels, times, segs = {}, {}, {}
    pos = 0
    for kname in order:
        n = len(data[kname][0])
        labels[kname] = best[pos:pos + n]
        times[kname] = data[kname][1]
        segs[kname] = data[kname][2]
        pos += n
    stability = {"runs": s.n_runs, "loglik_per_moment": [round(r[0] / len(pcs), 4) for r in runs],
                 "agreement_with_best_ari": [round(a, 3) for a in aris],
                 "agreement_between_runs_ari_mean": round(float(np.mean(pair_aris)), 3) if pair_aris else None,
                 "stable": stable, "n_stable": int(sum(stable)), "components": n_comp, "moments": int(len(pcs))}
    return DiscoverResult(order, list(names), times, labels, segs, means, raw, stability, asdict(s))


# ----------------------------------------------------------------------------------------- description
def pattern_table(res: DiscoverResult) -> list[dict]:
    """Per pattern: share of all time, median bout length, and its most distinctive features in words."""
    all_lab = np.concatenate([res.labels[k] for k in res.subjects])
    rows = []
    for j in range(res.n_patterns):
        lengths = [b - a for k in res.subjects for a, b, p in res.bouts(k) if p == j]
        z = res.means[j]
        order = np.argsort(-np.abs(np.nan_to_num(z)))[:3]
        words = ", ".join(f"{res.features[i].replace('_', ' ')} {'+' if z[i] > 0 else ''}{z[i]:.1f} SD" for i in order
                          if np.isfinite(z[i]))
        rows.append({"pattern": j + 1, "share": round(float(np.mean(all_lab == j)), 4),
                     "median_bout_s": round(float(np.median(lengths)), 2) if lengths else None,
                     "stable": bool(res.stability.get("stable", [True] * res.n_patterns)[j]),
                     "looks_like": words,
                     "means": {f: round(float(v), 3) for f, v in zip(res.features, res.raw_means[j], strict=True)}})
    return rows


def pattern_examples(res: DiscoverResult, pattern: int, k: int = 6, min_s: float = 0.5,
                     ) -> list[tuple[str, float, float]]:
    """Up to ``k`` bouts of one pattern (0-based) to look at: (subject, start, stop), each from a different
    recording where possible, the ones closest to the pattern's typical length first, at least
    ``min_s`` long when any are. Deterministic, so the same examples come back."""
    bouts = [(subj, a, b) for subj in res.subjects for a, b, p in res.bouts(subj) if p == pattern]
    if not bouts:
        return []
    long_enough = [x for x in bouts if x[2] - x[1] >= min_s] or bouts
    typical = float(np.median([b - a for _, a, b in long_enough]))
    ranked = sorted(long_enough, key=lambda x: (abs((x[2] - x[1]) - typical), x[0], x[1]))
    out: list[tuple[str, float, float]] = []
    used: set[str] = set()
    for x in ranked:  # one per recording first
        if x[0] not in used:
            out.append(x)
            used.add(x[0])
        if len(out) == k:
            return out
    for x in ranked:  # then fill with more from the same recordings
        if x not in out:
            out.append(x)
        if len(out) == k:
            break
    return out


def pattern_use_by_group(res: DiscoverResult, groups: dict[str, str], pattern: int) -> list[tuple[str, float, float, int]]:
    """(group, mean share of time, SD across animals, n animals) of one pattern, groups in name order."""
    by: dict[str, list[float]] = {}
    for subj in res.subjects:
        g = groups.get(subj)
        if g:
            by.setdefault(g, []).append(float(res.usage(subj)[pattern]))
    return [(g, float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, len(v)) for g, v in sorted(by.items())]


# ----------------------------------------------------------------------------------------- groups
def _bh(p: np.ndarray) -> np.ndarray:
    n = len(p)
    order = np.argsort(p)
    q = np.empty(n)
    running = 1.0
    for rank, i in enumerate(order[::-1]):
        running = min(running, p[i] * n / (n - rank))
        q[i] = running
    return q


def _between(values: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Between-group sum of squares per column (an F-like numerator)."""
    grand = values.mean(axis=0)
    out = np.zeros(values.shape[1])
    for g in np.unique(groups):
        m = groups == g
        out += m.sum() * (values[m].mean(axis=0) - grand) ** 2
    return out


def compare_groups(res: DiscoverResult, groups: dict[str, str], permutations: int = 2000, seed: int = 0,
                   animals: dict[str, str] | None = None) -> dict:
    """Groups compared animal by animal: per pattern the share of time (permutation p, Benjamini-Hochberg q,
    effect size), and overall the transitions between patterns (one permutation test). ``animals`` (subject ->
    animal) says which recordings are of one animal: they are averaged first, so that it counts once."""
    recordings = [k for k in res.subjects if k in groups]
    members: dict[tuple[str, str], list[int]] = {}
    for i, k in enumerate(recordings):
        members.setdefault(((animals or {}).get(k, k), groups[k]), []).append(i)
    subjects = list(members)
    labels = np.array([g for _, g in subjects])

    def per_animal(rows: np.ndarray) -> np.ndarray:
        return np.array([rows[i].mean(axis=0) for i in members.values()])

    names, counts = np.unique(labels, return_counts=True)
    if len(names) < 2:
        raise ValueError("comparing needs at least two groups")
    usage = per_animal(np.array([res.usage(k) for k in recordings]))
    trans = []
    for k in recordings:
        t = res.transitions(k)
        trans.append((t / t.sum()).ravel() if t.sum() > 0 else t.ravel())
    trans = per_animal(np.array(trans))
    rng = np.random.default_rng(seed)
    obs_u, obs_t = _between(usage, labels), _between(trans, labels).sum()
    ge_u = np.zeros(usage.shape[1])
    ge_t = 0
    for _ in range(permutations):
        perm = rng.permutation(labels)
        ge_u += _between(usage, perm) >= obs_u - 1e-12
        ge_t += _between(trans, perm).sum() >= obs_t - 1e-12
    p_u = (ge_u + 1) / (permutations + 1)
    p_t = (ge_t + 1) / (permutations + 1)
    q = _bh(p_u)
    distinct = math.factorial(len(subjects)) / math.prod(math.factorial(int(c)) for c in counts)
    min_p = max(1.0 / (permutations + 1), 1.0 / distinct)
    rows = []
    for j in range(usage.shape[1]):
        row = {"pattern": j + 1, "p": round(float(p_u[j]), 4), "q": round(float(q[j]), 4)}
        means = {str(g): round(float(usage[labels == g, j].mean()), 4) for g in names}
        row["share_by_group"] = means
        if len(names) == 2:
            a, b = usage[labels == names[0], j], usage[labels == names[1], j]
            pooled = math.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
            d = (b.mean() - a.mean()) / pooled if pooled > 0 else float("nan")
            row["hedges_g"] = round(float(d * (1 - 3 / (4 * (len(a) + len(b)) - 9))), 3)
        rows.append(row)
    warning = ""
    if min_p * usage.shape[1] > 0.05:
        warning = (f"With these group sizes the smallest possible p-value is {min_p:.3g}; after correcting for "
                   f"{usage.shape[1]} patterns no single pattern can be significant. Read the effect sizes and the "
                   "overall test.")
    return {"groups": {str(g): int(c) for g, c in zip(names, counts, strict=True)},
            "overall": {"p": round(float(p_t), 4), "min_p": min_p, "statistic": "between-group spread of the "
                        "transition frequencies (all patterns together)"},
            "patterns": rows, "warning": warning, "permutations": permutations}
