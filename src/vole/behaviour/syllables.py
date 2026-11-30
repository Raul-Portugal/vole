"""Movement syllables: the patterns of how an animal's posture moves, found without labels (docs/PARITY.md D2).

The idea is keypoint-MoSeq's (Weinreb et al., Nature Methods 2024; reimplemented from the paper, its code not
read: it is licensed for non-commercial academic use only). Two stages stand in for its switching linear dynamical
system, so that it runs in minutes on a laptop processor without JAX:

1. **Pose, aligned and denoised.** Keypoints are put on a fixed time grid (from the frame timestamps), centred on
   the body and turned so the body axis points along x, in body lengths. A principal-component pose space is fitted
   to the confident frames (whitened, as keypoint-MoSeq's). A Kalman smoother then estimates the pose at every moment from all keypoints, each
   weighted by its confidence with keypoint-MoSeq's prior noise scale ``1 + 100 / (1 + exp(20 (c - 0.4)))``: an
   unsure point counts about a hundred times less than a sure one. Tracking jitter stays in the observation noise
   instead of looking like movement.
2. **Syllables.** A sticky autoregressive hidden Markov model on the smoothed pose: each syllable has its own
   linear dynamics (the pose at a moment from the three before it), fitted by expectation-maximisation with a ridge
   prior; self-transitions get extra weight, tuned so that the median syllable lasts about ``target_duration_s``
   (keypoint-MoSeq's advice for rodents: 0.4 s). Several fits from different starts; the best by likelihood is
   kept, agreement between fits is reported, rarely used syllables are dropped.

What this does not do that keypoint-MoSeq does: the heading and centroid are taken from the points, not estimated
jointly; the pose is denoised once, before the syllables, rather than with them; the number of syllables is an
upper bound pruned by use, not a hierarchical Dirichlet process. Whether it matters is measured against
keypoint-MoSeq itself (``eval/tools/parity/kpms_sturman.py``, ``syllables_sturman.py``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class SyllableSettings:
    rate_hz: float = 30.0  # time grid (keypoint-MoSeq's data are typically 30 frames per second)
    min_confidence: float = 0.5  # below this a point is treated as missing when the pose space is fitted
    max_gap_s: float = 1.0  # longer stretches without the animal cut a recording into pieces
    variance_kept: float = 0.9  # pose dimensions: enough principal components for this share of the variance
    max_dims: int = 10
    ar_lags: int = 3
    n_states: int = 50  # upper bound; syllables used less than ``min_usage`` are dropped
    min_usage: float = 0.005
    target_duration_s: float = 0.4
    stickiness: float | None = None  # None: tuned on a sample to reach ``target_duration_s``
    n_fits: int = 5
    max_iter: int = 60
    tolerance: float = 1e-5  # stop when the log-likelihood per moment improves less than this
    ridge: float = 1.0  # prior strength on the dynamics (pulls each syllable's dynamics to the shared ones)
    seed: int = 0


@dataclass
class SyllableInput:
    """One animal in one recording: ``points`` (frames, K, 2) in pixels, ``confidence`` (frames, K) in 0-1
    (1 where unknown), ``time_s`` (frames,), the point names, and which points are the front and the back of
    the body (they set the heading) and which are used at all (tail points usually not)."""

    points: np.ndarray
    confidence: np.ndarray
    time_s: np.ndarray
    names: list[str]
    anterior: list[str]
    posterior: list[str]
    use: list[str] | None = None


@dataclass
class SyllableResult:
    subjects: list[str]
    times: dict[str, np.ndarray]  # grid moments (video timestamps)
    labels: dict[str, np.ndarray]  # syllable per moment; -1 where unknown or dropped; 0 = most used
    pose: dict[str, np.ndarray]  # smoothed pose (moments, dims)
    usage: np.ndarray  # share of moments per syllable
    median_duration_s: float
    stickiness: float
    loglik_per_moment: list[float]  # each fit's, best first
    agreement_between_fits_ari: list[float]  # the other fits against the best
    dims: int
    variance_kept: float
    settings: SyllableSettings
    trajectories: np.ndarray = field(default_factory=lambda: np.zeros(0))  # (syllables, 2*lead, K, 2) mean aligned
    stable: list[bool] = field(default_factory=list)  # per syllable: came back (Jaccard >= 0.5) in most other fits

    @property
    def n_syllables(self) -> int:
        return int(len(self.usage))

    def bouts(self, subject: str) -> list[tuple[float, float, int]]:
        lab, t = self.labels[subject], self.times[subject]
        out = []
        start = 0
        for i in range(1, len(lab) + 1):
            if i == len(lab) or lab[i] != lab[start]:
                if lab[start] >= 0:
                    out.append((float(t[start]), float(t[i - 1]) + 1.0 / self.settings.rate_hz, int(lab[start])))
                start = i
        return out


# ------------------------------------------------------------------------------------- stage 1: aligned pose
def noise_scale(conf: np.ndarray) -> np.ndarray:
    """keypoint-MoSeq's prior noise scale for a point of this confidence (about 1 when sure, 100 when not)."""
    return 1.0 + 100.0 / (1.0 + np.exp(20.0 * (np.asarray(conf, float) - 0.4)))


def _on_grid(inp: SyllableInput, s: SyllableSettings) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t = np.asarray(inp.time_s, float)
    grid = np.arange(t[0], t[-1] + 1e-9, 1.0 / s.rate_hz)
    idx = np.clip(np.searchsorted(t, grid), 1, len(t) - 1)
    idx = np.where(np.abs(t[idx - 1] - grid) <= np.abs(t[idx] - grid), idx - 1, idx)
    near = np.abs(t[idx] - grid) <= 1.5 / s.rate_hz
    p = inp.points[idx].astype(float)
    c = inp.confidence[idx].astype(float)
    p[~near] = np.nan
    c[~near] = 0.0
    use = [inp.names.index(n) for n in (inp.use or inp.names)]
    return grid, p[:, use], c[:, use]


def _align(p: np.ndarray, c: np.ndarray, front: list[int], back: list[int]) -> tuple[np.ndarray, np.ndarray,
                                                                                         np.ndarray, float]:
    """Points centred and turned to the body axis, in body lengths; centre, heading per moment; median length."""
    ok = np.isfinite(p).all(axis=2) & (c > 0)
    w = np.where(ok, np.maximum(c, 1e-3), 0.0)
    pz = np.where(ok[..., None], p, 0.0)
    centre = (pz * w[..., None]).sum(1) / np.maximum(w.sum(1, keepdims=True), 1e-9)

    def mean_of(ix: list[int]) -> np.ndarray:
        ww = w[:, ix]
        return (pz[:, ix] * ww[..., None]).sum(1) / np.maximum(ww.sum(1, keepdims=True), 1e-9)

    axis = mean_of(front) - mean_of(back)
    length = np.linalg.norm(axis, axis=1)
    known = (w[:, front].sum(1) > 0) & (w[:, back].sum(1) > 0) & (length > 0)
    med = float(np.median(length[known])) if known.any() else 1.0
    heading = np.arctan2(axis[:, 1], axis[:, 0])
    heading[~known] = np.nan
    cos, sin = np.cos(-heading), np.sin(-heading)
    d = p - centre[:, None]
    al = np.stack([d[..., 0] * cos[:, None] - d[..., 1] * sin[:, None],
                   d[..., 0] * sin[:, None] + d[..., 1] * cos[:, None]], -1) / med
    al[~known] = np.nan
    return al, centre, heading, med


def _kalman_smooth(y: np.ndarray, r: np.ndarray, mean: np.ndarray, comp: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Pose (T, D) from observations ``y`` (T, M) with per-observation noise variances ``r`` (T, M) (inf where
    missing), under x_t = x_{t-1} + noise(q), y_t = mean + comp.T x_t + noise(r). Rauch-Tung-Striebel."""
    t_n, m = y.shape
    d = comp.shape[0]
    xs = np.zeros((t_n, d))
    ps = np.zeros((t_n, d, d))
    xp = np.zeros((t_n, d))
    pp = np.zeros((t_n, d, d))
    x, p = np.zeros(d), np.eye(d) * 10.0
    big = 1e8
    cq = np.diag(q)
    for t in range(t_n):
        if t:
            x, p = x, p + cq
        xp[t], pp[t] = x, p
        ok = np.isfinite(y[t]) & np.isfinite(r[t])
        if ok.any():
            h = comp[:, ok].T  # (m_ok, d)
            ri = 1.0 / np.minimum(r[t, ok], big)
            info = np.linalg.inv(p) + (h.T * ri) @ h
            p = np.linalg.inv(info)
            x = p @ (np.linalg.solve(pp[t], x) + (h.T * ri) @ (y[t, ok] - mean[ok]))
        xs[t], ps[t] = x, p
    for t in range(t_n - 2, -1, -1):
        g = ps[t] @ np.linalg.inv(pp[t + 1])
        xs[t] = xs[t] + g @ (xs[t + 1] - xp[t + 1])
        ps[t] = ps[t] + g @ (ps[t + 1] - pp[t + 1]) @ g.T
    return xs


def aligned_pose(inputs: dict[str, SyllableInput], s: SyllableSettings) -> dict:
    """Stage 1 for every subject: grid, aligned points, PCA, smoothed pose and the pieces between long gaps."""
    pre = {}
    for name, inp in inputs.items():
        grid, p, c = _on_grid(inp, s)
        used = inp.use or inp.names
        front = [used.index(n) for n in inp.anterior if n in used]
        back = [used.index(n) for n in inp.posterior if n in used]
        al, centre, heading, med = _align(p, c, front, back)
        pre[name] = (grid, al, c, centre, heading, med)
    k = next(iter(pre.values()))[1].shape[1]
    # the pose space from confident moments of all subjects
    rows = []
    for _grid, al, c, *_ in pre.values():
        sure = (c >= s.min_confidence).all(1) & np.isfinite(al).all((1, 2))
        rows.append(al[sure].reshape(-1, 2 * k))
    x = np.concatenate(rows)
    if len(x) < 10 * 2 * k:
        raise ValueError("too few moments where every point is sure to learn the pose space")
    mean = x.mean(0)
    u, sv, vt = np.linalg.svd(x - mean, full_matrices=False)
    share = np.cumsum(sv**2) / (sv**2).sum()
    dims = int(min(s.max_dims, np.searchsorted(share, s.variance_kept) + 1))
    comp = vt[:dims]
    resid = (x - mean) - ((x - mean) @ comp.T) @ comp
    sigma2 = np.maximum(resid.var(0), 1e-6)  # each coordinate's noise when sure
    z = (x - mean) @ comp.T
    q = np.maximum(np.diff(z, axis=0).var(0) * 0.5, 1e-6)  # pose change per moment (rough; sure moments in a row)
    out = {"dims": dims, "variance_kept": float(share[dims - 1]), "mean": mean, "comp": comp, "subjects": {}}
    scale = z.std(0)  # whitened pose dimensions, as keypoint-MoSeq's: each counts the same for the syllables
    for name, (grid, al, c, _centre, heading, med) in pre.items():
        y = al.reshape(len(al), 2 * k)
        r = np.repeat(noise_scale(c), 2, axis=1) * sigma2[None]  # coordinates in point order: x0, y0, x1, ...
        known = np.isfinite(y).all(1) & np.isfinite(heading)
        y = np.where(known[:, None], y, np.nan)
        # pieces: cut where the animal is unknown for longer than max_gap_s
        gap = int(round(s.max_gap_s * s.rate_hz))
        idx = np.flatnonzero(known)
        pieces = []
        if len(idx):
            cuts = np.flatnonzero(np.diff(idx) > gap)
            for a0, a1 in zip(np.r_[0, cuts + 1], np.r_[cuts, len(idx) - 1], strict=True):
                if idx[a1] - idx[a0] + 1 > 4 * (s.ar_lags + 1):
                    pieces.append((int(idx[a0]), int(idx[a1]) + 1))
        pose = np.full((len(grid), dims), np.nan)
        for a0, a1 in pieces:
            pose[a0:a1] = _kalman_smooth(y[a0:a1], r[a0:a1], mean, comp, q) / scale
        out["subjects"][name] = {"grid": grid, "pose": pose, "pieces": pieces, "aligned": al, "length_px": med}
    return out


# -------------------------------------------------------------------------------- stage 2: sticky AR-HMM
def _lagged(pose: np.ndarray, pieces: list[tuple[int, int]], lags: int) -> tuple[np.ndarray, np.ndarray, list]:
    """Targets (N, D), regressors (N, D*lags+1) and the pieces' bounds in these rows; each piece loses its first
    ``lags`` moments (they have no history)."""
    ys, zs, bounds, at = [], [], [], 0
    for a0, a1 in pieces:
        seg = pose[a0:a1]
        n = len(seg) - lags
        z = np.concatenate([seg[lags - j - 1:lags - j - 1 + n] for j in range(lags)] + [np.ones((n, 1))], 1)
        ys.append(seg[lags:])
        zs.append(z)
        bounds.append((at, at + n, a0 + lags))
        at += n
    return np.concatenate(ys), np.concatenate(zs), bounds


def _emissions(y: np.ndarray, z: np.ndarray, a: np.ndarray, q: np.ndarray) -> np.ndarray:
    """log N(y_t; A_k z_t, Q_k) for every moment and syllable: (N, K)."""
    n, d = y.shape
    k = a.shape[0]
    out = np.empty((n, k))
    for j in range(k):
        r = y - z @ a[j].T
        ch = np.linalg.cholesky(q[j])
        sol = np.linalg.solve(ch, r.T)
        out[:, j] = -0.5 * (sol**2).sum(0) - np.log(np.diag(ch)).sum() - 0.5 * d * np.log(2 * np.pi)
    return out


def _forward_backward(logb: np.ndarray, log_a: np.ndarray, bounds: list) -> tuple[np.ndarray, np.ndarray, float]:
    """Posteriors, expected transitions and log-likelihood; all pieces at once (padded), one loop over time."""
    k = logb.shape[1]
    lens = np.array([b1 - b0 for b0, b1, _ in bounds])
    s_n, t_max = len(bounds), int(lens.max())
    b = np.zeros((s_n, t_max, k))
    m = np.zeros((s_n, t_max))
    valid = np.arange(t_max)[None] < lens[:, None]
    for i, (b0, b1, _) in enumerate(bounds):
        lb = logb[b0:b1]
        m[i, : b1 - b0] = lb.max(1)
        b[i, : b1 - b0] = np.exp(lb - lb.max(1, keepdims=True))
    a = np.exp(log_a)
    alpha = np.zeros((s_n, t_max, k))
    c = np.ones((s_n, t_max))
    alpha[:, 0] = b[:, 0] / k
    c[:, 0] = alpha[:, 0].sum(1)
    alpha[:, 0] /= c[:, 0, None]
    for t in range(1, t_max):
        nxt = (alpha[:, t - 1] @ a) * b[:, t]
        cs = nxt.sum(1)
        on = valid[:, t]
        c[on, t] = cs[on]
        alpha[on, t] = nxt[on] / cs[on, None]
    beta = np.ones((s_n, t_max, k))
    xi = np.zeros((k, k))
    for t in range(t_max - 2, -1, -1):
        on = valid[:, t + 1]
        if not on.any():
            continue
        bb = b[on, t + 1] * beta[on, t + 1]
        beta[on, t] = (bb @ a.T) / c[on, t + 1, None]
        xi += a * (alpha[on, t].T @ (bb / c[on, t + 1, None]))
    gamma = alpha * beta
    ll = float(np.log(c[valid]).sum() + m[valid].sum())
    g = np.concatenate([gamma[i, : b1 - b0] for i, (b0, b1, _) in enumerate(bounds)])
    return g, xi, ll


def _viterbi(logb: np.ndarray, log_a: np.ndarray, bounds: list) -> np.ndarray:
    k = logb.shape[1]
    lens = np.array([b1 - b0 for b0, b1, _ in bounds])
    s_n, t_max = len(bounds), int(lens.max())
    lb = np.zeros((s_n, t_max, k))
    for i, (b0, b1, _) in enumerate(bounds):
        lb[i, : b1 - b0] = logb[b0:b1]
    back = np.zeros((s_n, t_max, k), np.int32)
    delta = lb[:, 0] - np.log(k)
    for t in range(1, t_max):
        cand = delta[:, :, None] + log_a[None]
        back[:, t] = cand.argmax(1)
        new = cand.max(1) + lb[:, t]
        on = t < lens
        delta[on] = new[on]
    out = np.zeros(sum(lens), int)
    for i, (b0, b1, _) in enumerate(bounds):
        n = b1 - b0
        path = np.zeros(n, int)
        path[-1] = int(delta[i].argmax())
        for t in range(n - 1, 0, -1):
            path[t - 1] = back[i, t, path[t]]
        out[b0:b1] = path
    return out


def _kmeans(x: np.ndarray, k: int, rng: np.random.Generator, iters: int = 15) -> np.ndarray:
    c = x[rng.choice(len(x), k, replace=False)]
    for _ in range(iters):
        lab = ((x[:, None] - c[None]) ** 2).sum(2).argmin(1)
        for j in range(k):
            if (lab == j).any():
                c[j] = x[lab == j].mean(0)
    return ((x[:, None] - c[None]) ** 2).sum(2).argmin(1)


def _m_step(y: np.ndarray, z: np.ndarray, w: np.ndarray, a0: np.ndarray, ridge: float) -> tuple[np.ndarray,
                                                                                                 np.ndarray]:
    """Weighted ridge regression per syllable (prior: the shared dynamics ``a0``), noise covariance with a small
    floor."""
    k = w.shape[1]
    d = y.shape[1]
    zd = z.shape[1]
    a = np.zeros((k, d, zd))
    q = np.zeros((k, d, d))
    reg = ridge * np.eye(zd)
    for j in range(k):
        wj = w[:, j]
        sw = wj.sum()
        zz = (z * wj[:, None]).T @ z + reg
        yz = (y * wj[:, None]).T @ z + a0 @ reg
        a[j] = np.linalg.solve(zz, yz.T).T
        r = y - z @ a[j].T
        q[j] = (r * wj[:, None]).T @ r / max(sw, 1e-9) + 1e-4 * np.eye(d)
    return a, q


def _fit(y: np.ndarray, z: np.ndarray, bounds: list, s: SyllableSettings, kappa: float, seed: int,
         max_iter: int) -> tuple[np.ndarray, float, tuple]:
    rng = np.random.default_rng(seed)
    k = s.n_states
    d = y.shape[1]
    a0 = np.linalg.lstsq(z, y, rcond=None)[0].T  # shared dynamics
    feats = np.concatenate([y, y - z[:, :d]], 1)
    sample = rng.choice(len(y), min(len(y), 30000), replace=False)
    lab = np.zeros(len(y), int)
    lab_s = _kmeans(feats[sample], k, rng)
    # every moment to its nearest k-means centre
    cent = np.stack([feats[sample][lab_s == j].mean(0) if (lab_s == j).any() else feats[sample[0]] for j in range(k)])
    for i0 in range(0, len(y), 50000):
        lab[i0:i0 + 50000] = ((feats[i0:i0 + 50000, None] - cent[None]) ** 2).sum(2).argmin(1)
    w = np.eye(k)[lab]
    a, q = _m_step(y, z, w, a0, s.ridge)
    trans = np.full((k, k), 1.0 / k)
    last = -np.inf
    for _ in range(max_iter):
        logb = _emissions(y, z, a, q)
        gamma, xi, ll = _forward_backward(logb, np.log(trans), bounds)
        use = gamma.sum(0)
        a, q = _m_step(y, z, gamma, a0, s.ridge)
        counts = xi + 1e-2 + np.diag(kappa * use)
        trans = counts / counts.sum(1, keepdims=True)
        if ll - last < s.tolerance * len(y):
            last = ll
            break
        last = ll
    labels = _viterbi(_emissions(y, z, a, q), np.log(trans), bounds)
    return labels, last / len(y), (a, q, trans)


def _median_duration(labels: np.ndarray, bounds: list, rate: float) -> float:
    durs = []
    for b0, b1, _ in bounds:
        lab = labels[b0:b1]
        ch = np.flatnonzero(np.diff(lab) != 0)
        edges = np.r_[0, ch + 1, len(lab)]
        durs.extend(np.diff(edges)[1:-1] if len(edges) > 3 else [])  # whole syllables only
    return float(np.median(durs)) / rate if durs else float("nan")


def tune_stickiness(y: np.ndarray, z: np.ndarray, bounds: list, s: SyllableSettings,
                    grid: tuple[float, ...] = (0.5, 2.0, 8.0, 32.0, 128.0)) -> tuple[float, dict]:
    """The stickiness that gives a median syllable of ``target_duration_s``: short fits on part of the data at
    several values, then interpolation on log scales (keypoint-MoSeq's documented way: scan kappa)."""
    keep = bounds[: max(2, len(bounds) // 3)]
    n_rows = keep[-1][1]
    yb, zb = y[:n_rows], z[:n_rows]
    found = {}
    for kap in grid:
        lab, _, _ = _fit(yb, zb, keep, s, kap, s.seed, max_iter=12)
        found[kap] = _median_duration(lab, keep, s.rate_hz)
    ks = np.array(list(found))
    ds = np.array([found[k] for k in ks])
    ok = np.isfinite(ds) & (ds > 0)
    if ok.sum() < 2:
        return float(ks[len(ks) // 2]), found
    order = np.argsort(ds[ok])
    kap = float(np.exp(np.interp(np.log(s.target_duration_s), np.log(ds[ok][order]), np.log(ks[ok][order]))))
    return kap, found


def find_syllables(inputs: dict[str, SyllableInput], settings: SyllableSettings | None = None,
                   progress=None) -> SyllableResult:  # noqa: ANN001
    """Movement syllables of all subjects together (one model, so syllables mean the same in every animal)."""
    from .discover import _stable_patterns, adjusted_rand

    s = settings or SyllableSettings()
    st1 = aligned_pose(inputs, s)
    names = list(inputs)
    ys, zs, bounds, owner = [], [], [], []
    at = 0
    for n in names:
        sub = st1["subjects"][n]
        if not sub["pieces"]:
            continue
        y, z, b = _lagged(sub["pose"], sub["pieces"], s.ar_lags)
        ys.append(y)
        zs.append(z)
        bounds += [(b0 + at, b1 + at, g0) for b0, b1, g0 in b]
        owner += [n] * len(b)
        at += len(y)
    if not ys:
        raise ValueError("no recording has a long enough stretch with the animal found")
    y, z = np.concatenate(ys), np.concatenate(zs)
    kappa = s.stickiness
    scan = None
    if kappa is None:
        kappa, scan = tune_stickiness(y, z, bounds, s)
    fits = []
    for i in range(s.n_fits):
        fits.append(_fit(y, z, bounds, s, kappa, s.seed + 1000 * (i + 1), s.max_iter))
        if progress:
            progress(i + 1, s.n_fits)
    order = sorted(range(len(fits)), key=lambda i: -fits[i][1])
    best = fits[order[0]][0]
    agree = [adjusted_rand(best, fits[i][0]) for i in order[1:]]
    # renumber by use, drop rare syllables
    counts = np.bincount(best, minlength=s.n_states) / len(best)
    rank = np.argsort(-counts)
    kept = [int(j) for j in rank if counts[j] >= s.min_usage]
    remap = np.full(s.n_states, -1)
    remap[kept] = np.arange(len(kept))
    lab_all = remap[best]
    labels, times, pose = {}, {}, {}
    for n in names:
        sub = st1["subjects"][n]
        labels[n] = np.full(len(sub["grid"]), -1)
        times[n] = sub["grid"]
        pose[n] = sub["pose"]
    for (b0, b1, g0), n in zip(bounds, owner, strict=True):
        labels[n][g0:g0 + (b1 - b0)] = lab_all[b0:b1]
    came_back = _stable_patterns(best, [fits[i][0] for i in order[1:]], s.n_states) if len(fits) > 1 else         [True] * s.n_states
    usage = np.array([counts[j] for j in kept])
    usage = usage / usage.sum()
    res = SyllableResult(subjects=names, times=times, labels=labels, pose=pose, usage=usage,
                         median_duration_s=_median_duration(lab_all, bounds, s.rate_hz), stickiness=kappa,
                         loglik_per_moment=[round(fits[i][1], 4) for i in order],
                         agreement_between_fits_ari=[round(a, 3) for a in agree], dims=st1["dims"],
                         variance_kept=st1["variance_kept"], settings=s)
    res.trajectories = _mean_trajectories(res, st1, int(round(0.2 * s.rate_hz)))
    res.stable = [bool(came_back[j]) for j in kept]
    if scan is not None:
        res.settings = s
        res.__dict__["stickiness_scan"] = scan
    return res


def _mean_trajectories(res: SyllableResult, st1: dict, lead: int) -> np.ndarray:
    """Each syllable's mean aligned pose from ``lead`` moments before its starts to ``lead`` after (keypoint-MoSeq
    shows these as trajectory plots)."""
    k = res.n_syllables
    first = next(iter(st1["subjects"].values()))["aligned"]
    out = np.zeros((k, 2 * lead, first.shape[1], 2))
    n = np.zeros(k)
    for name in res.subjects:
        lab = res.labels[name]
        al = st1["subjects"][name]["aligned"]
        starts = np.flatnonzero((lab[1:] != lab[:-1]) & (lab[1:] >= 0)) + 1
        for t in starts:
            if t - lead < 0 or t + lead > len(lab):
                continue
            seg = al[t - lead:t + lead]
            if np.isfinite(seg).all():
                out[lab[t]] += seg
                n[lab[t]] += 1
    return out / np.maximum(n, 1)[:, None, None, None]
