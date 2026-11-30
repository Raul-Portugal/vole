"""Movement syllables as discovered patterns: the Behaviours window's second way to find patterns without labels.

``vole.behaviour.syllables`` finds sub-second movement syllables from pose points (keypoint-MoSeq's model,
reimplemented). Here a study's pose runs go in, and the result comes out as a ``DiscoverResult``, so that
everything built for window patterns works on syllables unchanged: the table, example clips, lanes under the video,
group comparisons and exports. Each syllable is described by the same plain features as window patterns (speed,
turning, posture), averaged over the moments it was used; the syllables themselves are found from the points only.

Default 20 syllables (an upper bound; rarely used ones are dropped): chosen on Sturman's open field and the
diazepam set (docs/PARITY.md section 10), checked on the yohimbine set it was not chosen on.
"""

from __future__ import annotations

import numpy as np

from vole.tracks import Tracks

from .discover import FEATURES, DiscoverResult, _usable_features, adjusted_rand  # noqa: F401
from .features import frame_features

N_STATES = 20
FRONT = ("nose", "head_midpoint", "headcentre", "head_centre")
BACK = ("tail_base", "tailbase")
LEFT_OUT = ("body_centre",)  # the fast tracker's own centre, not a pose point


def pose_points(tracks: Tracks) -> list[str]:
    """The pose points syllables are found from: every point of a pose run or an import except the tracker's
    own body centre and the tail beyond its base (it swings on its own). Empty for the fast tracker alone."""
    pose = "pose_model" in tracks.attrs or str(tracks.attrs.get("tracker", "")).startswith("import:")
    if not pose:
        return []
    names = [k for k in tracks.keypoints if k not in LEFT_OUT and ("tail" not in k or k in BACK)]
    return names if any(k in names for k in FRONT) and any(k in names for k in BACK) and len(names) >= 4 else []


def cannot_find_syllables(tracks_by_subject: dict[str, Tracks]) -> str:
    """Why syllables cannot be found on these recordings, in words; empty when they can."""
    if len(tracks_by_subject) < 2:
        return "Syllables need at least two recordings."
    common: set[str] | None = None
    for tr in tracks_by_subject.values():
        pts = set(pose_points(tr))
        if not pts:
            return ("Syllables need pose points on every video (Vole's pose model, your own, or points from "
                    "DeepLabCut or SLEAP; Run step).")
        common = pts if common is None else common & pts
    if common is None or len(common) < 4 or not common & set(FRONT) or not common & set(BACK):
        return "The videos' pose points differ: syllables need the same points on every video."
    return ""


def _inputs(subjects: dict[str, tuple], names: list[str]):  # noqa: ANN202
    from .syllables import SyllableInput

    front = [k for k in FRONT if k in names][:2]
    back = [k for k in BACK if k in names][:1]
    out = {}
    for key, spec in subjects.items():
        tracks, _arena, i, window = (list(spec) + [0, None])[:4]
        keep = np.ones(tracks.n_frames, bool)
        if window is not None:
            keep = (tracks.time_s >= float(window[0])) & (tracks.time_s < float(window[1]))
        idx = [tracks.keypoint_index(k) for k in names]
        p = tracks.position[keep, i][:, idx].astype(float)
        c = np.nan_to_num(tracks.confidence[keep, i][:, idx].astype(float), nan=0.0)
        c[~np.isfinite(p).all(axis=2)] = 0.0
        out[key] = SyllableInput(p, c, tracks.time_s[keep], names, front, back)
    return out


def find_syllable_patterns(subjects: dict[str, tuple], n_states: int = N_STATES, n_fits: int = 5,
                           progress=None, extra: dict | None = None) -> DiscoverResult:  # noqa: ANN001
    """``subjects``: name -> (tracks, arena, individual, window) as for ``discover_patterns``. ``extra``: other
    ``SyllableSettings`` fields (tests). Raises ``ValueError`` in words when the recordings have no common pose
    points."""
    from .syllables import SyllableSettings, find_syllables

    why = cannot_find_syllables({k: v[0] for k, v in subjects.items()})
    if why:
        raise ValueError(why)
    common = set.intersection(*(set(pose_points(v[0])) for v in subjects.values()))
    first = next(iter(subjects.values()))[0]
    names = [k for k in pose_points(first) if k in common]
    steps = np.concatenate([np.diff(v[0].time_s) for v in subjects.values() if v[0].n_frames > 1])
    rate = float(np.round(1.0 / np.median(steps[steps > 0]), 3))
    s = SyllableSettings(**{"rate_hz": rate, "n_states": int(n_states), "n_fits": int(n_fits), **(extra or {})})
    res = find_syllables(_inputs(subjects, names), s,
                         progress=(lambda i, n: progress(i / n)) if progress is not None else None)

    # each syllable's moments, and the plain features at those moments (to describe it)
    order, labels, times, segs, feats = [], {}, {}, {}, []
    fts = {}
    for key, spec in subjects.items():
        tracks, arena, i = (list(spec) + [0])[:3]
        fts[key] = frame_features(tracks, i, arena)
    usable = [set(_usable_features(ft)) for ft in fts.values()]
    fnames = [n for n in FEATURES if all(n in u for u in usable)]
    for key in res.subjects:
        lab, t = res.labels[key], res.times[key]
        idx = np.flatnonzero(lab >= 0)
        if len(idx) < 2:
            continue
        order.append(key)
        labels[key], times[key] = lab[idx], t[idx]
        segs[key] = np.cumsum(np.r_[1, np.diff(idx) > 1]) - 1
        ft = fts[key]
        rows = np.clip(np.searchsorted(ft.time_s, t[idx]), 0, len(ft.time_s) - 1)
        feats.append(np.stack([ft.column(n)[rows].astype(float) for n in fnames], axis=1) if fnames
                     else np.zeros((len(idx), 0)))
    if len(order) < 2:
        raise ValueError("syllables were found on fewer than two recordings")
    x = np.concatenate(feats)
    lab_all = np.concatenate([labels[k] for k in order])
    k = res.n_syllables
    mean, sd = np.nanmean(x, axis=0), np.nanstd(x, axis=0)
    sd = np.where(sd > 1e-9, sd, 1.0)
    z = (x - mean) / sd
    with np.errstate(invalid="ignore"):
        means = np.array([np.nanmean(z[lab_all == j], axis=0) if (lab_all == j).any() else np.full(z.shape[1], np.nan)
                          for j in range(k)])
    raw = means * sd + mean
    agree = list(res.agreement_between_fits_ari)
    stability = {"runs": s.n_fits, "loglik_per_moment": list(res.loglik_per_moment),
                 "agreement_with_best_ari": agree,
                 "agreement_between_runs_ari_mean": round(float(np.mean(agree)), 3) if agree else None,
                 "stable": list(res.stable) or [True] * k, "n_stable": int(sum(res.stable or [True] * k)),
                 "components": res.dims, "moments": int(len(lab_all))}
    settings = {"method": "syllables", "n_patterns": int(n_states), "rate_hz": s.rate_hz, "n_runs": s.n_fits,
                "points": names, "median_syllable_s": round(float(res.median_duration_s), 3),
                "stickiness": float(res.stickiness), "target_duration_s": s.target_duration_s,
                "basis": "keypoint-MoSeq's model (Weinreb et al. 2024), reimplemented in vole.behaviour.syllables"}
    return DiscoverResult(order, fnames, times, labels, segs, means, raw, stability, settings)
