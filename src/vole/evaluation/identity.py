"""Do the animals keep their names? Measures for tracks of several animals against the truth.

* **Matching.** On each frame, each tracked animal is matched to the true animal nearest it, within
  half a body length (one true animal per tracked one).
* **Identity accuracy.** With the one naming of tracked to true animals that fits the whole video
  best, the share of frames with a tracked position where the position is the right animal's.
* **Name changes.** Following one tracked name through the video over the frames where it is clearly
  on one animal (matched and not in a contact), each change of the true animal behind it is a name
  change, counted once the name has stayed on the new animal for half a second (shorter stretches
  are flickers of the matching, not a name moving). Each name change is **listed** if a contact listed for review involving that name lies
  between the last frame on the old animal and the first on the new one, and **unlisted** otherwise.
  An exchange of two animals' names is two name changes. Bar (docs/DESIGN.md section 12): no
  unlisted name change on synthetic crossings.
* **Review burden**: contacts found, contacts listed, and both per hour of video.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from vole.tracks import Tracks

BODY_CENTRE = "body_centre"
MIN_RUN_S = 0.5  # a name is on an animal once it stays there this long


def _match(pred: Tracks, truth: Tracks, body_px: float) -> np.ndarray:
    """``m[f, a]`` = index of the true animal tracked animal ``a`` is on at frame ``f``, or -1.
    Frames are aligned by time (the tracked frames' times looked up among the truth's)."""
    n_p, n_t = pred.n_individuals, truth.n_individuals
    it = np.searchsorted(truth.time_s, pred.time_s - 1e-6)
    it = np.clip(it, 0, truth.n_frames - 1)
    ok_t = np.abs(truth.time_s[it] - pred.time_s) < 1e-3
    pc = np.stack([pred.point(BODY_CENTRE, a) for a in range(n_p)], 1)  # (T, P, 2)
    tc = np.stack([truth.point(BODY_CENTRE, b) for b in range(n_t)], 1)[it]  # (T, Q, 2)
    m = np.full((pred.n_frames, n_p), -1, int)
    for f in np.flatnonzero(ok_t):
        d = np.hypot(*(pc[f][:, None, :] - tc[f][None, :, :]).transpose(2, 0, 1))
        d = np.where(np.isfinite(d), d, 1e9)
        rows, cols = linear_sum_assignment(d)
        for a, b in zip(rows, cols, strict=True):
            if d[a, b] <= 0.5 * body_px:
                m[f, a] = b
    return m


def position_metrics(pred: Tracks, truth: Tracks, body_px: float, px_per_cm: float | None) -> dict[str, Any]:
    """Where the animals are, whatever their names: on each frame, tracked and true animals are paired by
    the best overall match; reported are the distances of those pairs (median in mm, 95th percentile as
    a share of body length), the share of true animals present with a tracked animal within half a body
    length (found), and tracked positions with no true animal within a body length (ghosts)."""
    it = np.clip(np.searchsorted(truth.time_s, pred.time_s - 1e-6), 0, truth.n_frames - 1)
    ok_t = np.abs(truth.time_s[it] - pred.time_s) < 1e-3
    pc = np.stack([pred.point(BODY_CENTRE, a) for a in range(pred.n_individuals)], 1)
    tc = np.stack([truth.point(BODY_CENTRE, b) for b in range(truth.n_individuals)], 1)[it]
    dists, present, found, ghosts = [], 0, 0, 0
    for f in np.flatnonzero(ok_t):
        tp = tc[f][np.isfinite(tc[f]).all(1)]
        pp = pc[f][np.isfinite(pc[f]).all(1)]
        present += len(tp)
        if not len(tp) or not len(pp):
            ghosts += len(pp)
            continue
        d = np.hypot(*(pp[:, None, :] - tp[None, :, :]).transpose(2, 0, 1))
        rows, cols = linear_sum_assignment(d)
        dd = d[rows, cols]
        dists.extend(dd[dd <= 0.5 * body_px].tolist())
        found += int(np.sum(dd <= 0.5 * body_px))
        ghosts += int(np.sum(d.min(1) > body_px))
    dists_a = np.asarray(dists)
    mm = 10.0 / px_per_cm if px_per_cm else float("nan")
    return {
        "found": {"rate_when_present": found / present if present else float("nan"),
                  "positions_when_absent": ghosts},
        "centre_error": {"mm": {"median": float(np.median(dists_a) * mm) if len(dists_a) else float("nan")},
                         "percent_body_length": {
                             "p95": float(np.percentile(dists_a, 95) / body_px * 100) if len(dists_a) else float("nan")}},
    }


def identity_metrics(pred: Tracks, truth: Tracks, body_px: float) -> dict[str, Any]:
    n_p = pred.n_individuals
    m = _match(pred, truth, body_px)
    t = pred.time_s
    # best naming over the whole video
    counts = np.zeros((n_p, truth.n_individuals))
    for a in range(n_p):
        for b in range(truth.n_individuals):
            counts[a, b] = np.sum(m[:, a] == b)
    rows, cols = linear_sum_assignment(-counts)
    naming = dict(zip(rows.tolist(), cols.tolist(), strict=True))
    found = np.stack([pred.found(a) for a in range(n_p)], 1)
    right = np.stack([m[:, a] == naming.get(a, -2) for a in range(n_p)], 1)
    accuracy = float(right[found].mean()) if found.any() else float("nan")

    layer = pred.layers.get("contacts")
    contacts = [] if layer is None else list(zip(layer.start_s, layer.stop_s, layer.label, layer.individual,
                                                  strict=True))
    in_contact = np.zeros((pred.n_frames, n_p), bool)
    for s, e, _, who in contacts:
        sel = (t >= s) & (t <= e)
        for a, name in enumerate(pred.individuals):
            if name in who.split("+"):
                in_contact[sel, a] = True
    changes = []
    for a in range(n_p):
        idx = np.flatnonzero((m[:, a] >= 0) & ~in_contact[:, a])
        # runs of frames on one true animal; runs shorter than MIN_RUN_S are flickers, not a name moving
        runs = np.split(idx, np.flatnonzero(np.diff(m[idx, a]) != 0) + 1) if len(idx) else []
        runs = [r for r in runs if t[r[-1]] - t[r[0]] >= MIN_RUN_S]
        ends = [(r[-1], r[0]) for r in runs]
        for (f0, _), (_, f1) in zip(ends[:-1], ends[1:], strict=True):
            if m[f0, a] != m[f1, a]:
                listed = any(lab == "listed" and pred.individuals[a] in who.split("+")
                             and s <= t[f1] + 1e-9 and e >= t[f0] - 1e-9
                             for s, e, lab, who in contacts)
                changes.append({"name": pred.individuals[a], "from_s": float(t[f0]), "to_s": float(t[f1]),
                                "listed": bool(listed)})
    hours = max(float(t[-1] - t[0]), 1e-9) / 3600.0
    n_listed = sum(1 for c in contacts if c[2] == "listed")
    return {
        "identity_accuracy": accuracy,
        "name_changes": len(changes),
        "unlisted_name_changes": sum(not c["listed"] for c in changes),
        "contacts": len(contacts),
        "contacts_listed": n_listed,
        "listed_share": n_listed / len(contacts) if contacts else 0.0,
        "contacts_per_hour": len(contacts) / hours,
        "listed_per_hour": n_listed / hours,
        "found_share": float(found.mean()),
        "changes": changes,
        "naming": naming,
    }
