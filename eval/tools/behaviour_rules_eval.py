"""The rules of `vole.behaviour.rules` against Sturman et al.'s raters (called by behaviour_sturman.py).

For each rule: its default settings on every video, and settings chosen leaving each video out
(the setting with the best mean kappa against the raters on the other videos, judged on the one
left out). Stretch-attend is also run with Holly et al.'s published settings, untouched.
"""

from __future__ import annotations

import itertools
from dataclasses import replace

import numpy as np

from vole.behaviour.bouts import bouts_from_flags, clip_bouts, flags_from_bouts, moment_kappa
from vole.behaviour.rules import RATE_HZ, Grooming, NoseBeyondFloor, StretchAttend, detect

GRIDS = {
    "grooming": {"max_speed": [0.2, 0.3, 0.45], "max_elongation": [1.5, 1.6, 1.7, 1.8],
                 "min_body_motion": [0.0, 0.3, 0.6, 1.0], "smooth_s": [0.5, 1.0], "gap_s": [0.5, 2.0]},
    "rearing against the wall": {"min_reach": [0.06, 0.1, 0.15, 0.2], "max_wall_distance": [0.4, 0.6, 1.0],
                                 "gap_s": [0.2, 0.5, 1.0], "min_s": [0.3, 0.6]},
    "head dip": {"min_reach": [0.03, 0.06, 0.1, 0.15, 0.2, 0.3], "gap_s": [0.2, 0.5, 1.0], "min_s": [0.2, 0.4]},
    "stretch-attend": {"min_eccentricity": [0.88, 0.90, 0.92, 0.94], "max_speed_cm_s": [4.0, 8.0, 12.0]},
}


def _plan(test: str) -> list[tuple[str, object, bool]]:
    """(label in the raters' files, rule with its defaults, whether to choose settings)."""
    if test == "oft":
        return [("Supported", NoseBeyondFloor.wall_rearing(), True), ("Grooming", Grooming(), True)]
    return [("Head Dip", NoseBeyondFloor(), True), ("Stretch", StretchAttend.plus_maze(), True),
            ("Grooming", Grooming(), True)]


def _with_stretch(labels: dict) -> dict:
    for lab in labels.values():
        for r in lab["raters"].values():
            both = sorted(r.get("Protected Stretch", []) + r.get("Unprotected Stretch", []))
            merged: list[list[float]] = []
            for a, b in both:
                if merged and a <= merged[-1][1]:
                    merged[-1][1] = max(merged[-1][1], b)
                else:
                    merged.append([a, b])
            r["Stretch"] = [tuple(x) for x in merged]
    return labels


def _score(ft, rule, lab, behaviour) -> float:  # noqa: ANN001
    t0, t1 = lab["span"]
    inside = (ft.time_s >= t0) & (ft.time_s < t1)
    flags = rule.flags(ft) & ft.known
    det = flags_from_bouts(ft.time_s, bouts_from_flags(ft.time_s, flags, rule.min_s, rule.gap_s, 1 / RATE_HZ))
    ks = [moment_kappa(flags_from_bouts(ft.time_s, clip_bouts(r.get(behaviour, []), t0, t1)), det, inside)
          for r in lab["raters"].values()]
    ks = [k for k in ks if np.isfinite(k)]
    return float(np.mean(ks)) if ks else float("nan")


def run_rules(test, tracks_dir, labels, agreement_table, features_for) -> dict:  # noqa: ANN001
    labels = _with_stretch(labels)
    fts = {vid: features_for(test, vid, tracks_dir)[2] for vid in sorted(labels)}
    result: dict = {"test": test, "videos": len(fts), "rules": {}}
    for behaviour, rule, choose in _plan(test):
        entry: dict = {"rater_label": behaviour, "defaults": rule.__dict__ if hasattr(rule, "__dict__") else {}}
        default_det = {vid: {behaviour: detect(ft, rule)["bouts"]} for vid, ft in fts.items()}
        entry["default"] = agreement_table(test, default_det, labels)[behaviour]
        if choose:
            grid = GRIDS[rule.name]
            keys = list(grid)
            options = [replace(rule, **dict(zip(keys, combo, strict=True))) for combo in itertools.product(*grid.values())]
            scores = np.array([[_score(fts[v], o, labels[v], behaviour) for v in fts] for o in options])
            chosen_det, chosen = {}, {}
            vids = list(fts)
            for k, vid in enumerate(vids):
                others = np.nanmean(np.delete(scores, k, axis=1), axis=1)
                best = options[int(np.nanargmax(others))]
                chosen[vid] = {key: getattr(best, key) for key in keys}
                chosen_det[vid] = {behaviour: detect(fts[vid], best)["bouts"]}
            entry["left_out"] = agreement_table(test, chosen_det, labels)[behaviour]
            entry["chosen_settings"] = chosen
            overall = options[int(np.nanargmax(np.nanmean(scores, axis=1)))]
            entry["best_on_all"] = {key: getattr(overall, key) for key in keys}
        result["rules"][rule.name] = entry
    return result
