"""Score pose predictions against a test set's hand labels (docs/PARITY.md, P0).

    uv run python eval/tools/parity/score.py TESTSET.json PRED.json [--map ours=theirs,...] [--out OUT.json]

Test set (made by ``testsets.py``): ``{"name", "points": [...], "images": [{"image", "group", "animals":
[[[x, y] or null per point], ...]}]}``. Predictions (Vole's ``vole_images.py``, DeepLabCut's ``sa_images.py`` /
``sa_finetune.py``, SLEAP's ``sleap_train_predict.py``): ``{"keypoints": [...], "images": {path: [{"score",
"points": [[x, y, conf], ...]}]}}``. Predicted animals are matched to labelled ones per picture (Hungarian, mean
distance over the points both have). Points are compared by name; ``--map`` renames prediction points (e.g.
``nose=snout``). Unmatched labelled animals count as missed, not as errors.

Reported per point and over all compared points: mean error in pixels (what DeepLabCut and the SuperAnimal
paper call RMSE), median, 90th percentile, error as a share of the animal's labelled nose-to-tail-base length, and
PCK (share within 5% and 10% of that length). A prediction counts whatever its confidence (``--min-conf`` to cut);
the share of points given is reported beside.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

NOSE = ("nose", "snout")
TAIL = ("tail_base", "tailbase", "root_tail")


def _norm(p: str) -> str:
    return str(Path(p).resolve()).lower()


def _length(xy: np.ndarray, names: list[str]) -> float:
    ni = next((names.index(n) for n in NOSE if n in names), None)
    ti = next((names.index(n) for n in TAIL if n in names), None)
    if ni is None or ti is None:
        return float("nan")
    return float(np.linalg.norm(xy[ni] - xy[ti]))


def score(testset: dict, pred: dict, mapping: dict[str, str] | None = None, min_conf: float = 0.0) -> dict:
    gt_names = list(testset["points"])
    mapping = mapping or {}
    p_names = [mapping.get(n, n) for n in pred["keypoints"]]
    shared = [n for n in gt_names if n in p_names]
    gi = [gt_names.index(n) for n in shared]
    pi = [p_names.index(n) for n in shared]
    preds = {_norm(k): v for k, v in pred["images"].items()}
    # typical length per recording, for animals whose own nose or tail base is not labelled
    lens: dict[str, list[float]] = {}
    for im in testset["images"]:
        for a in im["animals"]:
            xy = np.array([[np.nan, np.nan] if q is None else q for q in a], float)
            lens.setdefault(im["group"], []).append(_length(xy, gt_names))
    group_len = {g: float(np.nanmedian(v)) if np.isfinite(v).any() else float("nan") for g, v in lens.items()}
    err, rel, given, n_animals, n_missed = [], [], [], 0, 0
    for im in testset["images"]:
        gts = [np.array([[np.nan, np.nan] if q is None else q for q in a], float)[gi] for a in im["animals"]]
        cand = []
        for c in preds.get(_norm(im["image"]), []):
            p = np.array([q[:2] if q is not None else [np.nan, np.nan] for q in c["points"]], float)[pi]
            conf = np.array([q[2] if q is not None and len(q) > 2 else 1.0 for q in c["points"]], float)[pi]
            p[conf < min_conf] = np.nan
            cand.append(p)
        n_animals += len(gts)
        if not cand:
            n_missed += len(gts)
            continue
        cost = np.zeros((len(gts), len(cand)))
        for i, g in enumerate(gts):
            for j, p in enumerate(cand):
                d = np.linalg.norm(g - p, axis=1)
                cost[i, j] = np.nanmean(d) if np.isfinite(d).any() else 1e9
        rows, cols = linear_sum_assignment(cost)
        matched = dict(zip(rows, cols, strict=True))
        for i, g in enumerate(gts):
            if i not in matched:
                n_missed += 1
                continue
            p = cand[matched[i]]
            full = np.array([[np.nan, np.nan] if q is None else q for q in im["animals"][i]], float)
            length = _length(full, gt_names)
            if not np.isfinite(length):
                length = group_len.get(im["group"], float("nan"))
            d = np.linalg.norm(g - p, axis=1)
            lab = np.isfinite(g).all(1)
            err.append(np.where(lab, d, np.nan))
            rel.append(np.where(lab, d / length, np.nan))
            given.append(np.where(lab, np.isfinite(p).all(1), np.nan))
    e, q, gv = np.array(err), np.array(rel), np.array(given, float)

    def stats(a: np.ndarray, b: np.ndarray, g: np.ndarray) -> dict:
        ok = np.isfinite(a)
        if not ok.any():
            return {"n": 0, "given": round(float(np.nanmean(g)), 4) if np.isfinite(g).any() else None}
        return {"n": int(ok.sum()), "mean_px": round(float(a[ok].mean()), 3),
                "median_px": round(float(np.median(a[ok])), 3), "p90_px": round(float(np.percentile(a[ok], 90)), 3),
                "mean_pct_length": round(float(100 * np.nanmean(b[ok])), 3),
                "median_pct_length": round(float(100 * np.nanmedian(b[ok])), 3),
                "pck05": round(float(np.nanmean(b[ok] <= 0.05)), 4), "pck10": round(float(np.nanmean(b[ok] <= 0.10)), 4),
                "given": round(float(np.nanmean(g)), 4)}

    if e.size == 0:
        return {"testset": testset.get("name"), "n_animals": n_animals, "missed_animals": n_missed, "all": {"n": 0}}
    return {"testset": testset.get("name"), "prediction": pred.get("model") or pred.get("tool"),
            "points_compared": shared, "n_animals": n_animals, "missed_animals": n_missed,
            "all": stats(e.ravel(), q.ravel(), gv.ravel()),
            "points": {n: stats(e[:, k], q[:, k], gv[:, k]) for k, n in enumerate(shared)}}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("testset")
    ap.add_argument("pred")
    ap.add_argument("--map", default="", help="prediction point renames, ours=theirs,...")
    ap.add_argument("--min-conf", type=float, default=0.0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    mapping = dict(kv.split("=") for kv in a.map.split(",") if kv)
    inv = {v: k for k, v in mapping.items()}  # prediction name -> test-set name
    r = score(json.loads(Path(a.testset).read_text(encoding="utf-8")),
              json.loads(Path(a.pred).read_text(encoding="utf-8")), inv, a.min_conf)
    print(json.dumps({"all": r["all"], "missed_animals": r.get("missed_animals"), "n_animals": r.get("n_animals")}))
    if a.out:
        Path(a.out).write_text(json.dumps(r, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
