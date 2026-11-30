"""P-bar 5 (trust), first look: do Vole's doubt signals mark its large errors? (docs/PARITY.md, P4)

    uv run python eval/tools/parity/doubt.py MODEL.onnx SET[,SET...] [--out eval/results/parity/doubt.json]

On a labelled test set (pictures, so no movement over time), each animal's crop is placed from its labels as in
``vole_images.py`` and the model is run on eight versions of it: turned by 0, 90, 180 and 270 degrees, each also
mirrored (left and right points swapped back). Signals per animal, over the head and tail points (nose, ears,
tail base):

* ``peak``: one minus the lowest heatmap peak of the plain crop (the model's own score);
* ``spread``: the largest distance of a point's eight guesses from their median, in animal lengths
  (``spread4``, ``spread2``: the same from four and two of the guesses, cheaper to run);
* ``shape``: how far the plain crop's pose is from the set's usual poses (PCA of the predictions, aligned
  nose to tail base, reconstruction error in lengths; fitted on the predictions themselves, no labels);
* ``combined``: the mean of the ranks of ``peak``, ``spread`` and ``shape``.

A large error is a head or tail point more than ``--large`` animal lengths from the label. Reported: for each
signal, of the animals flagged (the 5% and 10% most doubtful), the share with a large error, and the share of
all large errors that were flagged; the area under the ROC curve. Also the error of the eight guesses' median
against the plain crop's (does turning the crop help accuracy itself).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(HERE))

TS = REPO / "eval" / "out" / "parity" / "testsets"
KEY = ["nose", "left_ear", "right_ear", "tail_base"]
# guesses are ordered (angle 0, 90, 180, 270) x (plain, mirrored): index 2 * angle + mirrored
SUBSETS = {"spread": list(range(8)), "spread4": [0, 3, 4, 7], "spread2": [0, 5]}


def variants(model, img: np.ndarray, centre: np.ndarray, length: float) -> tuple[np.ndarray, np.ndarray]:  # noqa: ANN001
    """Eight guesses (8, K, 2) in image pixels and the plain crop's peaks (K,)."""
    from vole.pose import crops as C

    perm = np.asarray(model.skeleton.flip_permutation())
    mats, cuts = [], []
    for angle in (0, 90, 180, 270):
        for flip in (False, True):
            m = C.crop_matrix(centre, length, angle, 1.0, flip, model.body_lengths, model.crop_size)
            mats.append((m, flip))
            cuts.append(C.cut(img, m, model.crop_size))
    p, s = model.predict_crops(np.stack(cuts))
    out = []
    for (m, flip), q in zip(mats, p, strict=True):
        q = C.apply(C.invert(m), q)
        out.append(q[perm] if flip else q)
    return np.stack(out), s[0]


def aligned(xy: np.ndarray, ni: int, ti: int) -> np.ndarray:
    """Pose with the nose-tail-base midpoint at 0, nose-tail axis along x, length 1."""
    a, b = xy[ni], xy[ti]
    v = a - b
    L = np.linalg.norm(v)
    c, s = v / L
    r = np.array([[c, s], [-s, c]])
    return ((xy - (a + b) / 2) @ r.T) / L


def rank(x: np.ndarray) -> np.ndarray:
    return np.argsort(np.argsort(x)) / max(1, len(x) - 1)


def auroc(score: np.ndarray, label: np.ndarray) -> float:
    pos, neg = score[label], score[~label]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    r = rank(np.concatenate([pos, neg])) * (len(pos) + len(neg) - 1) + 1
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def run_set(model, name: str, large: float) -> dict:  # noqa: ANN001
    import cv2
    from vole_images import placements

    ts = json.loads((TS / f"{name}.json").read_text(encoding="utf-8"))
    names = list(ts["points"])
    mp = list(model.skeleton.points)
    key_m = [mp.index(k) for k in KEY if k in mp and k in names]
    key_g = [names.index(mp[k]) for k in key_m]
    ni, ti = mp.index("nose"), mp.index("tail_base")
    gts = [np.array([[np.nan, np.nan] if q is None else q for q in a], float)
           for im in ts["images"] for a in im["animals"]]
    plain, med, spread, peak = [], [], [], []
    cache: dict[str, np.ndarray] = {}
    for image, c, length, _box in placements(ts):
        if image not in cache:
            cache.clear()
            cache[image] = cv2.imread(image, cv2.IMREAD_GRAYSCALE)
        g, s = variants(model, cache[image], c, length)
        m = np.median(g, axis=0)
        plain.append(g[0])
        med.append(m)
        spread.append([np.linalg.norm(g[v] - np.median(g[v], axis=0), axis=-1).max(0) / length for v in SUBSETS.values()])
        peak.append(s)
    plain, med, spread, peak = map(np.array, (plain, med, spread, peak))
    lengths = np.array([np.linalg.norm(p[ni] - p[ti]) for p in plain])
    gl = np.array([np.linalg.norm(g[names.index("nose")] - g[names.index("tail_base")])
                   if "nose" in names and "tail_base" in names else np.nan for g in gts])
    gl = np.where(np.isfinite(gl) & (gl > 0), gl, np.nanmedian(gl))
    gk = np.stack([g[key_g] for g in gts])  # (N, k, 2)
    err_plain = np.linalg.norm(plain[:, key_m] - gk, axis=-1) / gl[:, None]
    err_med = np.linalg.norm(med[:, key_m] - gk, axis=-1) / gl[:, None]
    worst = np.nanmax(np.where(np.isfinite(err_plain), err_plain, -1), axis=1)
    has = np.isfinite(err_plain).any(1)
    # shape: PCA of the aligned plain poses over the head-tail points and the rest the model gives
    al = np.stack([aligned(p, ni, ti).ravel() for p in plain])
    ok = np.isfinite(al).all(1) & (lengths > 0)
    mu = al[ok].mean(0)
    u, sv, vt = np.linalg.svd(al[ok] - mu, full_matrices=False)
    k = int(np.searchsorted(np.cumsum(sv**2) / np.sum(sv**2), 0.95)) + 1
    rec = (al - mu) @ vt[:k].T @ vt[:k] + mu
    shape = np.where(ok, np.linalg.norm((al - rec).reshape(len(al), -1, 2), axis=-1).max(1), np.inf)
    sig = {"peak": 1 - peak[:, key_m].min(1), "shape": shape}
    for j, nm in enumerate(SUBSETS):
        sig[nm] = spread[:, j][:, key_m].max(1)
    sig["combined"] = (rank(sig["peak"]) + rank(sig["spread"]) + rank(sig["shape"])) / 3
    lab = (worst > large)[has]
    out = {"animals": int(has.sum()), "large_errors": int(lab.sum()), "large_share": round(float(lab.mean()), 4),
           "pca_components": k, "signals": {}}
    for nm, v in sig.items():
        v = v[has]
        order = np.argsort(-v)
        row = {"auroc": round(auroc(v, lab), 3)}
        for share in (0.05, 0.10):
            n = max(1, int(round(share * len(v))))
            f = order[:n]
            row[f"flag{int(share * 100)}"] = {"flagged": n, "precision": round(float(lab[f].mean()), 3),
                                              "recall": round(float(lab[f].sum() / max(1, lab.sum())), 3)}
        n = min(100, len(v))
        row["top100_large"] = int(lab[order[:n]].sum())
        out["signals"][nm] = row
    out["error_pct_length"] = {
        "plain_mean": round(float(100 * np.nanmean(err_plain)), 3),
        "median_of_8_mean": round(float(100 * np.nanmean(err_med)), 3),
        "plain_large": round(float(np.nanmean(np.nanmax(np.where(np.isfinite(err_plain), err_plain, -1), 1)[has] > large)), 4),
        "median_of_8_large": round(float(np.nanmean(np.nanmax(np.where(np.isfinite(err_med), err_med, -1), 1)[has] > large)), 4),
    }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("sets")
    ap.add_argument("--large", type=float, default=0.15, help="large error, in animal lengths")
    ap.add_argument("--out", default=str(REPO / "eval/results/parity/doubt.json"))
    ap.add_argument("--gpu", action="store_true")
    a = ap.parse_args()
    from vole.pose.run import PoseModel

    model = PoseModel.load(a.model, gpu=a.gpu)
    res = {"model": Path(a.model).stem, "large_error_lengths": a.large, "sets": {}}
    for s in a.sets.split(","):
        res["sets"][s] = run_set(model, s, a.large)
        print(s, json.dumps(res["sets"][s], indent=1), flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
