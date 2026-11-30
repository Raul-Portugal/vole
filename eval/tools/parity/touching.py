"""Pose for animals that touch (docs/PARITY.md section 12, P5): do points land on the neighbour?

    uv run python eval/tools/parity/touching.py mars-set            # MARS pictures model B never saw
    uv run --extra train python eval/tools/parity/touching.py run MODEL.onnx SET OUT.json [--seed 0]
    uv run python eval/tools/parity/touching.py score SET PRED.json [PRED.json ...] [--out OUT.json]

``run`` places each labelled animal's crop as ``vole_images.py`` does (centred between its labelled nose and tail
base, sized from its recording's median length). A conditioned model (card ``input.condition``) also gets this
animal's and the other labelled animals' bodies as ellipses drawn from their labels with the fast tracker's typical
error (``vole.pose.crops.ellipse_from_points`` with a seeded generator), as the tracker gives them in the
application. ``score`` sorts animals by how close the nearest other animal is (centre to centre, in the
recording's median nose-to-tail-base length) and reports, for nose, ears and tail base: mean error, the share of
large errors (over a quarter of the length) and of **jumps**: a large error where the point is nearer some labelled
point of another animal than any labelled point of its own.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

TESTSETS = REPO / "eval" / "out" / "parity" / "testsets"
HEAD_TAIL = ("nose", "left_ear", "right_ear", "tail_base")
BINS = (("touching", 0.0, 1.0), ("near", 1.0, 2.0), ("alone", 2.0, 1e9))


def mars_set(n: int = 1500, seed: int = 7) -> Path:
    """MARS top-view pictures not among the 3,000 model B (and C) trained on (``corpus.mars_frames``' seed 0)."""
    from corpus import MARS, MARS_MAP
    from testsets import write

    recs = json.loads((MARS / "MARS_keypoints_top.json").read_text(encoding="utf-8"))
    used = set(np.random.default_rng(0).choice(len(recs), size=3000, replace=False).tolist())
    rest = [i for i in range(len(recs)) if i not in used]
    pick = sorted(np.random.default_rng(seed).choice(rest, size=n, replace=False).tolist())
    images = []
    for i in pick:
        r = recs[i]
        animals = [[[float(c["x"][k]), float(c["y"][k])] for k in range(len(MARS_MAP))] for c in r["coords"].values()]
        images.append({"image": str((MARS / "raw_images_top" / r["filename"]).resolve()), "group": "mars",
                       "animals": animals})
    return write({"name": "mars_unseen", "points": list(MARS_MAP), "images": images,
                  "source": "MARS (Segalin et al. 2021), CC BY-NC 4.0; median of five annotators",
                  "note": f"{n} pictures not among the 3,000 the general models trained on (seed 0)"})


def _animals(im: dict) -> list[np.ndarray]:
    return [np.array([[np.nan, np.nan] if q is None else q for q in a], float) for a in im["animals"]]


def run(model_path: str, set_path: str, out: str, seed: int = 0) -> None:
    import cv2
    from vole_images import placements

    from vole.pose import crops as C
    from vole.pose.run import PoseModel

    ts = json.loads(Path(set_path).read_text(encoding="utf-8"))
    names = ts["points"]
    li = (names.index("nose"), names.index("tail_base")) if {"nose", "tail_base"} <= set(names) else None
    model = PoseModel.load(model_path)
    rng = np.random.default_rng(seed)
    place = iter(placements(ts))
    res: dict[str, list] = {}
    t0 = time.perf_counter()
    for im in ts["images"]:
        img = cv2.imread(im["image"], cv2.IMREAD_GRAYSCALE)
        gts = _animals(im)
        for a, xy in enumerate(gts):
            image, c, length, _ = next(place)
            assert image == im["image"]
            own = others = None
            if model.conditioned:
                own = C.ellipse_from_points(xy, li, length, rng)
                others = [e for b, o in enumerate(gts) if b != a
                          if (e := C.ellipse_from_points(o, li, length, rng)) is not None]
            p, s = model.predict_image(img, c, length, own, others)
            res.setdefault(im["image"], []).append(
                {"score": 1.0, "points": [[float(x), float(y), float(v)] for (x, y), v in zip(p, s, strict=True)]})
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps({"tool": "vole", "model": str(model_path), "keypoints": list(model.skeleton.points),
                                     "images": res, "conditioned": model.conditioned, "seed": seed,
                                     "seconds": round(time.perf_counter() - t0, 1), "device": model.device}),
                         encoding="utf-8")
    print(f"{sum(len(v) for v in res.values())} animals, {time.perf_counter() - t0:.0f} s, conditioned "
          f"{model.conditioned}")


def score(set_path: str, pred_path: str) -> dict:
    """Per neighbour-distance bin: mean error (share of length), large errors and jumps for nose, ears, tail base.
    Animals are scored in the order ``run`` wrote them (one prediction per labelled animal, same order)."""
    from vole_images import placements

    ts = json.loads(Path(set_path).read_text(encoding="utf-8"))
    pred = json.loads(Path(pred_path).read_text(encoding="utf-8"))
    names = ts["points"]
    pnames = pred["keypoints"]
    pts = [n for n in HEAD_TAIL if n in names and n in pnames]
    lengths = {}
    for image, _c, length, _ in placements(ts):
        lengths.setdefault(image, []).append(length)
    rows = []
    for im in ts["images"]:
        gts = _animals(im)
        preds = pred["images"].get(im["image"], [])
        if len(preds) != len(gts):
            continue
        cen = [np.nanmean(g, axis=0) if not {"nose", "tail_base"} <= set(names)
               else (g[names.index("nose")] + g[names.index("tail_base")]) / 2 for g in gts]
        for a, g in enumerate(gts):
            L = lengths[im["image"]][a]
            others = [o for b, o in enumerate(gts) if b != a]
            nn = min((float(np.linalg.norm(cen[a] - cen[b])) for b in range(len(gts)) if b != a), default=np.inf)
            nn = nn / L if np.isfinite(nn) else np.inf
            p = np.array([q[:2] for q in preds[a]["points"]], float)
            own_pts = g[np.isfinite(g).all(1)]
            oth_pts = np.concatenate([o[np.isfinite(o).all(1)] for o in others]) if others else np.zeros((0, 2))
            for n in pts:
                gt, pp = g[names.index(n)], p[pnames.index(n)]
                if not (np.isfinite(gt).all() and np.isfinite(pp).all()):
                    continue
                e = float(np.linalg.norm(pp - gt)) / L
                large = e > 0.25
                jump = False
                if large and len(oth_pts):
                    jump = float(np.min(np.linalg.norm(oth_pts - pp, axis=1))) < \
                        float(np.min(np.linalg.norm(own_pts - pp, axis=1)))
                rows.append((nn, n, e, large, jump))
    out: dict = {"set": ts["name"], "pred": pred_path, "conditioned": pred.get("conditioned"), "bins": {}}
    for label, lo, hi in BINS:
        sel = [r for r in rows if lo <= r[0] < hi]
        if not sel:
            continue
        e = np.array([r[2] for r in sel])
        out["bins"][label] = {
            "points": len(sel), "mean_error_pct_length": round(100 * float(e.mean()), 2),
            "median_error_pct_length": round(100 * float(np.median(e)), 2),
            "large_pct": round(100 * float(np.mean([r[3] for r in sel])), 2),
            "jump_pct": round(100 * float(np.mean([r[4] for r in sel])), 2),
            "by_point_mean_pct": {n: round(100 * float(np.mean([r[2] for r in sel if r[1] == n])), 2)
                                  for n in pts if any(r[1] == n for r in sel)},
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("mars-set")
    r = sub.add_parser("run")
    r.add_argument("model")
    r.add_argument("set")
    r.add_argument("out")
    r.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("score")
    s.add_argument("set")
    s.add_argument("preds", nargs="+")
    s.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.cmd == "mars-set":
        mars_set()
    elif a.cmd == "run":
        run(a.model, a.set, a.out, a.seed)
    else:
        res = [score(a.set, p) for p in a.preds]
        for r_ in res:
            print(Path(r_["pred"]).name, "conditioned" if r_["conditioned"] else "")
            for b, v in r_["bins"].items():
                print(f"  {b:9s} n={v['points']:6d} mean {v['mean_error_pct_length']:6.2f}% median "
                      f"{v['median_error_pct_length']:5.2f}% large {v['large_pct']:5.2f}% jumps {v['jump_pct']:5.2f}%")
        if a.out:
            Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
