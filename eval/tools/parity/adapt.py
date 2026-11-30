"""P4, "adapt to this video": does training on Vole's own sure guesses on a lab's unlabelled pictures help on that
lab? (docs/PARITY.md)

    uv run --extra train python eval/tools/parity/adapt.py --general MODEL.pt --set labouesse
        [--peak 0.5] [--spread 0.05] [--steps 3000] [--device auto] [--name TAG]

The set's recordings are split as in ``bench_few_labels.py`` (every fifth recording is the test). The pool's
pictures are used **without their labels**, as a user's own videos would be: the general model guesses each
animal's points twice (the plain crop and the crop turned half a circle and mirrored). A point becomes a
pseudo-label where the plain guess's heatmap peak is at least ``--peak`` and the two guesses agree within
``--spread`` animal lengths; an animal is kept when its nose and tail base are. The general model is then
trained further on those pseudo-labels (points not kept count for nothing), and both models are scored on the
test recordings' people's labels.

The labels place each pool crop (its centre and the recording's median length), as the fast tracker would in
the application; nothing else of them is used. Writes ``eval/results/parity/adapt_<set>.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(HERE))

from bench_few_labels import split  # noqa: E402
from score import score  # noqa: E402

TS = REPO / "eval" / "out" / "parity" / "testsets"
WORK = REPO / "eval" / "out" / "parity" / "adapt"


def guesses(model, ts: dict) -> list[dict]:  # noqa: ANN001
    """Per pool animal: image, group, points (K, 2) of the plain crop, peaks (K,), spread (K,) in lengths."""
    import cv2
    from vole_images import placements

    from vole.pose import crops as C

    perm = np.asarray(model.skeleton.flip_permutation())
    out, cache = [], {}
    groups = {im["image"]: im["group"] for im in ts["images"]}
    for image, c, length, _box in placements(ts):
        if image not in cache:
            cache.clear()
            cache[image] = cv2.imread(image, cv2.IMREAD_GRAYSCALE)
        mats = [C.crop_matrix(c, length, a, 1.0, f, model.body_lengths, model.crop_size)
                for a, f in ((0, False), (180, True))]
        p, s = model.predict_crops(np.stack([C.cut(cache[image], m, model.crop_size) for m in mats]))
        g0 = C.apply(C.invert(mats[0]), p[0])
        g1 = C.apply(C.invert(mats[1]), p[1])[perm]
        out.append({"image": image, "group": groups[image], "xy": g0, "peak": s[0],
                    "spread": np.linalg.norm(g0 - g1, axis=-1) / 2 / length})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--general", required=True, help="the general model's .pt (its .onnx and card beside it)")
    ap.add_argument("--set", default="labouesse")
    ap.add_argument("--peak", type=float, default=0.5)
    ap.add_argument("--spread", type=float, default=0.05)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--name", default="")
    a = ap.parse_args()
    from vole.pose.labels import LabelledFrame, LabelStore, Skeleton
    from vole.pose.run import PoseModel
    from vole.pose.train import TrainSettings, train_model

    general = Path(a.general)
    model = PoseModel.load(general.with_suffix(".onnx"), gpu=a.device != "cpu")
    ts = json.loads((TS / f"{a.set}.json").read_text(encoding="utf-8"))
    pool_g, test_g = split(ts)
    pool = {**ts, "images": [im for im in ts["images"] if im["group"] in pool_g]}
    test = {**ts, "name": f"{a.set}_test", "images": [im for im in ts["images"] if im["group"] in test_g]}
    t0 = time.perf_counter()
    gs = guesses(model, pool)
    pts = list(model.skeleton.points)
    ni, ti = pts.index("nose"), pts.index("tail_base")
    frames, kept_points = [], 0
    for g in gs:
        ok = (g["peak"] >= a.peak) & (g["spread"] <= a.spread)
        if not (ok[ni] and ok[ti]):
            continue
        xy = np.where(ok[:, None], g["xy"], np.nan).astype(np.float32)
        frames.append(LabelledFrame(xy, image=g["image"], group=g["group"]))
        kept_points += int(ok.sum())
    guess_s = time.perf_counter() - t0
    print(f"{len(frames)} of {len(gs)} pool animals kept, {kept_points} points", flush=True)
    sk = Skeleton.from_json(model.card["skeleton"])
    tag = a.name or f"{general.stem}_p{a.peak}_s{a.spread}"
    st = TrainSettings(steps=a.steps, batch=16, held_out_groups=[], init_from=str(general), threads=4,
                       min_frames=1, warmup=0, learning_rate=1e-3, device=a.device,
                       body_lengths=model.body_lengths, crop_size=model.crop_size)
    r = train_model(LabelStore(sk, frames), WORK / a.set, tag, st)
    adapted = PoseModel.load(r.onnx_path, gpu=a.device != "cpu")

    def predict(m) -> dict:  # noqa: ANN001
        import cv2
        from vole_images import placements

        res: dict[str, list] = {}
        for image, c, length, _box in placements(test):
            p, s = m.predict_image(cv2.imread(image, cv2.IMREAD_GRAYSCALE), c, length)
            res.setdefault(image, []).append({"score": 1.0, "points": [[float(x), float(y), float(v)]
                                                                       for (x, y), v in zip(p, s, strict=True)]})
        return {"tool": "vole", "keypoints": pts, "images": res}

    before, after = score(test, predict(model)), score(test, predict(adapted))
    path = REPO / "eval" / "results" / "parity" / f"adapt_{a.set}.json"
    table = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    table["split"] = {"test_recordings": test_g, "pool_recordings": len(pool_g), "pool_animals": len(gs)}
    row = {"general": general.stem, "peak": a.peak, "spread": a.spread, "steps": a.steps,
           "pool_animals_kept": len(frames), "points_kept": kept_points, "guess_s": round(guess_s, 1),
           "train_s": r.card["trained"]["seconds"]}
    for nm, sc in (("before", before), ("after", after)):
        row[nm] = {"all": sc["all"], "points": {k: v.get("mean_px") for k, v in sc["points"].items()}}
        print(nm, json.dumps(row[nm]["all"]), json.dumps(row[nm]["points"]), flush=True)
    table[tag] = row
    path.write_text(json.dumps(table, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
