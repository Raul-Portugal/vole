"""Run a Vole pose model on a test set's pictures, one crop per labelled animal (docs/PARITY.md, P0).

    uv run --extra train python eval/tools/parity/vole_images.py MODEL.onnx TESTSET.json OUT.json [--boxes BOXES.json]

Vole's pose model is top-down: something else says where the animal is (the fast tracker, in the application).
On labelled pictures there is no video for the tracker, so each animal's crop is placed from its labels: centred
midway between nose and tail base (the mean of its labelled points when either is missing) and sized from its
recording's median nose-to-tail-base length, as the tracker gives one length per recording. This is the
"ground-truth boxes" convention of top-down benchmarks; ``--boxes`` writes the same animals' boxes for
DeepLabCut's ``sa_images.py --boxes`` so SuperAnimal gets the same help. Output in the shared prediction format
(see ``score.py``).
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

from vole.pose.run import PoseModel  # noqa: E402

NOSE = ("nose", "snout")
TAIL = ("tail_base", "tailbase", "root_tail")


def placements(testset: dict) -> list[tuple[str, np.ndarray, float, list[float]]]:
    """(image, centre, length, box) per labelled animal, in test-set order."""
    names = testset["points"]
    ni = next((names.index(n) for n in NOSE if n in names), None)
    ti = next((names.index(n) for n in TAIL if n in names), None)
    lens: dict[str, list[float]] = {}
    for im in testset["images"]:
        for a in im["animals"]:
            xy = np.array([[np.nan, np.nan] if q is None else q for q in a], float)
            if ni is not None and ti is not None:
                lens.setdefault(im["group"], []).append(float(np.linalg.norm(xy[ni] - xy[ti])))
    group_len = {g: float(np.nanmedian(v)) for g, v in lens.items() if np.isfinite(v).any()}
    out = []
    for im in testset["images"]:
        for a in im["animals"]:
            xy = np.array([[np.nan, np.nan] if q is None else q for q in a], float)
            if ni is not None and ti is not None and np.isfinite(xy[[ni, ti]]).all():
                c = (xy[ni] + xy[ti]) / 2
            else:
                c = np.nanmean(xy, axis=0)
            length = group_len.get(im["group"])
            if length is None:  # no nose-tail pairs in this recording: the labelled extent
                ok = xy[np.isfinite(xy).all(1)]
                length = float(np.max(np.linalg.norm(ok[:, None] - ok[None], axis=-1))) if len(ok) > 1 else 50.0
            half = length  # the crop is two lengths wide
            box = [float(c[0] - half), float(c[1] - half), float(c[0] + half), float(c[1] + half)]
            out.append((im["image"], c, float(length), box))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("testset")
    ap.add_argument("out")
    ap.add_argument("--boxes", default=None, help="also write the animals' boxes for sa_images.py --boxes")
    a = ap.parse_args()
    import cv2

    ts = json.loads(Path(a.testset).read_text(encoding="utf-8"))
    model = PoseModel.load(a.model)
    res: dict[str, list] = {}
    boxes: dict[str, list] = {}
    t0 = time.perf_counter()
    cache: dict[str, np.ndarray] = {}
    for image, c, length, box in placements(ts):
        if image not in cache:
            cache.clear()
            cache[image] = cv2.imread(image, cv2.IMREAD_GRAYSCALE)
        p, s = model.predict_image(cache[image], c, length)
        res.setdefault(image, []).append({"score": 1.0, "points": [[float(x), float(y), float(v)]
                                                                   for (x, y), v in zip(p, s, strict=True)]})
        boxes.setdefault(image, []).append(box)
    out = {"tool": "vole", "model": str(a.model), "keypoints": list(model.skeleton.points), "images": res,
           "seconds": round(time.perf_counter() - t0, 1), "device": model.device}
    Path(a.out).write_text(json.dumps(out), encoding="utf-8")
    if a.boxes:
        Path(a.boxes).write_text(json.dumps(boxes), encoding="utf-8")
    print(f"{sum(len(v) for v in res.values())} animals in {len(res)} pictures, {out['seconds']} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
