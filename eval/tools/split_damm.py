"""The network that splits touching mice, trained and checked on DAMM's outlined mice (Kaul et al. 2024, CC BY 4.0).

    uv run --extra train python eval/tools/split_damm.py patches       # pictures -> patches (once)
    uv run --extra train python eval/tools/split_damm.py train [--steps N] [--out PATH]
    uv run --extra train python eval/tools/split_damm.py check MODEL.onnx

Data: eval/data/damm/detection_datasets/ (``detection_datasets.zip`` from Hugging Face
``gauravkaul/DAMM_mouse_detection``, unzipped; the zip itself was removed to save disk). Every mouse in every picture
outlined by a person (COCO-style polygons). Sets left out of training, for checking: every set of the lab whose
videos make DAMM's tracking clips (``golden_*``) and ``mars_multi`` (CalMS21's cage: the CalMS21 test videos are
checked end to end); the rat set is left out (rats are out of scope).

``check`` compares, on the held-out pictures where two mice touch, the classical split (each pixel of the two mice's
union to the nearer of the two *true* centres, generous to it: the tracker only has predicted ones) with the
network's (no centres given): per mouse, the overlap of its share with its true outline (IoU), and the share of
mice whose part is mostly the other mouse.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

ROOT = REPO / "eval" / "data" / "damm" / "detection_datasets"
OUT = REPO / "eval" / "out" / "split"
HELD_OUT = ("golden_", "mars_multi")
LEAVE_OUT = ("mcdannald_rat",)


def sets() -> list[Path]:
    return sorted(p.parent for p in ROOT.rglob("metadata.json"))


def held_out(d: Path) -> bool:
    return any(d.name.startswith(h) for h in HELD_OUT)


def images(d: Path):  # noqa: ANN201
    meta = json.loads((d / "metadata.json").read_text())
    if isinstance(meta, dict):
        meta = meta["annotations"]
    for e in meta:
        polys = []
        for a in e["annotations"]:
            parts = [np.asarray(s, np.float64).reshape(-1, 2) for s in a["segmentation"] if len(s) >= 6]
            if parts:
                polys.append(parts)
        if polys:
            yield d / Path(e["file_name"]).name, e["height"], e["width"], polys


def label_map(h: int, w: int, polys: list) -> np.ndarray:
    lab = np.zeros((h, w), np.uint8)
    for k, parts in enumerate(polys, 1):
        for p in parts:
            cv2.fillPoly(lab, [np.round(p).astype(np.int32)], k)
    return lab


def length_of(parts: list) -> float:
    pts = np.concatenate(parts).astype(np.float32)
    return float(max(cv2.minAreaRect(pts)[1]))


def make_patches() -> None:
    from vole.tracking.split_train import PATCH, PATCH_LENGTH

    OUT.mkdir(parents=True, exist_ok=True)
    gray_l, lab_l, grp_l, foc_l = [], [], [], []
    started = time.monotonic()
    names = []
    for gi, d in enumerate(sets()):
        if held_out(d) or any(d.name.startswith(x) for x in LEAVE_OUT):
            continue
        names.append(d.name)
        n0 = len(gray_l)
        for path, _h, _w, polys in images(d):
            img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            lab = label_map(img.shape[0], img.shape[1], polys)
            L = float(np.median([length_of(p) for p in polys]))
            if L < 10:
                continue
            s = PATCH_LENGTH / L
            for k in range(1, len(polys) + 1):
                ys, xs = np.nonzero(lab == k)
                if len(xs) < 20:
                    continue
                c = np.array([xs.mean(), ys.mean()])
                M = np.array([[s, 0, PATCH / 2 - s * c[0]], [0, s, PATCH / 2 - s * c[1]]], np.float32)
                g = cv2.warpAffine(img, M, (PATCH, PATCH), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REFLECT)
                lb = cv2.warpAffine(lab, M, (PATCH, PATCH), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
                gray_l.append(g)
                lab_l.append(lb)
                grp_l.append(gi)
                foc_l.append(k)
        print(f"{d.name}: {len(gray_l) - n0} patches ({time.monotonic() - started:.0f} s)", flush=True)
    np.savez(OUT / "patches.npz", gray=np.stack(gray_l), labels=np.stack(lab_l), group=np.array(grp_l),
             focus=np.array(foc_l), sets=np.array(names))
    print("patches:", len(gray_l))


def load_patches():  # noqa: ANN201
    from vole.tracking.split_train import Patches

    z = np.load(OUT / "patches.npz")
    return Patches(z["gray"], z["labels"], z["group"], z["focus"])


def train(steps: int, out: Path) -> None:
    import torch

    from vole.tracking.split_train import SplitTrainSettings, export_onnx, train_splitter

    p = load_patches()
    print("patches", len(p), flush=True)
    model, rec = train_splitter(p, p, SplitTrainSettings(steps=steps))
    out.parent.mkdir(parents=True, exist_ok=True)
    export_onnx(model, out)
    torch.save(model.state_dict(), out.with_suffix(".pt"))
    card = {"name": "Splitter of touching mice", "trained_on": "DAMM detection sets (Kaul et al. 2024, CC BY 4.0), "
            "all but the golden_* sets, mars_multi and the rat set", "record": rec}
    out.with_suffix(".json").write_text(json.dumps(card, indent=1), encoding="utf-8")
    print("written", out)


def _classical(xs: np.ndarray, ys: np.ndarray, cents: np.ndarray) -> np.ndarray:
    """Each pixel to the nearer centre, centres moved to their pixels' mean six times (as the tracker's _split)."""
    pts = np.c_[xs, ys].astype(np.float64)
    c = cents.astype(np.float64).copy()
    for _ in range(6):
        cl = ((pts[:, None] - c[None]) ** 2).sum(-1).argmin(1)
        for j in range(len(c)):
            if np.any(cl == j):
                c[j] = pts[cl == j].mean(0)
    return ((pts[:, None] - c[None]) ** 2).sum(-1).argmin(1)


def _ious(got: np.ndarray, truth: np.ndarray) -> list[float]:
    from scipy.optimize import linear_sum_assignment

    iou = np.zeros((2, 2))
    for i in range(2):
        for j in range(2):
            uni = np.sum((got == i) | (truth == j))
            iou[i, j] = np.sum((got == i) & (truth == j)) / uni if uni else 0.0
    r, c = linear_sum_assignment(-iou)
    return iou[r, c].tolist()


def check(model_path: Path) -> dict:
    from vole.tracking.split import LearnedSplitter

    sp = LearnedSplitter(model_path)
    rows: dict[str, list[float]] = {"classical_true_centres": [], "learned": []}
    per_set: dict[str, dict[str, list[float]]] = {}
    fails = 0
    k3 = np.ones((3, 3), np.uint8)
    for d in sets():
        if not held_out(d):
            continue
        for path, _h, _w, polys in images(d):
            if len(polys) < 2:
                continue
            img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            lab = label_map(img.shape[0], img.shape[1], polys)
            L = float(np.median([length_of(p) for p in polys]))
            masks = [(lab == k).astype(np.uint8) for k in range(1, len(polys) + 1)]
            grown = [cv2.dilate(m, k3, iterations=max(1, int(0.03 * L))) for m in masks]
            for a in range(len(masks)):
                for b in range(a + 1, len(masks)):
                    if not (grown[a] & grown[b]).any() or masks[a].sum() < 20 or masks[b].sum() < 20:
                        continue  # only touching pairs
                    union = (masks[a] | masks[b]).astype(bool)
                    ys, xs = np.nonzero(union)
                    truth = np.where(masks[a][ys, xs] > 0, 0, 1)
                    cents = np.array([[np.nonzero(m)[1].mean(), np.nonzero(m)[0].mean()] for m in (masks[a], masks[b])])
                    cl = _classical(xs, ys, cents)
                    box = (int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))
                    ll = sp.split(img, union, box, 2, L, seeds=cents)
                    if ll is None:
                        fails += 1
                        ll = cl
                    for name, got in (("classical_true_centres", cl), ("learned", ll)):
                        vals = _ious(got, truth)
                        rows[name] += vals
                        per_set.setdefault(d.name, {}).setdefault(name, []).extend(vals)
    out: dict = {"pairs": len(rows["learned"]) // 2, "learned_gave_up": fails}
    for name, v in rows.items():
        arr = np.array(v)
        out[name] = {"mean_iou": float(arr.mean()), "median_iou": float(np.median(arr)),
                     "share_below_0.5": float(np.mean(arr < 0.5))}
    out["per_set_mean_iou"] = {s: {n: round(float(np.mean(v)), 3) for n, v in d_.items()} for s, d_ in per_set.items()}
    dest = REPO / "eval" / "results" / "touching"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / f"split_check_{model_path.stem}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("patches", "train", "check"))
    ap.add_argument("model", nargs="?")
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--out", type=Path, default=OUT / "mouse_splitter.onnx")
    a = ap.parse_args()
    if a.command == "patches":
        make_patches()
    elif a.command == "train":
        train(a.steps, a.out)
    else:
        check(Path(a.model))


if __name__ == "__main__":
    main()
