"""P0, few labels: how good each tool gets from 10 to 200 labelled frames of a lab it never saw (docs/PARITY.md).

    uv run --extra train python eval/tools/parity/bench_few_labels.py [--set labouesse] [--n 10,25,50,100,200]
        [--seeds 0] [--methods vole_general,vole_scratch,sa_finetune,dlc_imagenet,sleap] --general MODEL.pt [--reuse]

The set's recordings are split once: every fifth recording (sorted names) is the test, the rest the pool. For each
N and seed the same N frames are drawn from the pool for every method, written as a DeepLabCut project of their own
(``eval/out/parity/few/projects/``) so DeepLabCut and SLEAP train on exactly those frames. Each method predicts the
test recordings' frames; Vole and DeepLabCut get the same animal boxes (from the labels; ``vole_images.py``),
SLEAP's single-animal model looks at the whole picture. Scores: ``score.py``; table:
``eval/results/parity/few_labels_<set>.json``.

Methods:
* ``vole_general``: Vole's network started from a general model (``--general``, its ``.pt``), points by name.
* ``vole_scratch``: the same network from random weights (Vole's default today).
* ``sa_finetune``: SuperAnimal-TopViewMouse HRNet-w32 fine-tuned (DeepLabCut 3.0.2, ``sa_finetune.py``).
* ``dlc_imagenet``: DeepLabCut's top-down HRNet-w32 from ImageNet weights (the SuperAnimal paper's baseline).
* ``sleap``: SLEAP's single-instance UNet (sleap-nn), from scratch.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(HERE))

from score import _norm, score  # noqa: E402

TS = REPO / "eval" / "out" / "parity" / "testsets"
FEW = REPO / "eval" / "out" / "parity" / "few"
ENVS = REPO / "eval" / "envs"


def split(ts: dict) -> tuple[list[str], list[str]]:
    groups = sorted({im["group"] for im in ts["images"]})
    test = groups[::5]
    return [g for g in groups if g not in test], test


def write_project(ts: dict, images: list[dict], path: Path) -> None:
    """A DeepLabCut single-animal project holding exactly these labelled pictures (points as the test set names
    them; SuperAnimal's names, so DeepLabCut's keypoint matching finds them)."""
    if path.exists():
        shutil.rmtree(path)
    pts = ts["points"]
    by: dict[str, list[dict]] = {}
    for im in images:
        by.setdefault(im["group"], []).append(im)
    for g, ims in by.items():
        d = path / "labeled-data" / g
        d.mkdir(parents=True)
        rows = [["scorer"] + ["bench"] * 2 * len(pts), ["bodyparts"] + [p for p in pts for _ in (0, 1)],
                ["coords"] + ["x", "y"] * len(pts)]
        seen = set()
        for im in ims:
            name = Path(im["image"]).name
            if name in seen:
                continue
            seen.add(name)
            shutil.copy(im["image"], d / name)
            a = im["animals"][0]
            rows.append([f"labeled-data/{g}/{name}"] + [("" if q is None else f"{q[k]:.3f}") for q in a for k in (0, 1)])
        with open(d / "CollectedData_bench.csv", "w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerows(rows)
    cfg = {"Task": "bench", "scorer": "bench", "date": "Nov25", "multianimalproject": False, "identity": None,
           "project_path": str(path), "video_sets": {}, "bodyparts": pts, "start": 0, "stop": 1,
           "numframes2pick": 20, "skeleton": [], "skeleton_color": "black", "pcutoff": 0.6, "dotsize": 8,
           "alphavalue": 0.7, "colormap": "rainbow", "TrainingFraction": [0.95], "iteration": 0,
           "default_net_type": "resnet_50", "default_augmenter": "default", "snapshotindex": -1, "batch_size": 8,
           "cropping": False, "x1": 0, "x2": 640, "y1": 277, "y2": 624, "corner2move2": [50, 50], "move2corner": True}
    (path / "config.yaml").write_text(json.dumps(cfg, indent=1), encoding="utf-8")  # JSON is valid YAML


def vole_train(ts: dict, train_images: list[dict], name: str, init: str | None, steps: int, out: Path) -> Path:
    from corpus import SKELETON

    from vole.pose.labels import LabelledFrame, LabelStore, Skeleton
    from vole.pose.train import TrainSettings, train_model

    pts = ts["points"]
    pairs = [(a, b) for a, b in SKELETON.pairs if a in pts and b in pts]
    sk = Skeleton("bench", pts, pairs, ("nose", "tail_base"), {"nose": "nose", "tail_base": "tail_base"})
    frames = [LabelledFrame(np.array([[np.nan, np.nan] if q is None else q for q in im["animals"][0]], np.float32),
                            image=im["image"], group=im["group"]) for im in train_images]
    st = TrainSettings(steps=steps, batch=16, held_out_groups=[], init_from=init, threads=4, min_frames=1,
                       warmup=0 if init else min(200, steps // 10), learning_rate=1e-3 if init else 2e-3)
    r = train_model(LabelStore(sk, frames), out, name, st)
    return r.onnx_path


def run(cmd: list, log: Path) -> None:
    with open(log, "w", encoding="utf-8") as fh:
        subprocess.run([str(c) for c in cmd], check=True, stdout=fh, stderr=subprocess.STDOUT,
                       env={**__import__("os").environ, "PYTHONUNBUFFERED": "1"})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="labouesse")
    ap.add_argument("--n", default="10,25,50,100,200")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--methods", default="vole_general,vole_scratch,sa_finetune,dlc_imagenet,sleap")
    ap.add_argument("--general", default=None, help="the general model's .pt for vole_general")
    ap.add_argument("--vole-steps", type=int, default=3000)
    ap.add_argument("--reuse", action="store_true")
    a = ap.parse_args()
    ts = json.loads((TS / f"{a.set}.json").read_text(encoding="utf-8"))
    pool_g, test_g = split(ts)
    pool = [im for im in ts["images"] if im["group"] in pool_g]
    test_images = [im for im in ts["images"] if im["group"] in test_g]
    test_ts = {**ts, "name": f"{a.set}_test", "images": test_images}
    base = FEW / a.set
    base.mkdir(parents=True, exist_ok=True)
    test_path = base / "test.json"
    test_path.write_text(json.dumps(test_ts), encoding="utf-8")
    (base / "test_images.txt").write_text("\n".join(im["image"] for im in test_images) + "\n", encoding="utf-8")
    boxes = base / "test_boxes.json"
    from vole_images import placements

    bx: dict[str, list] = {}
    for image, _c, _l, box in placements(test_ts):
        bx.setdefault(image, []).append(box)
    boxes.write_text(json.dumps(bx), encoding="utf-8")
    table_path = REPO / "eval" / "results" / "parity" / f"few_labels_{a.set}.json"
    table = json.loads(table_path.read_text(encoding="utf-8")) if table_path.exists() else {}
    table["split"] = {"test_recordings": test_g, "pool_recordings": len(pool_g), "test_frames": len(test_images)}
    for seed in (int(s) for s in a.seeds.split(",")):
        for n in (int(x) for x in a.n.split(",")):
            rng = np.random.default_rng(1000 * seed + n)
            chosen = [pool[i] for i in sorted(rng.choice(len(pool), size=min(n, len(pool)), replace=False))]
            key = f"N{n}_s{seed}"
            proj = base / "projects" / key
            write_project(ts, chosen + test_images, proj)
            # DeepLabCut reads the project's copies of the pictures: the same boxes under those paths
            proj_boxes = proj / "test_boxes.json"
            proj_boxes.write_text(json.dumps({str((proj / "labeled-data" / im["group"] / Path(im["image"]).name)
                                                  .resolve()): bx[im["image"]] for im in test_images}),
                                  encoding="utf-8")
            for m in a.methods.split(","):
                pred = base / f"{m}_{key}.json"
                log = base / f"{m}_{key}.log"
                t0 = time.perf_counter()
                if not (a.reuse and pred.exists()):
                    if m in ("vole_general", "vole_scratch"):
                        if m == "vole_general" and not a.general:
                            raise SystemExit("--general MODEL.pt is needed for vole_general")
                        onnx = vole_train(ts, chosen, f"{m}_{key}", a.general if m == "vole_general" else None,
                                          a.vole_steps, base / "models")
                        run([sys.executable, HERE / "vole_images.py", onnx, test_path, pred], log)
                    elif m in ("sa_finetune", "dlc_imagenet"):
                        epochs = min(300, max(50, int(np.ceil(12000 / n))))  # about 1,500 iterations of 8 where frames allow
                        run([ENVS / "dlc" / "Scripts" / "python.exe", HERE / "sa_finetune.py", "--project", proj,
                             "--train-groups", ",".join(sorted({im["group"] for im in chosen})),
                             "--test-groups", ",".join(test_g), "--epochs", epochs, "--out", pred,
                             "--work", base / "work" / f"{m}_{key}", "--boxes", proj_boxes,
                             "--init", "superanimal" if m == "sa_finetune" else "imagenet"], log)
                    elif m == "sleap":
                        run([ENVS / "sleap" / "Scripts" / "python.exe", HERE / "sleap_train_predict.py", "--project",
                             proj, "--train-groups", ",".join(sorted({im["group"] for im in chosen})),
                             "--test-groups", ",".join(test_g), "--work", base / "work" / f"{m}_{key}",
                             "--out", pred, "--epochs", 100, "--scale", 0.5, "--lr", 1e-3], log)
                    else:
                        raise SystemExit(f"unknown method {m}")
                pr = json.loads(pred.read_text(encoding="utf-8"))
                back = {_norm(str((proj / "labeled-data" / im["group"] / Path(im["image"]).name).resolve())):
                        im["image"] for im in test_images}  # DeepLabCut and SLEAP name the project's copies
                pr["images"] = {back.get(_norm(k), k): v for k, v in pr["images"].items()}
                r = score(test_ts, pr)
                table.setdefault(m, {})[key] = {"all": r["all"], "missed": r["missed_animals"],
                                                "points": {k: v.get("mean_px") for k, v in r["points"].items()},
                                                "seconds": round(time.perf_counter() - t0, 1)}
                table_path.parent.mkdir(parents=True, exist_ok=True)
                table_path.write_text(json.dumps(table, indent=1), encoding="utf-8")
                al = r["all"]
                print(f"{m:14s} {key:10s} mean {al.get('mean_px')} px  median {al.get('median_px')}  "
                      f"pck10 {al.get('pck10')}  missed {r['missed_animals']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
