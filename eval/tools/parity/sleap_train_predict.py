"""Train SLEAP's PyTorch engine (sleap-nn) on a DeepLabCut project's labels and predict held-out labelled images.

Run with eval/envs/sleap/Scripts/python.exe. Never writes under the project folder; everything goes in --work.
Output JSON: {"tool","version","keypoints","images":{abs_path:[{"score","points":[[x,y,conf],..]}]}}
"""
import argparse
import glob
import json
import random
import subprocess
import sys
import time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--train-groups", required=True)
    ap.add_argument("--test-groups", required=True)
    ap.add_argument("--max-train-frames", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--work", required=True)
    ap.add_argument("--model", choices=["single", "topdown"], default="single")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--steps-per-epoch", type=int, default=None, help="default: sleap-nn's own (>=200)")
    ap.add_argument("--patience", type=int, default=10, help="early stopping patience, epochs (0 = off)")
    ap.add_argument("--scale", type=float, default=1.0, help="input scale (0.5 saves memory)")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--progress", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import numpy as np
    import sleap_io as sio
    import sleap_nn
    from sleap_nn.train import train

    proj = Path(a.project).resolve()
    work = Path(a.work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    random.seed(a.seed)

    def load_group(g):
        csvs = glob.glob(str(proj / "labeled-data" / g / "CollectedData_*.csv"))
        if not csvs:
            raise SystemExit(f"no CollectedData csv for group {g}")
        lab = sio.load_file(csvs[0])
        return lab

    def frame_path(lab, lf):
        fn = lab.videos[0].filename
        fn = fn[lf.frame_idx] if isinstance(fn, list) else fn
        p = Path(fn)
        return str(p if p.is_absolute() else (Path.cwd() / p).resolve())

    train_groups = [g for g in a.train_groups.split(",") if g]
    test_groups = [g for g in a.test_groups.split(",") if g]
    labs = {g: load_group(g) for g in train_groups}
    keypoints = None
    # choose frames
    pool = [(g, i) for g, lab in labs.items() for i in range(len(lab.labeled_frames))]
    if a.max_train_frames and a.max_train_frames < len(pool):
        pool = random.sample(pool, a.max_train_frames)
    keep = {}
    for g, i in pool:
        keep.setdefault(g, set()).add(i)
    train_slps = []
    n_train = 0
    for g, lab in labs.items():
        idx = sorted(keep.get(g, []))
        if not idx:
            continue
        sub = sio.Labels(labeled_frames=[lab.labeled_frames[i] for i in idx], videos=lab.videos,
                         skeletons=lab.skeletons)
        p = work / f"train_{g}.slp"
        sio.save_slp(sub, str(p))
        train_slps.append(str(p))
        n_train += len(idx)
        keypoints = list(lab.skeleton.node_names)
    print(f"train frames {n_train} from {len(train_slps)} groups; keypoints {keypoints}", flush=True)

    # per-group first-image shape is not enough (sizes vary inside a group): read every image header
    import cv2
    mh = mw = 0
    for lab in labs.values():
        for lf in lab.labeled_frames:
            h, w = cv2.imread(frame_path(lab, lf), cv2.IMREAD_UNCHANGED).shape[:2]
            mh, mw = max(mh, h), max(mw, w)
    mh, mw = (mh + 31) // 32 * 32, (mw + 31) // 32 * 32
    print(f"max image size {mh}x{mw}", flush=True)
    base = dict(train_labels_path=train_slps, validation_fraction=0.1, batch_size=a.batch_size,
                max_epochs=a.epochs, seed=a.seed, trainer_accelerator="gpu", save_ckpt=True,
                ckpt_dir=str(work / "models"), learning_rate=a.lr, enable_progress_bar=a.progress,
                early_stopping=a.patience > 0, early_stopping_patience=max(a.patience, 1),
                ensure_rgb=True, num_workers=0, scale=a.scale, max_height=mh, max_width=mw)
    if a.steps_per_epoch:
        base["train_steps_per_epoch"] = a.steps_per_epoch
        base["min_train_steps_per_epoch"] = a.steps_per_epoch
    t0 = time.time()
    model_dirs = []
    if a.model == "single":
        train(run_name="single", backbone_config="unet_medium_rf", head_configs="single_instance", **base)
        model_dirs.append(work / "models" / "single")
    else:
        train(run_name="centroid", backbone_config="unet_medium_rf", head_configs="centroid", **base)
        train(run_name="instance", backbone_config="unet_medium_rf", head_configs="centered_instance", **base)
        model_dirs += [work / "models" / "centroid", work / "models" / "instance"]
    train_time = time.time() - t0
    print(f"training time {train_time:.1f}s", flush=True)

    images = {}
    for g in test_groups:
        lab = load_group(g)
        paths = {lf.frame_idx: frame_path(lab, lf) for lf in lab.labeled_frames}
        # prediction input: labels with the labelled instances removed would also do; the model never sees them
        inp = work / f"test_{g}.slp"
        sio.save_slp(lab, str(inp))
        outp = work / f"pred_{g}.slp"
        cmd = [sys.executable, "-m", "sleap_nn.cli", "predict", "-i", str(inp), "-o", str(outp),
               "--batch_size", "8"]
        for m in model_dirs:
            cmd += ["--model_paths", str(m)]
        if a.model == "single":
            cmd += ["--max_instances", "1"]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode:
            print(r.stdout[-2000:], r.stderr[-3000:])
            raise SystemExit("predict failed")
        pred = sio.load_slp(str(outp))
        for lf in pred.labeled_frames:
            if lf.frame_idx not in paths:
                continue
            insts = []
            for inst in lf.instances:
                if hasattr(inst, "is_predicted") and not inst.is_predicted:
                    continue
                pts = inst.numpy(scores=True)  # (nodes, 3): x, y, score
                names = list(inst.skeleton.node_names)
                order = [names.index(k) for k in keypoints]
                insts.append({"score": float(getattr(inst, "score", None) or np.nanmean(pts[:, 2])),
                              "points": [[float(pts[j, 0]), float(pts[j, 1]), float(pts[j, 2])] for j in order]})
            images[paths[lf.frame_idx]] = sorted(insts, key=lambda d: -d["score"])
    out = {"tool": "sleap-nn", "version": sleap_nn.__version__, "sleap_io": sio.__version__,
           "model": a.model, "keypoints": keypoints, "train_frames": n_train, "train_time_s": train_time,
           "images": images}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.out, "w"))

    # quick report against the CSV labels
    errs = {k: [] for k in keypoints}
    for g in test_groups:
        lab = load_group(g)
        for lf in lab.labeled_frames:
            p = frame_path(lab, lf)
            if p not in images or not images[p]:
                continue
            names = list(lab.skeleton.node_names)
            gt = lf.instances[0].numpy()
            pr = np.array(images[p][0]["points"])
            for k in keypoints:
                e = np.linalg.norm(gt[names.index(k)] - pr[keypoints.index(k), :2])
                if np.isfinite(e):
                    errs[k].append(e)
    for k in keypoints:
        print(f"{k}: mean error {np.mean(errs[k]):.2f} px (n={len(errs[k])})")
    print(f"images predicted {len(images)}; train time {train_time:.1f}s")


if __name__ == "__main__":
    main()
