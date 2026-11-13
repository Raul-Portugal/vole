"""Train one pose model and log test error against training wall-clock time.

Example:
  python -I train.py --model pretrained --labels 100 --device cpu --iters 3000 --tag B_100_cpu
Writes <scratch>/results/<tag>.json (curve + final per-point / per-video errors)
and <scratch>/ckpt/<tag>.pt. Training time excludes the periodic test evaluations.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import common as C  # noqa: E402

WEIGHTS = C.SCRATCH / "weights_dl" / "cspnext_s.pt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["scratch", "pretrained"], required=True)
    ap.add_argument("--labels", type=int, default=0, help="number of training frames; 0 = all")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--time-limit", type=float, default=0, help="stop after this many training seconds")
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    frames = C.load_labels()
    scales = C.video_scales(frames)
    train, test = C.split(frames)
    order = np.random.default_rng(0).permutation(len(train))  # nested subsets: 50 in 100 in 200 ...
    if a.labels:
        train = [train[i] for i in order[:a.labels]]
    tr_reg = C.load_regions(train, scales)
    te_reg = C.load_regions(test, scales)
    te_crops, te_M = C.make_test_set(te_reg)

    dev = torch.device(a.device)
    model = C.PoseNet().to(dev)
    note = []
    if a.model == "pretrained":
        note = C.load_pretrained_cspnext(model, WEIGHTS)
    lr = a.lr or (1e-3 if a.model == "pretrained" else 2e-3)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    warm = 100

    def lr_at(it):
        if it < warm:
            return lr * (it + 1) / warm
        return lr * 0.5 * (1 + math.cos(math.pi * (it - warm) / max(1, a.iters - warm)))

    def evaluate():
        hm = C.predict(model, te_crops, dev)
        pc, _ = C.decode(hm)
        err = C.errors(C.to_original(pc, te_M, te_reg), test)
        return err

    curve = []
    t_train = 0.0
    it = 0
    while it < a.iters:
        model.train()
        t0 = time.perf_counter()
        idx = rng.integers(0, len(tr_reg), a.bs)
        x, hm, w = C.batch_from(tr_reg, idx, rng, augment=True)
        x, hm, w = x.float().to(dev), hm.to(dev), w.to(dev)
        for g in opt.param_groups:
            g["lr"] = lr_at(it)
        out = model(x)
        loss = (((out - hm) ** 2).mean((2, 3)) * w).sum() / w.sum().clamp(min=1) * 1000
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t_train += time.perf_counter() - t0
        it += 1
        stop = a.time_limit and t_train >= a.time_limit
        if it % a.eval_every == 0 or it == a.iters or stop:
            err = evaluate()
            s = C.summarise(err, test)["all"]
            curve.append({"iter": it, "train_s": round(t_train, 1), "loss": float(loss),
                          "mean_px": s["mean"], "rmse_px": s["rmse"], "mean_pct_body": s["mean_pct_body"]})
            print(json.dumps(curve[-1]), flush=True)
        if stop:
            break

    err = evaluate()
    final = C.summarise(err, test)
    fm = final["all"]["mean"]
    t10 = next((c for c in curve if c["mean_px"] <= 1.1 * fm), curve[-1])
    res = {"args": vars(a), "n_train_frames": len(train), "n_test_frames": len(test),
           "params": C.n_params(model), "load_notes": note, "torch": torch.__version__,
           "threads": torch.get_num_threads(), "curve": curve, "final": final,
           "time_to_within_10pct_s": t10["train_s"], "iter_to_within_10pct": t10["iter"],
           "total_train_s": round(t_train, 1)}
    out = C.SCRATCH / "results"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.tag}.json").write_text(json.dumps(res, indent=1))
    ck = C.SCRATCH / "ckpt"
    ck.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ck / f"{a.tag}.pt")
    print("FINAL", a.tag, "mean", round(fm, 2), "rmse", round(final["all"]["rmse"], 2),
          "pct", round(final["all"]["mean_pct_body"], 2), "t10", t10["train_s"], "total", round(t_train, 1))


if __name__ == "__main__":
    main()
