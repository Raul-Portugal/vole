"""D3: learn a movement representation from the Bohacek lab's DeepLabCut points, without labels (PARITY.md 12).

    uv run python eval/tools/parity/motion_pretrain.py corpus            # points -> eval/out/parity/motion_corpus
    uv run --extra train python eval/tools/parity/motion_pretrain.py train --name NAME [--steps 30000]

Corpus: every DeepLabCut results file in Zenodo 11235068, 8186065 and 8188683 (CC BY 4.0), except experiment
CSI_SA (the recordings Sturman et al. 2020 scored, which judge D-bar 5) and the forced-swim videos (a side view);
the 11 body points with their likelihoods, put in the animal's frame (``vole.behaviour.embedding.egocentric``).
Frame rates: 30 per second for MBTY and the yohimbine set, 25 otherwise (read from one video per experiment).

Training: a small transformer over 64-moment windows restores hidden spans of moments (half of each window, spans
of 4-16) and hidden points (a fifth of the rest); mirrored windows (left and right exchanged) are added. The
per-moment output, ``DIM`` numbers through a narrow layer, is the representation. Two recordings in twenty are
held out for the reconstruction error. Writes ``eval/out/parity/models/<name>.onnx`` with its card.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from vole.behaviour.embedding import N_IN, POINTS, RATE_HZ, WINDOW, egocentric  # noqa: E402

DATA = REPO / "eval" / "data"
CORPUS = REPO / "eval" / "out" / "parity" / "motion_corpus"
DLC = {"nose": "nose", "headcentre": "head_midpoint", "neck": "neck", "earl": "left_ear", "earr": "right_ear",
       "bodycentre": "mouse_center", "bcl": "left_midside", "bcr": "right_midside", "hipl": "left_hip",
       "hipr": "right_hip", "tailbase": "tail_base"}
LEFT_RIGHT = [("left_ear", "right_ear"), ("left_midside", "right_midside"), ("left_hip", "right_hip")]
EXCLUDED = {"CSI_SA", "FST"}
FPS30 = {"MBTY", "Yohimbine_Roche", "Yohimbine"}
DIM = 32


def _metadata(set_dir: Path) -> dict[str, str]:
    """DeepLabCut file name -> experiment."""
    out = {}
    for name in ("METADATA.csv", "METADATA_ROCHE.csv"):
        f = set_dir / name
        if not f.exists():
            continue
        rows = list(csv.reader(io.StringIO(f.read_text(encoding="utf-8-sig")), delimiter=";"))
        head = rows[0]
        if "DLCFile" not in head:
            continue
        ie = head.index("Experiment") if "Experiment" in head else None
        for r in rows[1:]:
            if r and len(r) > head.index("DLCFile"):
                out[r[head.index("DLCFile")]] = r[ie] if ie is not None and ie < len(r) else "Yohimbine_Roche"
    return out


def corpus() -> None:
    from pseudo import read_dlc_output

    CORPUS.mkdir(parents=True, exist_ok=True)
    report = {"recordings": 0, "skipped": {}, "by_experiment": {}}
    for set_name in ("bohacek_11235068", "bohacek_8186065", "bohacek_8188683"):
        d = DATA / set_name
        meta = _metadata(d)
        with zipfile.ZipFile(d / "data.zip") as z:
            for name in sorted(n for n in z.namelist() if n.lower().endswith(".csv")):
                fname = Path(name).name
                folder = Path(name).parent.name
                exp = meta.get(fname) or folder
                if exp in EXCLUDED or folder in EXCLUDED or "FST" in folder:
                    report["skipped"][exp] = report["skipped"].get(exp, 0) + 1
                    continue
                out = CORPUS / f"{set_name}__{Path(fname).stem[:60]}.npz"
                if out.exists():
                    continue
                try:
                    pts, n = read_dlc_output(z.read(name).decode("utf-8", errors="replace"))
                except Exception as e:  # noqa: BLE001 - an unreadable file is reported and skipped
                    report["skipped"][f"unreadable {fname}"] = str(e)
                    continue
                if not all(k in pts for k in DLC):
                    report["skipped"][f"points {fname}"] = 1
                    continue
                fps = 30.0 if (exp in FPS30 or folder in FPS30 or "Yohimbine" in folder or "MBT" in folder) else 25.0
                p = np.stack([pts[k][:, :2] for k in DLC], 1)
                c = np.stack([pts[k][:, 2] for k in DLC], 1)
                _, feats, known = egocentric(p, c, np.arange(n) / fps)
                np.savez_compressed(out, feats=feats.astype(np.float16), known=known, experiment=exp, fps=fps)
                report["recordings"] += 1
                report["by_experiment"][exp] = report["by_experiment"].get(exp, 0) + 1
                if report["recordings"] % 50 == 0:
                    print(report["recordings"], flush=True)
    (CORPUS / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


def _mirror_perm() -> tuple[np.ndarray, np.ndarray]:
    """Index permutation and signs for a left-right mirror of the inputs."""
    idx = {n: i for i, n in enumerate(POINTS)}
    perm = list(range(len(POINTS)))
    for a, b in LEFT_RIGHT:
        perm[idx[a]], perm[idx[b]] = idx[b], idx[a]
    cols, signs = [], []
    for i in perm:
        cols += [2 * i, 2 * i + 1]
        signs += [1.0, -1.0]  # y across the body flips
    cols += [2 * len(POINTS), 2 * len(POINTS) + 1, 2 * len(POINTS) + 2]
    signs += [1.0, -1.0, -1.0]  # forward speed kept; sideways speed and turning flip
    return np.array(cols), np.array(signs, np.float32)


def build_model(d: int = 128, layers: int = 4, heads: int = 4):  # noqa: ANN201
    import torch
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.inp = nn.Linear(2 * N_IN, d)
            self.pos = nn.Parameter(torch.zeros(1, WINDOW, d))
            nn.init.normal_(self.pos, std=0.02)
            layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.1, batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(layer, layers)
            self.neck = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, DIM))
            self.dec = nn.Sequential(nn.Linear(DIM, d), nn.GELU(), nn.Linear(d, N_IN))

        def embed(self, x):  # noqa: ANN001, ANN202
            return self.neck(self.enc(self.inp(x) + self.pos[:, : x.shape[1]]))

        def forward(self, x):  # noqa: ANN001, ANN202
            return self.dec(self.embed(x))

    class Export(nn.Module):
        def __init__(self, net: nn.Module) -> None:
            super().__init__()
            self.net = net

        def forward(self, x):  # noqa: ANN001, ANN202
            return self.net.embed(x)

    return Net(), Export


def train(name: str, steps: int, batch: int, lr: float, seed: int) -> None:
    import torch

    files = sorted(CORPUS.glob("*.npz"))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(files))
    held = {files[i] for i in order[: max(2, len(files) // 10)]}
    data, held_data = [], []
    for f in files:
        z = np.load(f)
        feats, known = z["feats"].astype(np.float32), z["known"]
        good = known[:, : 2 * len(POINTS)].mean(1) >= 0.8
        if good.sum() < WINDOW:
            continue
        (held_data if f in held else data).append((feats, known, np.flatnonzero(good[: len(good) - WINDOW])))
    print(f"{len(data)} recordings to train, {len(held_data)} held out; "
          f"{sum(len(d[0]) for d in data) / RATE_HZ / 3600:.1f} h", flush=True)
    cols, signs = _mirror_perm()
    # scale per input so speeds and turning weigh like the points
    allf = np.concatenate([d[0][::25] for d in data])
    allk = np.concatenate([d[1][::25] for d in data])
    sd = np.array([allf[allk[:, j], j].std() if allk[:, j].any() else 1.0 for j in range(N_IN)], np.float32)
    sd = np.maximum(sd, 1e-3)

    def sample(pool: list, n: int, r: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        x = np.zeros((n, WINDOW, N_IN), np.float32)
        k = np.zeros((n, WINDOW, N_IN), bool)
        for b in range(n):
            feats, known, starts = pool[r.integers(len(pool))]
            s0 = int(starts[r.integers(len(starts))])
            x[b], k[b] = feats[s0:s0 + WINDOW], known[s0:s0 + WINDOW]
            if r.random() < 0.5:
                x[b] = x[b][:, cols] * signs
                k[b] = k[b][:, cols]
        return x / sd, k

    def mask(k: np.ndarray, r: np.random.Generator) -> np.ndarray:
        """True where hidden from the network."""
        n = len(k)
        hide = np.zeros(k.shape, bool)
        for b in range(n):
            t = 0
            while hide[b, :, 0].mean() < 0.5:
                span = int(r.integers(4, 17))
                t = int(r.integers(0, WINDOW))
                hide[b, t:t + span] = True
            pts = r.random((WINDOW, len(POINTS))) < 0.2
            hide[b, :, : 2 * len(POINTS)] |= np.repeat(pts, 2, 1)
        return hide

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    net, export_cls = build_model()
    net = net.to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    t0 = time.perf_counter()

    def loss_of(x: np.ndarray, k: np.ndarray, hide: np.ndarray) -> torch.Tensor:
        seen = k & ~hide
        inp = np.concatenate([np.where(seen, x, 0.0), seen.astype(np.float32)], -1)
        xt = torch.from_numpy(inp).to(dev)
        target = torch.from_numpy(x).to(dev)
        w_hidden = torch.from_numpy((hide & k).astype(np.float32)).to(dev)
        w_seen = torch.from_numpy(seen.astype(np.float32)).to(dev) * 0.1
        err = (net(xt) - target) ** 2
        w = w_hidden + w_seen
        return (err * w).sum() / w.sum().clamp(min=1)

    log = []
    for step in range(steps):
        net.train()
        x, k = sample(data, batch, rng)
        loss = loss_of(x, k, mask(k, rng))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 1000 == 0 or step == steps - 1:
            net.eval()
            hr = np.random.default_rng(123)
            with torch.no_grad():
                hx, hk = sample(held_data, 512, hr)
                hl = float(loss_of(hx, hk, mask(hk, hr)))
            log.append({"step": step, "loss": round(float(loss), 4), "held_out_loss": round(hl, 4)})
            print(f"step {step} loss {float(loss):.4f} held-out {hl:.4f} {time.perf_counter() - t0:.0f} s", flush=True)
    net.eval().cpu()
    out = REPO / "eval" / "out" / "parity" / "models"
    out.mkdir(parents=True, exist_ok=True)

    class Scaled(torch.nn.Module):  # the input scaling inside the exported model
        def __init__(self) -> None:
            super().__init__()
            self.inner = export_cls(net)
            self.register_buffer("sd", torch.from_numpy(np.concatenate([sd, np.ones(N_IN, np.float32)])))

        def forward(self, x):  # noqa: ANN001, ANN202
            return self.inner(x / self.sd)

    model = Scaled().eval()
    dummy = torch.zeros(2, WINDOW, 2 * N_IN)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(model, dummy, str(out / f"{name}.onnx"), input_names=["x"], output_names=["embedding"],
                          dynamic_axes={"x": {0: "n"}, "embedding": {0: "n"}}, opset_version=17, dynamo=False)
    torch.save({"state_dict": net.state_dict(), "sd": sd}, out / f"{name}.pt")
    exps: dict[str, int] = {}
    for f in files:
        e = str(np.load(f)["experiment"])
        exps[e] = exps.get(e, 0) + 1
    card = {"format": "vole-motion-model", "version": 1, "dim": DIM, "points": list(POINTS), "rate_hz": RATE_HZ,
            "window": WINDOW, "inputs": N_IN,
            "trained": {"recordings": len(data), "held_out_recordings": len(held_data), "experiments": exps,
                        "excluded_experiments": sorted(EXCLUDED), "steps": steps, "batch": batch, "lr": lr,
                        "seconds": round(time.perf_counter() - t0, 1), "log": log},
            "data": "the Bohacek lab's DeepLabCut points, Zenodo 11235068, 8186065, 8188683 (CC BY 4.0)",
            "method": "masked movement modelling (BehaveMAE's idea, Stoffl et al. 2024, from the paper)"}
    (out / f"{name}.json").write_text(json.dumps(card, indent=1), encoding="utf-8")
    print("written", out / f"{name}.onnx")


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("corpus")
    t = sub.add_parser("train")
    t.add_argument("--name", required=True)
    t.add_argument("--steps", type=int, default=30000)
    t.add_argument("--batch", type=int, default=256)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "corpus":
        corpus()
    else:
        train(a.name, a.steps, a.batch, a.lr, a.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
