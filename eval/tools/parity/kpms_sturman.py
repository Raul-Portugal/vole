"""D1: keypoint-MoSeq's syllables on Sturman's open field, judged as Vole's discovery is (docs/PARITY.md).

    uv run python eval/tools/parity/kpms_sturman.py fit [--seeds 5 --ar-iters 50 --full-iters 100]
    uv run python eval/tools/parity/kpms_sturman.py score [--dir eval/out/parity/kpms_sturman]

``fit`` runs keypoint-MoSeq 0.8.7 (evaluation environment ``eval/envs/kpms``, CPU: no GPU JAX on Windows) on the
Bohacek lab's DeepLabCut points of Sturman et al.'s 20 open-field videos (11 body points, tail centre and tip left
out as its documentation advises), 25 frames/s, stickiness chosen for a median syllable of 0.4 s.

``score`` puts the syllables on the grid ``discover_sturman.py`` uses (10 per second inside the raters' span,
nearest frame by Vole's timestamps of the same videos) and reports the normalised mutual information with the
raters' majority labels (supported rearing, unsupported rearing, grooming, none), agreement between fits (adjusted
Rand index), syllables used, and median syllable duration, beside Vole's recorded discovery result.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "eval" / "tools"))

BODY = "nose,headcentre,neck,earl,earr,bodycentre,bcl,bcr,hipl,hipr,tailbase"
OUT = REPO / "eval" / "out" / "parity" / "kpms_sturman"


def ari(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.special import comb

    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    m = np.zeros((ai.max() + 1, bi.max() + 1))
    np.add.at(m, (ai, bi), 1)
    s = comb(m, 2).sum()
    sa, sb, n = comb(m.sum(1), 2).sum(), comb(m.sum(0), 2).sum(), comb(len(a), 2)
    exp = sa * sb / n
    return float((s - exp) / (0.5 * (sa + sb) - exp))


def fit(a: argparse.Namespace) -> None:
    py = REPO / "eval" / "envs" / "kpms" / "Scripts" / "python.exe"
    csvs = sorted((REPO / "eval" / "data" / "sturman_dlc" / "OFT").glob("*.csv"))
    cmd = [str(py), str(HERE / "kpms_fit.py"), "--input", *map(str, csvs), "--bodyparts", BODY, "--anterior",
           "nose,headcentre", "--posterior", "tailbase", "--fps", "25", "--kappa", str(a.kappa),
           *(["--ar-kappa", str(a.ar_kappa)] if a.ar_kappa else []),
           "--jitter", "1e-2", "--parallel-message-passing", "off",
           "--seeds", str(a.seeds), "--ar-iters", str(a.ar_iters), "--full-iters", str(a.full_iters),
           "--out", str(a.dir)]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def score(a: argparse.Namespace) -> None:
    from behaviour_sturman import load_labels
    from discover_sturman import BEHAVIOURS, nmi
    from sklearn.metrics import adjusted_mutual_info_score
    from syllables_sturman import frame_rows

    from vole.behaviour.bouts import flags_from_bouts

    d = Path(a.dir)
    summary = json.loads((d / "summary.json").read_text(encoding="utf-8"))
    labels = load_labels("oft")
    seeds = sorted({p.stem.split("__")[1] for p in d.glob("*__seed*.csv")}) or ["best"]
    per_seed: dict[str, list[np.ndarray]] = {s: [] for s in seeds}
    truth = []
    for vid in sorted(labels):
        tr, rows = frame_rows(vid)
        t_frames = tr.time_s
        t0, t1 = labels[vid]["span"]
        grid = np.arange(np.ceil(t0 * 10) / 10, t1, 0.1)
        idx = np.clip(np.searchsorted(t_frames, grid), 0, len(t_frames) - 1)
        lab = labels[vid]
        votes = {b: sum(flags_from_bouts(grid, r.get(b, [])).astype(int) for r in lab["raters"].values()) >= 2
                 for b in BEHAVIOURS}
        y = np.full(len(grid), "none", dtype=object)
        for b in BEHAVIOURS:
            y[votes[b]] = b
        for s in seeds:
            f = d / (f"{vid}.csv" if s == "best" else f"{vid}__{s}.csv")
            z = np.loadtxt(f, delimiter=",", skiprows=1, dtype=int)[:, 1]
            if len(z) != len(t_frames):  # keypoint-MoSeq's rows are DeepLabCut's rows: to video frames
                z = np.where((rows >= 0) & (rows < len(z)), z[np.clip(rows, 0, len(z) - 1)], -1)
            per_seed[s].append(z[idx])
        truth.append(y)
    y = np.concatenate(truth).astype(str)
    out = {"tool": summary.get("tool", "keypoint-moseq"), "settings": {k: summary.get(k) for k in
                                                  ("version", "kappa", "ar_kappa", "latent_dim", "ar_iters", "full_iters", "seeds",
                                                   "best_model", "median_duration_s", "n_syllables_above_0.5pct",
                                                   "fitting_time_s", "jax_backend")},
           "moments": int(len(y)), "nmi_by_fit": {}, "ari_between_fits": None}
    zs = {s: np.concatenate(v) for s, v in per_seed.items()}
    for s, z in zs.items():
        ok = z >= 0
        out["nmi_by_fit"][s] = round(nmi(z[ok].astype(str), y[ok]), 3)
        out.setdefault("ami_by_fit", {})[s] = round(float(adjusted_mutual_info_score(y[ok], z[ok].astype(str))), 3)
        out.setdefault("patterns_by_fit", {})[s] = int(len(np.unique(z[ok])))
    if len(zs) > 1:
        pairs = [ari(zs[p][(zs[p] >= 0) & (zs[q] >= 0)], zs[q][(zs[p] >= 0) & (zs[q] >= 0)])
                 for p, q in combinations(zs, 2)]
        out["ari_between_fits"] = {"mean": round(float(np.mean(pairs)), 3), "min": round(float(np.min(pairs)), 3),
                                   "max": round(float(np.max(pairs)), 3)}
    vole = REPO / "eval" / "results" / "discover" / "sturman_oft_pose_k20.json"
    if vole.exists():
        v = json.loads(vole.read_text(encoding="utf-8"))
        out["vole_discovery_recorded"] = {"nmi": v.get("nmi"), "stability": {k: v["stability"].get(k) for k in
                                                                            ("agreement_between_runs_ari_mean", "agreement_with_best_ari", "n_stable", "runs")
                                                                            if k in v.get("stability", {})}}
    dest = REPO / "eval" / "results" / "parity"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("fit", "score"))
    ap.add_argument("--dir", default=str(OUT))
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--ar-iters", type=int, default=50)
    ap.add_argument("--full-iters", type=int, default=100)
    ap.add_argument("--ar-kappa", type=float, default=None, help="AR-HMM stage's kappa (default 100x --kappa)")
    ap.add_argument("--out", default="kpms_sturman.json", help="file name of the score in eval/results/parity/")
    ap.add_argument("--kappa", type=float, default=2.32e6,
                    help="stickiness; 2.32e6 is what keypoint-MoSeq's kappa scan (1e4-1e7, 15 AR iterations) chose for "
                         "a 0.4 s median on these data (session 24)")
    a = ap.parse_args()
    fit(a) if a.what == "fit" else score(a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
