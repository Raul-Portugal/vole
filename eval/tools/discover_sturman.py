"""Do patterns found without labels match what people see? Sturman et al. (2020)'s open field.

    uv run python eval/tools/discover_sturman.py [--source b1|pose] [--patterns 20]

20 open-field videos (Vole's tracks from eval/out/sturman_oft_<source>), the raters' majority labels
(GPL-3.0, evaluation only). For each labelled behaviour: the pattern (or the best few patterns together)
that covers it best, as precision and recall of moments; and the normalised mutual information between the
patterns and the labels (supported rearing, unsupported rearing, grooming, none).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from behaviour_sturman import arena_for, load_labels, read_dlc  # noqa: E402
from sturman_dlc import DLC  # noqa: E402

from vole.behaviour.bouts import flags_from_bouts  # noqa: E402
from vole.behaviour.discover import DiscoverSettings, discover_patterns, pattern_table  # noqa: E402
from vole.tracks import load_tracks  # noqa: E402

BEHAVIOURS = ["Supported", "Unsupported", "Grooming"]


def nmi(a: np.ndarray, b: np.ndarray) -> float:
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    joint = np.zeros((ai.max() + 1, bi.max() + 1))
    np.add.at(joint, (ai, bi), 1)
    p = joint / joint.sum()
    pa, pb = p.sum(axis=1), p.sum(axis=0)
    nz = p > 0
    mi = float((p[nz] * np.log(p[nz] / np.outer(pa, pb)[nz])).sum())
    ha = -float((pa[pa > 0] * np.log(pa[pa > 0])).sum())
    hb = -float((pb[pb > 0] * np.log(pb[pb > 0])).sum())
    return mi / np.sqrt(ha * hb) if ha > 0 and hb > 0 else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=("b1", "pose"), default="b1")
    ap.add_argument("--patterns", type=int, default=20)
    args = ap.parse_args()
    labels = load_labels("oft")
    subjects = {}
    for vid in sorted(labels):
        tr = load_tracks(Path(f"eval/out/sturman_oft_{args.source}") / f"{vid}.vole-tracks.nc")
        subjects[vid] = (tr, arena_for("oft", read_dlc(DLC / "OFT" / f"{vid}.csv")))
    res = discover_patterns(subjects, DiscoverSettings(n_patterns=args.patterns))
    pats, truth = [], []
    for vid in res.subjects:
        lab = labels[vid]
        t = res.times[vid]
        t0, t1 = lab["span"]
        inside = (t >= t0) & (t < t1)
        votes = {b: sum(flags_from_bouts(t, r.get(b, [])).astype(int) for r in lab["raters"].values()) >= 2
                 for b in BEHAVIOURS}
        y = np.full(len(t), "none", dtype=object)
        for b in BEHAVIOURS:
            y[votes[b]] = b
        pats.append(res.labels[vid][inside])
        truth.append(y[inside])
    p, y = np.concatenate(pats), np.concatenate(truth)
    out: dict = {"source": args.source, "patterns": args.patterns, "moments": int(len(p)),
                 "nmi": round(nmi(p, y.astype(str)), 3), "stability": res.stability, "behaviours": {}}
    for b in BEHAVIOURS:
        is_b = y == b
        rows = []
        for j in range(res.n_patterns):
            in_j = p == j
            if in_j.any():
                rows.append((float((is_b & in_j).sum() / in_j.sum()), float((is_b & in_j).sum() / max(is_b.sum(), 1)), j))
        rows.sort(reverse=True)
        best = max(rows, key=lambda r: 2 * r[0] * r[1] / (r[0] + r[1]) if r[0] + r[1] else 0)
        # patterns where the behaviour is at least half the time, together
        rich = [j for prec, _rec, j in rows if prec >= 0.5]
        together = np.isin(p, rich)
        out["behaviours"][b] = {
            "share_of_moments": round(float(is_b.mean()), 4),
            "best_pattern": {"pattern": best[2] + 1, "precision": round(best[0], 3), "recall": round(best[1], 3)},
            "patterns_mostly_this": [j + 1 for j in rich],
            "those_together": {"precision": round(float((is_b & together).sum() / max(together.sum(), 1)), 3),
                               "recall": round(float((is_b & together).sum() / max(is_b.sum(), 1)), 3)}}
        print(b, out["behaviours"][b], flush=True)
    out["pattern_table"] = pattern_table(res)
    print("NMI", out["nmi"], "stability", {k: v for k, v in res.stability.items() if k != "stable"})
    dest = Path("eval/results/discover")
    dest.mkdir(parents=True, exist_ok=True)
    (dest / f"sturman_oft_{args.source}_k{args.patterns}.json").write_text(json.dumps(out, indent=1, default=float),
                                                                          encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
