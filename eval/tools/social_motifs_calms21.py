"""Social motifs on CalMS21 (docs/PARITY.md section 12): do patterns of the pair line up with an expert's labels?

    uv run python eval/tools/social_motifs_calms21.py [--split test] [--patterns 20] [--runs 3]

CalMS21 task 1 (Sun et al. 2021, CC BY 4.0): a black resident and a white intruder, the dataset's own 7-point
pose, one expert's frame labels of the resident's attack, investigation, mount and other. No labels are used to
find the patterns. Three ways, each fitted on the same videos:

* ``resident``: Vole's present discovery on the resident alone (its own posture and movement);
* ``resident+pair``: the resident with its features towards the intruder (``:other``) added;
* ``pair``: the pair as one subject, features symmetrised so the names do not matter
  (``vole.behaviour.discover.pair_features``).

Scored on 10-per-second moments: normalised and adjusted mutual information with the expert's four labels; for
each labelled behaviour, the best single pattern's F1 and the best union of patterns' F1 (patterns assigned to the
behaviour they are mostly in; fitted labels, so an upper bound); agreement between fits; and false alarms: random
halves of the videos compared with the group test (40 splits, about 2 expected below 0.05).
Writes ``eval/results/calms21/social_motifs.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from calms21 import NPZ, tracks_from  # noqa: E402

from vole.behaviour.discover import FEATURES, DiscoverSettings, compare_groups, discover_patterns  # noqa: E402

LABELS = ["attack", "investigation", "mount", "other"]
PAIR_TIER = ("pair_distance:other", "nose_to_nose:other", "nose_to_body:other", "nose_to_tail:other",
             "facing:other", "relative_heading:other", "closing_speed:other", "other_speed:other",
             "other_nose_to_tail:other")


def nmi(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    from sklearn.metrics import adjusted_mutual_info_score, normalized_mutual_info_score

    return float(normalized_mutual_info_score(b, a)), float(adjusted_mutual_info_score(b, a))


def f1(pred: np.ndarray, truth: np.ndarray) -> float:
    tp = float((pred & truth).sum())
    return 2 * tp / max(float(pred.sum() + truth.sum()), 1.0)


def score(res, ann: dict[str, np.ndarray], fps: float = 30.0) -> dict:  # noqa: ANN001
    z, y = [], []
    for k in res.subjects:
        idx = np.clip(np.round(res.times[k] * fps).astype(int), 0, len(ann[k]) - 1)
        z.append(res.labels[k])
        y.append(ann[k][idx])
    z, y = np.concatenate(z), np.concatenate(y)
    out = {"moments": int(len(z))}
    out["nmi"], out["ami"] = (round(v, 4) for v in nmi(z, y))
    per = {}
    for b, name in enumerate(LABELS[:3]):
        truth = y == b
        best = max((f1(z == j, truth), j) for j in range(res.n_patterns))
        # patterns mostly in this behaviour, joined
        mostly = [j for j in range(res.n_patterns) if (z == j).any() and np.bincount(y[z == j], minlength=4).argmax() == b]
        union = f1(np.isin(z, mostly), truth) if mostly else 0.0
        per[name] = {"share": round(float(truth.mean()), 4), "best_pattern_f1": round(best[0], 3),
                     "patterns_mostly_this": len(mostly), "union_f1": round(union, 3)}
    out["behaviours"] = per
    out["stability_ari"] = res.stability.get("agreement_between_runs_ari_mean")
    out["patterns_used"] = int(len(np.unique(z)))
    return out


def false_alarms(res, trials: int = 40) -> int:  # noqa: ANN001
    rng = np.random.default_rng(0)
    subs = list(res.subjects)
    fp = 0
    for _ in range(trials):
        perm = rng.permutation(subs)
        g = {k: ("A" if i < len(subs) // 2 else "B") for i, k in enumerate(perm)}
        fp += compare_groups(res, g, permutations=200, seed=int(rng.integers(1 << 30)))["overall"]["p"] < 0.05
    return int(fp)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--patterns", type=int, default=20)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--ways", default="resident,resident+pair,pair")
    a = ap.parse_args()
    files = sorted(NPZ.glob(f"{a.split}__*.npz"))
    data = {f.stem.split("__")[1]: tracks_from(f) for f in files}
    ann = {k: v[1] for k, v in data.items()}
    out: dict = {"split": a.split, "videos": len(data), "patterns": a.patterns, "runs": a.runs, "ways": {}}
    dest = Path("eval/results/calms21/social_motifs.json")
    for way in a.ways.split(","):
        t0 = time.monotonic()
        if way == "pair":
            st = DiscoverSettings(n_patterns=a.patterns, n_runs=a.runs, pairs=True)
            subjects = {k: (tr, None) for k, (tr, _) in data.items()}
        else:
            feats = FEATURES + (PAIR_TIER if way == "resident+pair" else ())
            st = DiscoverSettings(n_patterns=a.patterns, n_runs=a.runs, features=feats)
            subjects = {k: (tr, None, 0) for k, (tr, _) in data.items()}
        res = discover_patterns(subjects, st)
        r = score(res, ann)
        r["features"] = list(res.features)
        r["false_alarms_of_40"] = false_alarms(res)
        r["minutes"] = round((time.monotonic() - t0) / 60, 1)
        out["ways"][way] = r
        print(way, json.dumps(r), flush=True)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
