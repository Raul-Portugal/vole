"""How sure the differences between the tools are, and how far the people agree pair by pair.

    uv run python eval/tools/bh_compare/differences.py     # -> eval/results/bh_compare/differences.json

Run after ``score.py`` for every tool. Differences are Vole minus the other tool with the same tidying, and their 95%
range when the videos are drawn again with replacement (5,000 times, the same draw for both tools): kappa per video (mean
over the three people) on Sturman's videos, the average F1 over the videos drawn, joined, on CalMS21. The range covers the
choice of videos only, not another lab, other people or another training run. With five plus-maze videos it is rough.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from score import f1_of  # noqa: E402

from vole.behaviour.bouts import clip_bouts, flags_from_bouts, moment_kappa  # noqa: E402

DRAWS = 5000
PAIRS = [("vole", "jabs"), ("vole", "simba_bp8"), ("vole_noarena", "jabs")]


def with_range(a: np.ndarray, b: np.ndarray, rng: np.random.Generator) -> dict:
    d = a - b
    d = d[np.isfinite(d)]
    m = d[rng.integers(0, len(d), (DRAWS, len(d)))].mean(axis=1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    return {"difference": round(float(d.mean()), 3), "low": round(float(lo), 3), "high": round(float(hi), 3),
            "videos": len(d), "first_better_in": int((d > 0).sum())}


def main() -> int:
    rng = np.random.default_rng(0)
    out: dict = {"people_pairs": {}, "left_out": {}, "split_16": {}, "calms21": {}}
    for test in ("oft", "epm"):
        labs = common.labels(test)
        for b in dict.fromkeys([*common.TARGETS[test], *(x for _, to, x in common.TRANSFER if to == test)]):
            pairs: dict = {}
            tools: dict = {t: [] for t in {x for p in PAIRS for x in p}}
            for vid, lab in labs.items():
                t0, t1 = lab["span"]
                grid = np.arange(t0, t1, 1 / 30)  # as behaviour_sturman.agreement_table judges
                people = {n: flags_from_bouts(grid, clip_bouts(r.get(b, []), t0, t1)) for n, r in lab["raters"].items()}
                names = sorted(people)
                for i, p in enumerate(names):
                    for q in names[i + 1:]:
                        pairs.setdefault(f"{p}|{q}", []).append(moment_kappa(people[p], people[q]))
                with np.load(common.INPUTS / f"sturman_{test}_{vid}.npz") as z:
                    time_s = z["time_s"]
                for t in tools if b in common.TARGETS[test] else ():
                    with np.load(common.OUT / "tidied" / t / f"lovo_{test}" / f"{vid}.npz") as z:
                        rows = z[b.replace(" ", "_")]
                    f = flags_from_bouts(grid, clip_bouts(common.bouts_from_rows(time_s, rows), t0, t1))
                    tools[t].append(float(np.nanmean([moment_kappa(x, f) for x in people.values()])))
            means = [float(np.nanmean(v)) for v in pairs.values()]
            out["people_pairs"][f"{test}|{b}"] = {"mean": round(float(np.mean(means)), 3), "min": round(min(means), 3),
                                                  "max": round(max(means), 3), "pairs": len(means)}
            for p, q in PAIRS if b in common.TARGETS[test] else ():
                out["left_out"].setdefault(f"{p}-{q}", {})[f"{test}|{b}"] = with_range(np.array(tools[p]), np.array(tools[q]), rng)
    scored = {t: json.loads((common.RESULTS / f"{t}.json").read_text(encoding="utf-8"))
              for t in ("vole", "jabs", "simba", "jabs_corners")}
    for t in ("jabs_corners", "jabs"):
        out["split_16"][f"vole-{t}"] = {}
        for b in common.TARGETS["oft"]:
            x, y = (scored[k]["curve_oft_tidied"]["summary"][b]["16"]["videos"] for k in ("vole", t))
            out["split_16"][f"vole-{t}"][b] = with_range(np.array([x[v] for v in x]), np.array([y[v] for v in x]), rng)
    counts = {t: {b: scored[t]["calms21_tidied"]["frames_right_wrong_missed"][b] for b in common.CALMS_BEHAVIOURS}
              for t in ("vole", "jabs", "simba")}
    vids = sorted(counts["vole"]["attack"])
    draw = rng.integers(0, len(vids), (DRAWS, len(vids)))
    f1 = {t: np.mean([f1_of(np.array([c[v] for v in vids])[draw].sum(axis=1)) for c in per.values()], axis=0)
          for t, per in counts.items()}
    for t in ("jabs", "simba"):
        lo, hi = np.percentile(f1["vole"] - f1[t], [2.5, 97.5])
        whole = scored["vole"]["calms21_tidied"]["macro_frame_f1"] - scored[t]["calms21_tidied"]["macro_frame_f1"]
        out["calms21"][f"vole-{t}"] = {"difference": round(whole, 3), "low": round(float(lo), 3), "high": round(float(hi), 3)}
    out["calms21"]["minus_low"] = -out["calms21"]["vole-jabs"]["low"]  # for the report's words, which write the minus sign
    out["calms21"]["videos_with"] = {b: sum(1 for c in counts["vole"][b].values() if c[0] + c[2]) for b in common.CALMS_BEHAVIOURS}
    (common.RESULTS / "differences.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
