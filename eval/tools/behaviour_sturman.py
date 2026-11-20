"""Behaviour detection against Sturman et al. (2020)'s three raters (open field and plus maze).

    uv run python eval/tools/behaviour_sturman.py explore --test oft|epm [--tracks DIR]
    uv run python eval/tools/behaviour_sturman.py rules --test oft|epm [--tracks DIR] [--out FILE]

Videos: eval/data/sturman (Zenodo 3608658, CC BY 4.0). Rater labels: eval/data/sturman_labels
(DLCAnalyzer repository, GPL-3.0: evaluation only, never copied into the product or used to train
a shipped model). Arena from DeepLabCut's arena points, as `eval/tools/sturman_dlc.py`; Vole's own
tracks from that tool's output folder (run it first).

Open field: 20 videos, raters Furkan, Jin, Oliver: Supported and Unsupported rearing, Grooming,
Jumping. Plus maze: 5 videos, raters Jin, Oliver, Sian: Head Dip, Protected and Unprotected
Stretch, Rearing, Grooming. Each rater's stretch runs from the first start mark to the last end
mark; the stretch compared is the part all raters covered.

The software is judged like a fourth rater: its agreement with each rater, beside each rater's
agreement with the other raters (the human range).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sturman_dlc import DLC, arena_for, read_dlc  # noqa: E402

from vole.agreement import icc, pearson_r  # noqa: E402
from vole.behaviour.bouts import clip_bouts, flags_from_bouts, match_bouts, moment_kappa  # noqa: E402
from vole.behaviour.features import frame_features  # noqa: E402
from vole.tracks import load_tracks  # noqa: E402

LABELS = {"oft": Path("eval/data/sturman_labels/AllLabDataOFT_final.csv"),
          "epm": Path("eval/data/sturman_labels/AllEPMLables.csv")}
BEHAVIOURS = {"oft": ["Supported", "Unsupported", "Grooming", "Jumping"],
              "epm": ["Head Dip", "Protected Stretch", "Unprotected Stretch", "Rearing", "Grooming"]}
MARKS = {"Start/End", "StartEnd", "Start_End"}
END_OF_VIDEO = 600.0


def load_labels(test: str) -> dict[str, dict]:
    """{video: {"span": (t0, t1), "raters": {name: {behaviour: [(a, b), ...]}}}}"""
    raw: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    marks: dict = defaultdict(lambda: defaultdict(list))
    with LABELS[test].open() as f:
        for r in csv.DictReader(f, delimiter=";"):
            try:
                a, b = float(r["from"]), float(r["to"])
            except ValueError:
                continue
            if r["type"] in MARKS:
                marks[r["ID"]][r["Experimenter"]].append((a, b))
            else:
                raw[r["ID"]][r["Experimenter"]][r["type"]].append((a, b))
    out = {}
    for vid, raters in raw.items():
        starts, ends = [], []
        for name in raters:
            m = sorted(marks[vid].get(name, []))
            starts.append(m[0][0] if m else 0.0)
            ends.append(m[-1][1] if len(m) > 1 and m[-1][0] > 300 else END_OF_VIDEO)
        span = (max(starts), min(ends))
        out[vid] = {"span": span, "raters": {n: {k: sorted(v) for k, v in b.items()} for n, b in raters.items()}}
    return out


def features_for(test: str, vid: str, tracks_dir: Path):  # noqa: ANN201
    tracks = load_tracks(tracks_dir / f"{vid}.vole-tracks.nc")
    arena = arena_for(test, read_dlc(DLC / test.upper() / f"{vid}.csv"))
    return tracks, arena, frame_features(tracks, 0, arena)


def explore(test: str, tracks_dir: Path) -> None:
    labels = load_labels(test)
    pooled: dict = defaultdict(list)
    for vid, lab in sorted(labels.items()):
        _tracks, _arena, ft = features_for(test, vid, tracks_dir)
        t0, t1 = lab["span"]
        inside = (ft.time_s >= t0) & (ft.time_s < t1) & ft.known
        votes = {b: sum(flags_from_bouts(ft.time_s, r.get(b, [])).astype(int) for r in lab["raters"].values())
                 for b in BEHAVIOURS[test]}
        anything = np.zeros(len(ft.time_s), bool)
        for b, v in votes.items():
            pooled[b].append(ft.values[inside & (v >= 2)])
            anything |= v >= 1
        pooled["(none)"].append(ft.values[inside & ~anything])
        names = ft.names
    print(f"{'feature':20s}" + "".join(f"{b[:12]:>16s}" for b in pooled))
    for k, n in enumerate(names):
        row = f"{n:20s}"
        for b in pooled:
            x = np.concatenate(pooled[b])[:, k]
            x = x[np.isfinite(x)]
            row += f"{np.median(x):8.3f}/{np.percentile(x, 90) if len(x) else np.nan:7.3f}" if len(x) else f"{'-':>16s}"
        print(row)
    print("moments (majority):", {b: int(sum(len(x) for x in v)) for b, v in pooled.items()})


def agreement_table(test: str, detected: dict[str, dict[str, list]], labels: dict) -> dict:
    """``detected``: {video: {behaviour: bouts}}. Per behaviour: software against each rater beside
    rater against rater: moment kappa, bout F1, and per-video seconds and bouts across videos."""
    out = {}
    raters = sorted({n for lab in labels.values() for n in lab["raters"]})
    for b in {k for d in detected.values() for k in d}:
        kap = defaultdict(list)
        f1 = defaultdict(list)
        secs: dict = defaultdict(dict)
        counts: dict = defaultdict(dict)
        for vid, lab in labels.items():
            if vid not in detected:
                continue
            t0, t1 = lab["span"]
            grid = np.arange(t0, t1, 1 / 30)
            scorings = {n: clip_bouts(lab["raters"][n].get(b, []), t0, t1) for n in raters if n in lab["raters"]}
            scorings["software"] = clip_bouts(detected[vid].get(b, []), t0, t1)
            flags = {n: flags_from_bouts(grid, s) for n, s in scorings.items()}
            for n, s in scorings.items():
                secs[n][vid] = sum(y - x for x, y in s)
                counts[n][vid] = len(s)
            names = list(scorings)
            for i, a in enumerate(names):
                for c in names[i + 1:]:
                    key = "software" if "software" in (a, c) else "people"
                    kap[key].append(moment_kappa(flags[a], flags[c]))
                    ref, det = (scorings[c], scorings[a]) if a == "software" else (scorings[a], scorings[c])
                    f1[key].append(match_bouts(ref, det)["f1"])
        vids = sorted(secs["software"])

        def pair_stats(table: dict, vids: list = vids) -> dict:
            res = defaultdict(list)
            names = [n for n in table if n != "software"]
            for i, a in enumerate(names):
                for c in names[i + 1:]:
                    x = [table[a].get(v, np.nan) for v in vids]
                    y = [table[c].get(v, np.nan) for v in vids]
                    res["people_icc"].append(icc(np.c_[x, y])["icc_a1"])
                    res["people_r"].append(pearson_r(x, y))
                x = [table[a].get(v, np.nan) for v in vids]
                y = [table["software"][v] for v in vids]
                res["software_icc"].append(icc(np.c_[x, y])["icc_a1"])
                res["software_r"].append(pearson_r(x, y))
            return {k: [round(float(v), 3) for v in vals] for k, vals in res.items()}

        out[b] = {
            "kappa_people": _summ(kap["people"]), "kappa_software": _summ(kap["software"]),
            "bout_f1_people": _summ(f1["people"]), "bout_f1_software": _summ(f1["software"]),
            "seconds": pair_stats(secs), "bouts": pair_stats(counts),
            "mean_seconds": {n: round(float(np.mean([secs[n][v] for v in vids])), 1) for n in secs},
            "mean_bouts": {n: round(float(np.mean([counts[n][v] for v in vids])), 1) for n in counts},
            "videos": len(vids),
        }
    return out


def _summ(x: list[float]) -> dict:
    a = np.asarray(x, float)
    a = a[np.isfinite(a)]
    if not len(a):
        return {"mean": None}
    return {"mean": round(float(a.mean()), 3), "min": round(float(a.min()), 3), "max": round(float(a.max()), 3)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("explore", "rules"))
    ap.add_argument("--test", choices=("oft", "epm"), required=True)
    ap.add_argument("--tracks", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    tracks_dir = Path(args.tracks or f"eval/out/sturman_{args.test}")
    if args.command == "explore":
        explore(args.test, tracks_dir)
        return 0
    from behaviour_rules_eval import run_rules  # noqa: PLC0415

    result = run_rules(args.test, tracks_dir, load_labels(args.test), agreement_table, features_for)
    text = json.dumps(result, indent=1)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
