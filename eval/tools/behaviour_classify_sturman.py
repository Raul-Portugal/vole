"""Classifiers (`vole.behaviour.classify`) against Sturman et al. (2020)'s three raters.

    uv run python eval/tools/behaviour_classify_sturman.py [--parts lovo,curve,transfer] [--source b1|pose] [--out DIR]

Needs Vole's tracks with `body_motion` (`eval/tools/sturman_dlc.py --out eval/out/sturman_oft_b1`, and
`_epm_b1`). Labels: GPL-3.0, evaluation only (no classifier trained here is kept or shipped).

* **lovo**: each video in turn is left out; trees are trained on the others with the raters' majority
  (at least 2 of 3) as the labels; the smoothing for the left-out video is chosen on the other
  videos' held-out probabilities. The software is then compared with each rater, beside each rater
  with each other (`behaviour_sturman.agreement_table`). Training on the majority favours the
  software a little against a single person: the comparison says so.
* **curve**: 5 folds of 4 test videos; trees trained on 1, 2, 4, 8 or 16 of the other videos; kappa
  against the majority on the test videos, with the number of labelled bouts trained on.
* **transfer**: trained on all open-field videos, judged on the plus maze, and the reverse
  (rearing = supported or unsupported; grooming), with and without the apparatus-specific features.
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

from behaviour_rules_eval import _with_stretch  # noqa: E402
from behaviour_sturman import agreement_table, features_for, load_labels  # noqa: E402

from vole.behaviour.bouts import bouts_from_flags, flags_from_bouts, moment_kappa  # noqa: E402
from vole.behaviour.classify import (  # noqa: E402
    RATE_HZ,
    Example,
    TrainSettings,
    _matrix,
    choose_smoothing,
    columns_for,
    fit_trees,
    smooth_flags,
)
from vole.behaviour.features import windowed  # noqa: E402

TRACKS = {"oft": Path("eval/out/sturman_oft_b1"), "epm": Path("eval/out/sturman_epm_b1")}
TARGETS = {"oft": ["Supported", "Unsupported", "Grooming"], "epm": ["Head Dip", "Stretch", "Rearing", "Grooming"]}


def _with_rearing(labels: dict) -> dict:
    for lab in labels.values():
        for r in lab["raters"].values():
            if "Rearing" not in r:
                r["Rearing"] = sorted(r.get("Supported", []) + r.get("Unsupported", []))
    return labels


def load(test: str) -> tuple[dict, dict]:
    labels = _with_rearing(_with_stretch(load_labels(test)))
    feats = {}
    for vid in sorted(labels, key=lambda v: int(v.split("_")[1])):
        feats[vid] = windowed(features_for(test, vid, TRACKS[test])[2])
        print(f"  features {test} {vid}", flush=True)
    return labels, feats


def example(ft, lab: dict, behaviour: str, name: str) -> Example:  # noqa: ANN001
    t0, t1 = lab["span"]
    votes = sum(flags_from_bouts(ft.time_s, r.get(behaviour, [])).astype(int) for r in lab["raters"].values())
    labelled = (ft.time_s >= t0) & (ft.time_s < t1)
    return Example(ft, votes >= 2, labelled, name)


def _probs(model, ft) -> np.ndarray:  # noqa: ANN001
    p = np.full(len(ft.time_s), np.nan)
    p[ft.known] = model.proba(_matrix(ft, COLUMNS)[ft.known])
    return p


COLUMNS: list[str] = []


def lovo(test: str, labels: dict, feats: dict, settings: TrainSettings) -> dict:
    out = {}
    vids = list(feats)
    for b in TARGETS[test]:
        started = time.monotonic()
        exs = [example(feats[v], labels[v], b, v) for v in vids]
        probs = []
        for k in range(len(vids)):
            model = fit_trees([e for j, e in enumerate(exs) if j != k], COLUMNS, settings)
            probs.append(_probs(model, exs[k].features))
        detected = {}
        smoothing = {}
        for k, v in enumerate(vids):
            s, _ = choose_smoothing([p for j, p in enumerate(probs) if j != k], [e for j, e in enumerate(exs) if j != k])
            smoothing[v] = s.__dict__
            flags = smooth_flags(exs[k].features.time_s, probs[k], exs[k].features.known, s)
            detected[v] = {b: bouts_from_flags(exs[k].features.time_s, flags, 0, 0, 1 / RATE_HZ)}
        table = agreement_table(test, detected, labels)[b]
        table["majority_bouts_trained"] = int(sum(len(bouts_from_flags(e.features.time_s, e.flags & e.labelled, 0, 0, 1 / RATE_HZ)) for e in exs))
        table["smoothing_per_video"] = smoothing
        table["minutes"] = round((time.monotonic() - started) / 60, 1)
        out[b] = table
        print(f"  lovo {test} {b}: kappa software {table['kappa_software']['mean']} people {table['kappa_people']['mean']}", flush=True)
    return out


def curve(labels: dict, feats: dict, settings: TrainSettings, smoothing_by_behaviour: dict) -> dict:
    from vole.behaviour.classify import Smoothing

    vids = list(feats)
    out = {}
    for b in TARGETS["oft"]:
        s = Smoothing(**smoothing_by_behaviour[b])
        exs = {v: example(feats[v], labels[v], b, v) for v in vids}
        rows = []
        for fold in range(5):
            test = vids[fold * 4:(fold + 1) * 4]
            rest = [v for v in vids if v not in test]
            for n in (1, 2, 4, 8, 16):
                train_v = [rest[(fold + i) % len(rest)] for i in range(n)]
                tr = [exs[v] for v in train_v]
                if sum(int((e.flags & e.labelled).sum()) for e in tr) == 0:
                    continue
                model = fit_trees(tr, COLUMNS, settings)
                ks = [moment_kappa(exs[v].flags, smooth_flags(exs[v].features.time_s, _probs(model, exs[v].features),
                                                              exs[v].features.known, s), exs[v].labelled) for v in test]
                bouts = sum(len(bouts_from_flags(e.features.time_s, e.flags & e.labelled, 0, 0, 1 / RATE_HZ)) for e in tr)
                rows.append({"fold": fold, "videos": n, "bouts": bouts, "kappa": float(np.nanmean(ks))})
        summary = {}
        for n in (1, 2, 4, 8, 16):
            r = [x for x in rows if x["videos"] == n]
            if r:
                summary[n] = {"kappa": round(float(np.mean([x["kappa"] for x in r])), 3),
                              "bouts": round(float(np.mean([x["bouts"] for x in r])), 1)}
        out[b] = {"summary": summary, "rows": rows}
        print(f"  curve {b}: {summary}", flush=True)
    return out


def transfer(data: dict, settings: TrainSettings) -> dict:
    global COLUMNS
    out = {}
    for use_setup in (True, False):
        for src, dst in (("oft", "epm"), ("epm", "oft")):
            for b in ("Rearing", "Grooming"):
                labels_s, feats_s = data[src]
                labels_d, feats_d = data[dst]
                COLUMNS = [c for c in columns_for(next(iter(feats_s.values())), use_setup)  # never-known left out
                           if any(np.isfinite(_matrix(f, [c])).any() for f in feats_s.values())]
                exs = [example(feats_s[v], labels_s[v], b, v) for v in feats_s]
                k = len(exs)
                probs = []
                for f in range(k if k <= 5 else 5):
                    tr = [e for j, e in enumerate(exs) if j % min(k, 5) != f]
                    m = fit_trees(tr, COLUMNS, settings)
                    probs += [(j, _probs(m, e.features)) for j, e in enumerate(exs) if j % min(k, 5) == f]
                probs = [p for _, p in sorted(probs, key=lambda x: x[0])]
                s, _ = choose_smoothing(probs, exs)
                model = fit_trees(exs, COLUMNS, settings)
                detected = {}
                for v, ft in feats_d.items():
                    flags = smooth_flags(ft.time_s, _probs(model, ft), ft.known, s)
                    detected[v] = {b: bouts_from_flags(ft.time_s, flags, 0, 0, 1 / RATE_HZ)}
                table = agreement_table(dst, detected, labels_d)[b]
                key = f"{src}->{dst} {b} {'with' if use_setup else 'without'} apparatus features"
                out[key] = table
                print(f"  transfer {key}: kappa software {table['kappa_software']['mean']} people {table['kappa_people']['mean']}"
                      f" seconds ICC {table['seconds']['software_icc']} people {table['seconds']['people_icc']}", flush=True)
    return out


def main() -> int:
    global COLUMNS
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="lovo,curve,transfer")
    ap.add_argument("--out", default="eval/results/behaviour_sturman")
    ap.add_argument("--source", choices=("b1", "pose", "pic"), default="b1",
                    help="fast-tracker tracks (b1) or the same with the general pose model's points (pose)")
    args = ap.parse_args()
    parts = args.parts.split(",")
    for t in TRACKS:
        TRACKS[t] = Path(f"eval/out/sturman_{t}_{args.source}")
    settings = TrainSettings()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = {t: load(t) for t in ("oft", "epm")}
    result: dict = {"settings": settings.__dict__}
    for t in ("oft", "epm"):
        COLUMNS = columns_for(next(iter(data[t][1].values())))
        if "lovo" in parts:
            result[f"lovo_{t}"] = lovo(t, *data[t], settings)
    if "curve" in parts:
        COLUMNS = columns_for(next(iter(data["oft"][1].values())))
        prior = json.loads((out / "classify.json").read_text()) if (out / "classify.json").exists() else {}
        lov = result.get("lovo_oft") or prior.get("lovo_oft")
        smoothing = {b: lov[b]["smoothing_per_video"][next(iter(lov[b]["smoothing_per_video"]))] for b in TARGETS["oft"]}
        result["curve_oft"] = curve(*data["oft"], settings, smoothing)
    if "transfer" in parts:
        result["transfer"] = transfer(data, settings)
    name = "classify.json" if parts == ["lovo", "curve", "transfer"] else f"classify_{'_'.join(parts)}.json"
    if args.source != "b1":
        name = name.replace(".json", f"_{args.source}.json")
    (out / name).write_text(json.dumps(result, indent=1, default=float), encoding="utf-8")
    print("written", out / name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
