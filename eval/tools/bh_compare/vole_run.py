"""Vole's adapter for the behaviour comparison: the six protocols of PROTOCOL.md, as a Vole user gets them.

    uv run python eval/tools/bh_compare/vole_run.py [--protocols lovo_oft,lovo_epm,curve,transfer,calms21] [--source dlc|chain]

Training is `vole.behaviour.classify.train` (what the Behaviours window calls): trees on windowed features,
the smoothing chosen by the classifier's own folds inside the training videos, nothing from the predicted
video. ``--source dlc`` (default): features from the same points every tool reads (Sturman's DeepLabCut,
CalMS21's own). ``--source chain``: Vole's own tracks and general-model pose from the video
(`eval/out/sturman_<test>_pose`), the whole chain; written as tool ``vole_chain``.
Predictions on Vole's 30/s grid are turned into bouts and back onto the input rows.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

from vole.behaviour.bouts import bouts_from_flags, flags_from_bouts  # noqa: E402
from vole.behaviour.classify import RATE_HZ, Example, TrainSettings, smooth_flags, train  # noqa: E402
from vole.behaviour.features import frame_features, windowed  # noqa: E402

MANIFEST = json.loads((common.INPUTS / "manifest.json").read_text())


def sturman_features(test: str, source: str) -> dict:
    feats = {}
    for vid in MANIFEST["tests"][test]:
        if source == "dlc":
            t, pts = common.sturman_points(test, vid)
            tr = common.vole_tracks_from_points(t, pts, common.video_attrs(test, vid))
        else:
            from vole.tracks import load_tracks

            tr = load_tracks(common.REPO / f"eval/out/sturman_{test}_pose" / f"{vid}.vole-tracks.nc")
        feats[vid] = windowed(frame_features(tr, 0, common.arena(test, vid)))
    return feats


def example(test: str, vid: str, ft, behaviour: str) -> Example:  # noqa: ANN001
    lab = common.labels(test)[vid]
    flags, labelled = common.majority(ft.time_s, lab, behaviour)
    return Example(ft, flags, labelled, vid)


def to_rows(test: str, vid: str, ft, flags: np.ndarray) -> np.ndarray:  # noqa: ANN001
    rows_t = np.load(common.INPUTS / f"sturman_{test}_{vid}.npz")["time_s"]
    bouts = bouts_from_flags(ft.time_s, flags, 0, 0, 1 / RATE_HZ)
    return flags_from_bouts(rows_t, bouts)


def fit_predict(train_ex: list[Example], behaviour: str, predict: dict, test: str, settings: TrainSettings) -> tuple[dict, float]:
    started = time.monotonic()
    clf = train(train_ex, behaviour, settings)
    secs = time.monotonic() - started
    out = {}
    for vid, ft in predict.items():
        out[vid] = to_rows(test, vid, ft, smooth_flags(ft.time_s, clf.probability(ft), ft.known, clf.smoothing))
    return out, secs


def save(tool: str, protocol: str, vid: str, arrays: dict) -> None:
    d = common.OUT / "preds" / tool / protocol
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / f"{vid}.npz", **{k.replace(" ", "_"): v for k, v in arrays.items()})


def run_sturman(tool: str, source: str, protocols: list[str], settings: TrainSettings, timing: dict) -> None:
    feats = {t: sturman_features(t, source) for t in ("oft", "epm")}
    for test in ("oft", "epm"):
        if f"lovo_{test}" not in protocols:
            continue
        vids = list(feats[test])
        preds: dict = {v: {} for v in vids}
        for b in common.TARGETS[test]:
            exs = {v: example(test, v, feats[test][v], b) for v in vids}
            for v in vids:
                p, secs = fit_predict([exs[o] for o in vids if o != v], b, {v: feats[test][v]}, test, settings)
                preds[v][b] = p[v]
                timing.setdefault(f"lovo_{test}_train_s", []).append(round(secs, 1))
            print(f"  lovo {test} {b} done", flush=True)
        for v in vids:
            save(tool, f"lovo_{test}", v, preds[v])
    if "curve" in protocols:
        splits = json.loads((common.INPUTS / "curve_splits.json").read_text())
        for s in splits:
            if s["videos"] < 2:  # Vole's training holds one video out to check itself: it refuses a single video
                timing.setdefault("curve_not_possible", []).append(f"f{s['fold']}_n{s['videos']}")
                continue
            preds: dict = {v: {} for v in s["test"]}
            for b in common.TARGETS["oft"]:
                exs = [example("oft", v, feats["oft"][v], b) for v in s["train"]]
                if not any((e.flags & e.labelled).any() for e in exs):
                    for v in s["test"]:
                        preds[v][b] = np.zeros(len(np.load(common.INPUTS / f"sturman_oft_{v}.npz")["time_s"]), bool)
                    continue
                p, _ = fit_predict(exs, b, {v: feats["oft"][v] for v in s["test"]}, "oft", settings)
                for v in s["test"]:
                    preds[v][b] = p[v]
            for v in s["test"]:
                save(tool, f"curve/f{s['fold']}_n{s['videos']}", v, preds[v])
            print(f"  curve fold {s['fold']} n {s['videos']} done", flush=True)
    if "transfer" in protocols:
        for src, dst in (("oft", "epm"), ("epm", "oft")):
            preds = {v: {} for v in feats[dst]}
            for b in ("Rearing", "Grooming"):
                exs = [example(src, v, ft, b) for v, ft in feats[src].items()]
                p, _ = fit_predict(exs, b, feats[dst], dst, settings)
                for v in feats[dst]:
                    preds[v][b] = p[v]
            for v in feats[dst]:
                save(tool, f"transfer_{src}_{dst}", v, preds[v])
            print(f"  transfer {src}->{dst} done", flush=True)


def run_calms(tool: str, settings: TrainSettings, timing: dict) -> None:
    sys.path.insert(0, str(common.REPO / "eval" / "tools"))
    from calms21 import tracks_from

    def load(split: str) -> list:
        out = []
        for p in common.calms_videos(split):
            tr, ann = tracks_from(p)
            out.append((p.stem, windowed(frame_features(tr, 0)), ann))
        return out

    train_set, test_set = load("train"), load("test")
    preds: dict = {name: {} for name, *_ in test_set}
    for b, code in common.CALMS_BEHAVIOURS.items():
        exs = []
        for name, ft, ann in train_set:
            lab = np.zeros(len(ft.time_s), bool)
            lab[: len(ann)] = ann[: len(ft.time_s)] == code
            exs.append(Example(ft, lab, np.ones(len(lab), bool), name))
        started = time.monotonic()
        clf = train(exs, b, settings)
        timing[f"calms21_{b}_train_s"] = round(time.monotonic() - started, 1)
        for name, ft, ann in test_set:
            det = smooth_flags(ft.time_s, clf.probability(ft), ft.known, clf.smoothing)
            rows = np.arange(len(ann)) / common.CALMS_FPS
            preds[name][b] = flags_from_bouts(rows, bouts_from_flags(ft.time_s, det, 0, 0, 1 / RATE_HZ))
        print(f"  calms21 {b} done", flush=True)
    for name, arrays in preds.items():
        save(tool, "calms21", name, arrays)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocols", default="lovo_oft,lovo_epm,curve,transfer,calms21")
    ap.add_argument("--source", choices=("dlc", "chain"), default="dlc")
    args = ap.parse_args()
    protocols = args.protocols.split(",")
    tool = "vole" if args.source == "dlc" else "vole_chain"
    settings = TrainSettings()
    timing: dict = {}
    started = time.monotonic()
    run_sturman(tool, args.source, protocols, settings, timing)
    if "calms21" in protocols and args.source == "dlc":
        run_calms(tool, settings, timing)
    d = common.OUT / "preds" / tool
    d.mkdir(parents=True, exist_ok=True)
    prior = json.loads((d / "settings.json").read_text()) if (d / "settings.json").exists() else {}
    prior.update({"tool": tool, "train": "vole.behaviour.classify.train", "settings": settings.__dict__,
                  "pose": "Sturman's DeepLabCut / CalMS21's points" if args.source == "dlc" else "Vole's own tracks and general pose model",
                  f"timing_{'_'.join(protocols)}": timing, f"minutes_{'_'.join(protocols)}": round((time.monotonic() - started) / 60, 1)})
    (d / "settings.json").write_text(json.dumps(prior, indent=1, default=float), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
