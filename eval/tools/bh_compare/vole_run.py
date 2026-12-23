"""Vole's adapter for the behaviour comparison: the six protocols of PROTOCOL.md, as a Vole user gets them.

    uv run python eval/tools/bh_compare/vole_run.py [--protocols lovo_oft,lovo_epm,curve,transfer,calms21] [--source dlc|chain]

Training is `vole.behaviour.classify.train` (what the Behaviours window calls): trees on windowed features,
the smoothing chosen by the classifier's own folds inside the training videos, nothing from the predicted
video. ``--source dlc`` (default): features from the same points every tool reads (Sturman's DeepLabCut,
CalMS21's own). ``--source chain``: Vole's own tracks and general-model pose from the video
(`eval/out/sturman_<test>_pose`), the whole chain; written as tool ``vole_chain``.
Predictions on Vole's 30/s grid are turned into bouts and back onto the input rows. The trees' probability is saved
beside them (``p_<behaviour>``, the nearest grid moment), so that ``score.py`` can give every tool the same tidying.
``--probabilities`` adds them to predictions already there: the final trees again (the same data, columns and seed),
without the held-out folds and the choice of smoothing that take most of the time; each video's stored flags must come
out again from these probabilities under one of the smoothings Vole chooses from, or it stops.
``--no-arena`` (leave-one-out only) leaves out the features that need the arena's outline, which SimBA and JABS do not
get: written as ``vole_noarena``, probabilities for the shared tidying only (its flags are the probability over one half).
"""

from __future__ import annotations

import argparse
import itertools
import json
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

from vole.behaviour.bouts import bouts_from_flags, flags_from_bouts  # noqa: E402
from vole.behaviour.classify import (  # noqa: E402
    RATE_HZ,
    SMOOTHING_GRID,
    BehaviourClassifier,
    Example,
    Smoothing,
    TrainSettings,
    _matrix,
    columns_for,
    fit_trees,
    smooth_flags,
    train,
)
from vole.behaviour.features import FEATURE_VERSION, frame_features, windowed  # noqa: E402

MANIFEST = json.loads((common.INPUTS / "manifest.json").read_text())


def kept(name: str, compute):  # noqa: ANN001, ANN201
    """One video's features, computed once (`eval/out/bh_compare/vole_work`): the protocols share them."""
    path = common.OUT / "vole_work" / f"{name}_v{FEATURE_VERSION}.pickle"
    if path.exists():
        return pickle.loads(path.read_bytes())
    out = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    tmp.write_bytes(pickle.dumps(out, protocol=5))
    tmp.replace(path)
    return out


def sturman_features(test: str, source: str) -> dict:
    return {v: kept(f"{source}_{test}_{v}", lambda v=v: one_sturman(test, v, source)) for v in MANIFEST["tests"][test]}


def one_sturman(test: str, vid: str, source: str):  # noqa: ANN201
    if source == "dlc":
        t, pts = common.sturman_points(test, vid)
        tr = common.vole_tracks_from_points(t, pts, common.video_attrs(test, vid))
    else:
        from vole.tracks import load_tracks

        tr = load_tracks(common.REPO / f"eval/out/sturman_{test}_pose" / f"{vid}.vole-tracks.nc")
    return windowed(frame_features(tr, 0, common.arena(test, vid)))


def example(test: str, vid: str, ft, behaviour: str) -> Example:  # noqa: ANN001
    lab = common.labels(test)[vid]
    flags, labelled = common.majority(ft.time_s, lab, behaviour)
    return Example(ft, flags, labelled, vid)


def to_rows(test: str, vid: str, ft, flags: np.ndarray) -> np.ndarray:  # noqa: ANN001
    rows_t = np.load(common.INPUTS / f"sturman_{test}_{vid}.npz")["time_s"]
    bouts = bouts_from_flags(ft.time_s, flags, 0, 0, 1 / RATE_HZ)
    return flags_from_bouts(rows_t, bouts)


def test_of(vid: str) -> str:
    return "epm" if vid.startswith("EPM") else "oft"


def prob_rows(rows_t: np.ndarray, ft, p: np.ndarray) -> np.ndarray:  # noqa: ANN001
    """The probability at the grid moment nearest to each input row (NaN where Vole knew nothing)."""
    i = np.clip(np.searchsorted(ft.time_s, rows_t), 1, len(ft.time_s) - 1)
    i -= rows_t - ft.time_s[i - 1] < ft.time_s[i] - rows_t
    return np.where(ft.known[i], p[i], np.nan).astype(np.float32)


PROBABILITIES_ONLY = False  # --probabilities
_ON_GRID: dict = {}  # (video, behaviour) -> (features, probability, input rows' times), for the check in `save`


_FITTED: dict = {}  # (test, training videos, behaviour) -> (classifier, seconds), trained ahead by `fit_ahead`


def _fit_job(job: tuple) -> tuple[BehaviourClassifier, float]:
    test, source, names, behaviour, settings, probabilities_only = job
    global PROBABILITIES_ONLY
    PROBABILITIES_ONLY = probabilities_only
    exs = [example(test, v, kept(f"{source}_{test}_{v}", lambda v=v: one_sturman(test, v, source)), behaviour)
           for v in names]
    if not any((e.flags & e.labelled).any() for e in exs):
        return None, 0.0
    started = time.monotonic()
    return fit(exs, behaviour, settings), time.monotonic() - started


def fit_ahead(jobs: list[tuple[str, list[str], str]], source: str, settings: TrainSettings, processes: int) -> None:
    """The trainings of a protocol side by side (one gains little from more threads: 71 s with one, 57 s with two;
    the trees are the same). ``jobs``: (test, training videos, behaviour)."""
    with ProcessPoolExecutor(processes) as pool:
        args = [(t, source, names, b, settings, PROBABILITIES_ONLY) for t, names, b in jobs]
        for i, ((t, names, b), done) in enumerate(zip(jobs, pool.map(_fit_job, args), strict=True)):
            _FITTED[t, tuple(names), b] = done
            print(f"  trained {i + 1} of {len(jobs)}", flush=True)


def fit(train_ex: list[Example], behaviour: str, settings: TrainSettings) -> BehaviourClassifier:
    if not PROBABILITIES_ONLY:
        return train(train_ex, behaviour, settings)
    columns = columns_for(train_ex[0].features, settings.use_setup_features)  # as `train` chooses them
    columns = [c for c in columns if any(np.isfinite(_matrix(ex.features, [c])).any() for ex in train_ex)]
    return BehaviourClassifier(behaviour, columns, fit_trees(train_ex, columns, settings), Smoothing(),
                               train_ex[0].features.version)


def reproduced(vid: str, behaviour: str, stored: np.ndarray) -> bool:
    """Whether the stored flags are these probabilities under one of Vole's smoothings."""
    ft, p, rows_t = _ON_GRID[vid, behaviour]
    for combo in itertools.product(*SMOOTHING_GRID.values()):
        f = smooth_flags(ft.time_s, p, ft.known, Smoothing(**dict(zip(SMOOTHING_GRID, combo, strict=True))))
        if np.array_equal(flags_from_bouts(rows_t, bouts_from_flags(ft.time_s, f, 0, 0, 1 / RATE_HZ)), stored):
            return True
    return False


def fit_predict(train_ex: list[Example], behaviour: str, predict: dict, test: str, settings: TrainSettings) -> tuple[dict, float]:
    ahead = _FITTED.pop((test_of(train_ex[0].name), tuple(e.name for e in train_ex), behaviour), None)
    if ahead is None:
        started = time.monotonic()
        clf = fit(train_ex, behaviour, settings)
        secs = time.monotonic() - started
    else:
        clf, secs = ahead
    out = {}
    for vid, ft in predict.items():
        p = clf.probability(ft)
        rows_t = np.load(common.INPUTS / f"sturman_{test}_{vid}.npz")["time_s"]
        _ON_GRID[vid, behaviour] = ft, p, rows_t
        out[vid] = {behaviour: to_rows(test, vid, ft, smooth_flags(ft.time_s, p, ft.known, clf.smoothing)),
                    f"p_{behaviour}": prob_rows(rows_t, ft, p)}
    return out, secs


def save(tool: str, protocol: str, vid: str, arrays: dict) -> None:
    d = common.OUT / "preds" / tool / protocol
    d.mkdir(parents=True, exist_ok=True)
    if PROBABILITIES_ONLY and tool != "vole_noarena":
        with np.load(d / f"{vid}.npz") as z:
            stored = {k: z[k] for k in z.files}
        for b in [k for k in arrays if not k.startswith("p_")]:
            if (vid, b) in _ON_GRID and not reproduced(vid, b, stored[b.replace(" ", "_")]):
                raise SystemExit(f"{protocol} {vid} {b}: the stored flags do not come out of these probabilities")
            arrays[b] = stored[b.replace(" ", "_")]
            _ON_GRID.pop((vid, b), None)
    np.savez_compressed(d / f"{vid}.npz", **{k.replace(" ", "_"): v for k, v in arrays.items()})


def run_sturman(tool: str, source: str, protocols: list[str], settings: TrainSettings, timing: dict,
                processes: int) -> None:
    if not {"lovo_oft", "lovo_epm", "curve", "transfer"} & set(protocols):
        return
    feats = {t: sturman_features(t, source) for t in ("oft", "epm")
             if f"lovo_{t}" in protocols or "transfer" in protocols or (t == "oft" and "curve" in protocols)}
    for test in ("oft", "epm"):
        if f"lovo_{test}" not in protocols:
            continue
        print(f"  {test} features ready", flush=True)
        vids = list(feats[test])
        fit_ahead([(test, [o for o in vids if o != v], b) for b in common.TARGETS[test] for v in vids], source,
                  settings, processes)
        preds: dict = {v: {} for v in vids}
        for b in common.TARGETS[test]:
            exs = {v: example(test, v, feats[test][v], b) for v in vids}
            for v in vids:
                p, secs = fit_predict([exs[o] for o in vids if o != v], b, {v: feats[test][v]}, test, settings)
                preds[v].update(p[v])
                timing.setdefault(f"lovo_{test}_train_s", []).append(round(secs, 1))
            print(f"  lovo {test} {b} done", flush=True)
        for v in vids:
            save(tool, f"lovo_{test}", v, preds[v])
    if "curve" in protocols:
        splits = json.loads((common.INPUTS / "curve_splits.json").read_text())
        fit_ahead([("oft", s["train"], b) for s in splits if s["videos"] >= 2 for b in common.TARGETS["oft"]], source,
                  settings, processes)
        for s in splits:
            if s["videos"] < 2:  # Vole's training holds one video out to check itself: it refuses a single video
                timing.setdefault("curve_not_possible", []).append(f"f{s['fold']}_n{s['videos']}")
                continue
            preds: dict = {v: {} for v in s["test"]}
            for b in common.TARGETS["oft"]:
                exs = [example("oft", v, feats["oft"][v], b) for v in s["train"]]
                if not any((e.flags & e.labelled).any() for e in exs):
                    for v in s["test"]:
                        n = len(np.load(common.INPUTS / f"sturman_oft_{v}.npz")["time_s"])
                        preds[v].update({b: np.zeros(n, bool), f"p_{b}": np.zeros(n, np.float32)})
                    continue
                p, _ = fit_predict(exs, b, {v: feats["oft"][v] for v in s["test"]}, "oft", settings)
                for v in s["test"]:
                    preds[v].update(p[v])
            for v in s["test"]:
                save(tool, f"curve/f{s['fold']}_n{s['videos']}", v, preds[v])
            print(f"  curve fold {s['fold']} n {s['videos']} done", flush=True)
    if "transfer" in protocols:
        fit_ahead([(src, list(feats[src]), b) for src in ("oft", "epm") for b in ("Rearing", "Grooming")], source,
                  settings, processes)
        for src, dst in (("oft", "epm"), ("epm", "oft")):
            preds = {v: {} for v in feats[dst]}
            for b in ("Rearing", "Grooming"):
                exs = [example(src, v, ft, b) for v, ft in feats[src].items()]
                p, _ = fit_predict(exs, b, feats[dst], dst, settings)
                for v in feats[dst]:
                    preds[v].update(p[v])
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
            out.append((p.stem, kept(f"calms_{p.stem}", lambda tr=tr: windowed(frame_features(tr, 0))), ann))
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
        clf = fit(exs, b, settings)
        timing[f"calms21_{b}_train_s"] = round(time.monotonic() - started, 1)
        for name, ft, ann in test_set:
            p = clf.probability(ft)
            det = smooth_flags(ft.time_s, p, ft.known, clf.smoothing)
            rows = np.arange(len(ann)) / common.CALMS_FPS
            preds[name][b] = flags_from_bouts(rows, bouts_from_flags(ft.time_s, det, 0, 0, 1 / RATE_HZ))
            preds[name][f"p_{b}"] = prob_rows(rows, ft, p)
            _ON_GRID[name, b] = ft, p, rows
        print(f"  calms21 {b} done", flush=True)
    for name, arrays in preds.items():
        save(tool, "calms21", name, arrays)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocols", default="lovo_oft,lovo_epm,curve,transfer,calms21")
    ap.add_argument("--source", choices=("dlc", "chain"), default="dlc")
    ap.add_argument("--probabilities", action="store_true", help="only add the probabilities to stored predictions")
    ap.add_argument("--processes", type=int, default=3, help="trainings side by side (Sturman)")
    ap.add_argument("--no-arena", action="store_true", help="leave-one-out without the arena's features")
    args = ap.parse_args()
    global PROBABILITIES_ONLY
    PROBABILITIES_ONLY = args.probabilities or args.no_arena
    protocols = args.protocols.split(",")
    tool = "vole" if args.source == "dlc" else "vole_chain"
    settings = TrainSettings(use_setup_features=not args.no_arena)
    if args.no_arena:
        tool, protocols = "vole_noarena", [p for p in protocols if p.startswith("lovo")]
    timing: dict = {}
    started = time.monotonic()
    run_sturman(tool, args.source, protocols, settings, timing, args.processes)
    if "calms21" in protocols and args.source == "dlc":
        run_calms(tool, settings, timing)
    d = common.OUT / "preds" / tool
    d.mkdir(parents=True, exist_ok=True)
    prior = json.loads((d / "settings.json").read_text()) if (d / "settings.json").exists() else {}
    if PROBABILITIES_ONLY and not args.no_arena:
        return 0
    prior.update({"tool": tool, "train": "vole.behaviour.classify.train", "settings": settings.__dict__,
                  "pose": "Sturman's DeepLabCut / CalMS21's points" if args.source == "dlc" else "Vole's own tracks and general pose model",
                  f"timing_{'_'.join(protocols)}": timing, f"minutes_{'_'.join(protocols)}": round((time.monotonic() - started) / 60, 1)})
    (d / "settings.json").write_text(json.dumps(prior, indent=1, default=float), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
