"""How a behaviour classifier should choose its smoothing: the mean kappa per video against one kappa over the videos joined
(docs/notes/choosing-the-tidying-for-rare-behaviours.md, which holds the bars, written before measuring).

    uv run --extra train python eval/tools/tidying_rule.py probs [--processes 3]   # CalMS21: held-out probabilities in training
    uv run --extra train python eval/tools/tidying_rule.py score                    # -> eval/results/tidying_rule/summary.json

Needs the features and predictions of ``eval/tools/bh_compare/vole_run.py`` (``eval/out/bh_compare``). The trees do not depend on
the smoothing, so the stored test probabilities are used as they are.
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

sys.path.insert(0, str(Path(__file__).resolve().parent / "bh_compare"))
import common  # noqa: E402

from vole.behaviour.bouts import clip_bouts, flags_from_bouts, moment_kappa  # noqa: E402
from vole.behaviour.classify import (  # noqa: E402
    SMOOTHING_GRID,
    Example,
    Smoothing,
    TrainSettings,
    _matrix,
    assign_folds,
    columns_for,
    fit_trees,
    smooth_flags,
)

OUT = common.REPO / "eval" / "out" / "tidying_rule"
RESULTS = common.REPO / "eval" / "results" / "tidying_rule"
COMBOS = [Smoothing(**dict(zip(SMOOTHING_GRID, c, strict=True))) for c in itertools.product(*SMOOTHING_GRID.values())]
RULES = ("mean kappa per video (now)", "kappa over the videos joined", "F1 over the videos joined", "mean kappa, videos with it")


def training_examples(behaviour: str) -> list[Example]:
    code, out = common.CALMS_BEHAVIOURS[behaviour], []
    for p in common.calms_videos("train"):
        ft = pickle.loads(next((common.OUT / "vole_work").glob(f"calms_{p.stem}_v*.pickle")).read_bytes())
        with np.load(p) as z:
            ann = z["annotations"]
        lab = np.zeros(len(ft.time_s), bool)
        lab[: len(ann)] = ann[: len(ft.time_s)] == code
        out.append(Example(ft, lab, np.ones(len(lab), bool), p.stem))
    return out


def one_fold(job: tuple[str, int]) -> str:
    """Trees taught without one fold (as `held_out_probabilities`), their probabilities on it."""
    behaviour, f = job
    path = OUT / f"{behaviour}_{f}.npz"
    if path.exists():
        return f"{path.name} there already"
    started = time.monotonic()
    exs, settings = training_examples(behaviour), TrainSettings()
    fold = assign_folds(exs, settings.folds)
    columns = columns_for(exs[0].features)
    columns = [c for c in columns if any(np.isfinite(_matrix(ex.features, [c])).any() for ex in exs)]
    model = fit_trees([ex for ex, g in zip(exs, fold, strict=True) if g != f], columns, settings)
    res = {}
    for i in np.flatnonzero(fold == f):
        ft = exs[i].features
        p = np.full(len(ft.time_s), np.nan)
        p[ft.known] = model.proba(_matrix(ft, columns)[ft.known])
        res[exs[i].name] = p
    np.savez_compressed(path.with_suffix(".tmp.npz"), **res)
    path.with_suffix(".tmp.npz").replace(path)
    return f"{path.name} {time.monotonic() - started:.0f} s"


def counts(job: tuple) -> np.ndarray:
    """(combination, 4): moments rightly marked, wrongly marked, missed, rightly left; one video."""
    time_s, p, known, truth, labelled = job
    out = []
    for s in COMBOS:
        f = smooth_flags(time_s, p, known, s)[labelled]
        t = truth[labelled]
        out.append([(f & t).sum(), (f & ~t).sum(), (~f & t).sum(), (~f & ~t).sum()])
    return np.array(out, float)


def kappa(c: np.ndarray) -> np.ndarray:
    tp, fp, fn, tn = np.moveaxis(c, -1, 0)
    n = c.sum(-1)
    chance = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n**2
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(chance < 1, ((tp + tn) / n - chance) / (1 - chance), np.nan)


def f1(c: np.ndarray) -> np.ndarray:
    return 2 * c[..., 0] / np.maximum(2 * c[..., 0] + c[..., 1] + c[..., 2], 1)


def choose(c: np.ndarray, rule: str) -> int:
    """The combination a rule takes from (combination, video, 4) counts."""
    if rule == RULES[1]:
        score = kappa(c.sum(1))
    elif rule == RULES[2]:
        score = f1(c.sum(1))
    else:
        if rule == RULES[3]:
            c = c[:, (c[0, :, 0] + c[0, :, 2]) > 0]
        k = kappa(c)
        n = np.isfinite(k).sum(1)
        score = np.where(n > 0, np.nansum(k, 1) / np.maximum(n, 1), -np.inf)
    return int(np.nanargmax(score))


def summary_of(c: np.ndarray) -> dict:
    total = c.sum(0)
    k = kappa(c)[(c[:, 0] + c[:, 2]) > 0]
    return {"f1": round(float(f1(total)), 3), "precision": round(float(total[0] / max(total[0] + total[1], 1)), 3),
            "recall": round(float(total[0] / max(total[0] + total[2], 1)), 3), "kappa_joined": round(float(kappa(total)), 3),
            "mean_kappa_videos_with_it": round(float(np.nanmean(k)), 3)}


def calms21(pool: ProcessPoolExecutor) -> dict:
    out: dict = {"training_videos_nested": {}, "test_videos": {}, "chosen": {}}
    for b, code in common.CALMS_BEHAVIOURS.items():
        exs = training_examples(b)
        fold = assign_folds(exs, TrainSettings().folds)
        probs: dict = {}
        for f in range(int(fold.max()) + 1):
            with np.load(OUT / f"{b}_{f}.npz") as z:
                probs |= {k: z[k] for k in z.files}
        c = np.stack(list(pool.map(counts, [(e.features.time_s, probs[e.name], e.features.known, e.flags, e.labelled) for e in exs])), 1)
        jobs = []
        for p in common.calms_videos("test"):
            ann = np.load(p)["annotations"]
            pb = np.load(common.OUT / "preds" / "vole" / "calms21" / f"{p.stem}.npz")[f"p_{b}"].astype(float)
            jobs.append((np.arange(len(ann)) / common.CALMS_FPS, pb, np.isfinite(pb), ann == code, np.ones(len(ann), bool)))
        ct = np.stack(list(pool.map(counts, jobs)), 1)
        for r in RULES:
            nested = np.zeros((len(exs), 4))
            for f in set(fold.tolist()):
                i = choose(c[:, fold != f], r)
                nested[fold == f] = c[i][fold == f]
            i = choose(c, r)
            out["training_videos_nested"].setdefault(r, {})[b] = summary_of(nested)
            out["test_videos"].setdefault(r, {})[b] = summary_of(ct[i])
            out["chosen"].setdefault(r, {})[b] = COMBOS[i].__dict__
    for part in ("training_videos_nested", "test_videos"):
        for r in RULES:
            out[part][r]["average_f1"] = round(float(np.mean([out[part][r][b]["f1"] for b in common.CALMS_BEHAVIOURS])), 3)
    return out


def sturman(pool: ProcessPoolExecutor) -> dict:
    """Each video with the smoothing chosen on the other videos' held-out probabilities, against each person."""
    out: dict = {r: {} for r in RULES}
    for test in ("oft", "epm"):
        labs = common.labels(test)
        for b in common.TARGETS[test]:
            key, jobs, people = b.replace(" ", "_"), [], []
            for vid, lab in labs.items():
                with np.load(common.INPUTS / f"sturman_{test}_{vid}.npz") as z:
                    time_s, truth, labelled = z["time_s"], z[f"label_{key}"].astype(bool), z["labelled"].astype(bool)
                with np.load(common.OUT / "preds" / "vole" / f"lovo_{test}" / f"{vid}.npz") as z:
                    p = z[f"p_{key}"].astype(float)
                jobs.append((time_s, p, np.isfinite(p), truth, labelled))
                t0, t1 = lab["span"]
                people.append([flags_from_bouts(time_s, clip_bouts(r.get(b, []), t0, t1)) for r in lab["raters"].values()])
            c = np.stack(list(pool.map(counts, jobs)), 1)
            for r in RULES:
                ks = []
                for i, (time_s, p, known, _t, labelled) in enumerate(jobs):
                    s = COMBOS[choose(np.delete(c, i, axis=1), r)]
                    f = smooth_flags(time_s, p, known, s)
                    ks.append(np.nanmean([moment_kappa(x, f, labelled) for x in people[i]]))
                out[r][f"{test}|{b}"] = round(float(np.mean(ks)), 4)
    for r in RULES:
        out[r]["average"] = round(float(np.mean(list(out[r].values()))), 4)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("probs", "score"))
    ap.add_argument("--processes", type=int, default=3)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.processes) as pool:
        if a.command == "probs":
            for line in pool.map(one_fold, [(b, f) for f in range(5) for b in common.CALMS_BEHAVIOURS]):
                print(line, flush=True)
            return 0
        res = {"rules": RULES, "calms21": calms21(pool), "sturman": sturman(pool)}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "summary.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
