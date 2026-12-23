"""Score one tool's predictions, every protocol, the same way for every tool (docs/BH-COMPARE.md).

    uv run python eval/tools/bh_compare/score.py TOOL      # eval/out/bh_compare/preds/TOOL -> eval/results/bh_compare/TOOL.json

Predictions: `eval/out/bh_compare/preds/<tool>/<protocol>/<video>.npz`, one bool array per behaviour on the
input's rows (PROTOCOL.md). Sturman: bouts in seconds from the rows, judged by `behaviour_sturman.agreement_table`
against each person beside the people's own agreement; the learning curve: kappa per test video against the
people's majority inside the stretch they all scored, averaged over the four test videos, then over folds.
CalMS21: frame F1 on the test set as the dataset's paper computes it.

Every protocol but the transfers is scored twice. As the tool comes: the flags its own route gives (Vole's include
a tidying it chooses inside its training videos; SimBA's a threshold from its own precision-recall curve; JABS's the
likelier class). With the same tidying (``*_tidied``): each tool's probabilities smoothed, cut at a threshold, short
gaps joined and short bouts dropped, by the one combination of ``GRID`` that does best on the OTHER videos predicted in
that protocol, the same grid and rule for every tool: best mean kappa per video on Sturman's videos, where every video
holds every behaviour; best F1 over the other videos joined on CalMS21, its own measure. (Mean kappa per video was used
there first. Attack is in 5 of the 19 test videos, and a video without it counts as 0 as soon as one frame is marked and
not at all when none is: that rule rewarded marking nothing and cost JABS and SimBA more than Vole. The old figures are
kept under ``by_mean_kappa``.) Those other videos' predictions come from models
that had seen the video being scored (all but its own fold's), so this row is slightly kind, equally to all. On the
learning curve and CalMS21 the other videos are test videos: more labels than the tool learned from. The transfers have
no such row: tidying on the new set-up's own labels would no longer be a transfer.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

from vole.behaviour.bouts import bouts_from_flags, flags_from_bouts, moment_kappa  # noqa: E402
from vole.behaviour.classify import SMOOTHING_GRID  # noqa: E402
from vole.behaviour.features import _rolling  # noqa: E402

PREDS = common.OUT / "preds"
NAME = {"Head_Dip": "Head Dip"}
# Vole's own choices, and two lower thresholds: a forest trained on rare behaviours seldom passes one half
GRID = {**SMOOTHING_GRID, "threshold": [0.1, 0.2, *SMOOTHING_GRID["threshold"]]}
COMBOS = [dict(zip(GRID, c, strict=True)) for c in itertools.product(*GRID.values())]
VARIANTS = {"simba_bp8": ("simba", "_bp8"), "jabs_corners": ("jabs", "_corners")}  # a tool's second way of running, kept inside its folder


def _folder(tool: str) -> Path:
    return PREDS.joinpath(*VARIANTS.get(tool, (tool,)))


def _load(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def _inputs(test: str, vid: str) -> dict[str, np.ndarray]:
    return _load(common.INPUTS / f"sturman_{test}_{vid}.npz")


def _rows(test: str, vid: str, pred: dict, behaviours: list[str]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    t = _inputs(test, vid)["time_s"]
    out = {}
    for b in behaviours:
        key = b.replace(" ", "_")
        f = np.asarray(pred[key], bool)
        if len(f) != len(t):
            raise ValueError(f"{vid} {key}: {len(f)} rows, input has {len(t)}")
        out[b] = (t, f)
    return out


def sturman_table(tool: str, protocol: str, test: str, behaviours: list[str]) -> dict | None:
    folder = _folder(tool) / protocol
    if not folder.exists():
        return None
    detected = {}
    for vid in json.loads((common.INPUTS / "manifest.json").read_text())["tests"][test]:
        p = folder / f"{vid}.npz"
        if p.exists():
            detected[vid] = _rows(test, vid, _load(p), behaviours)
    if not detected:
        return None
    table = common.score_sturman(test, detected)
    return {b: {**table[b], "videos_predicted": len(detected)} for b in behaviours if b in table}


def curve(tool: str) -> dict | None:
    splits = json.loads((common.INPUTS / "curve_splits.json").read_text())
    rows = []
    for s in splits:
        folder = _folder(tool) / "curve" / f"f{s['fold']}_n{s['videos']}"
        if not folder.exists():
            continue
        for b in common.TARGETS["oft"]:
            ks = []
            for vid in s["test"]:
                p = folder / f"{vid}.npz"
                if not p.exists():
                    continue
                inp = _inputs("oft", vid)
                ks.append(moment_kappa(inp[f"label_{b}"], np.asarray(_load(p)[b], bool), inp["labelled"]))
            if ks:
                bouts = 0
                for v in s["train"]:
                    inp = _inputs("oft", v)
                    f = (inp[f"label_{b}"] & inp["labelled"]).astype(int)
                    bouts += int((np.diff(np.concatenate([[0], f])) == 1).sum())
                rows.append({"fold": s["fold"], "videos": s["videos"], "behaviour": b, "bouts": bouts,
                             "kappa": float(np.nanmean(ks))})
    if not rows:
        return None
    summary: dict = {}
    for b in common.TARGETS["oft"]:
        summary[b] = {}
        for n in (1, 2, 4, 8, 16):
            r = [x for x in rows if x["behaviour"] == b and x["videos"] == n and np.isfinite(x["kappa"])]
            if r:
                summary[b][n] = {"kappa": round(float(np.mean([x["kappa"] for x in r])), 3),
                                 "bouts": round(float(np.mean([x["bouts"] for x in r])), 1), "folds": len(r)}
    return {"summary": summary, "rows": rows}


def calms21(tool: str) -> dict | None:
    folder = _folder(tool) / "calms21"
    if not folder.exists():
        return None
    pred = {p.stem: _load(p) for p in folder.glob("*.npz")}
    out = common.score_calms(pred)
    out["videos_predicted"] = len(pred)
    return out


def tidy(time_s: np.ndarray, p: np.ndarray, s: dict) -> np.ndarray:
    """`vole.behaviour.classify.smooth_flags` on the input's rows, whatever their rate."""
    step = float(np.median(np.diff(time_s)))
    q = p
    if s["smooth_s"] > 0:
        n = max(1, int(round(s["smooth_s"] / step)))
        q = _rolling(p, n + 1 - n % 2)[0]
    with np.errstate(invalid="ignore"):
        flags = (q > s["threshold"]) & np.isfinite(p)
    return flags_from_bouts(time_s, bouts_from_flags(time_s, flags, s["min_s"], s["gap_s"], step))


def _tidy_one(job: tuple) -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
    """One video, one behaviour: for every combination the kappa with the reference, the packed flags, and the
    frames rightly marked, wrongly marked and missed."""
    time_s, p, truth, labelled = job
    ks, packed, counts = [], [], []
    for s in COMBOS:
        f = tidy(time_s, p, s)
        ks.append(moment_kappa(truth, f, labelled))
        packed.append(np.packbits(f))
        counts.append([int((f & truth & labelled).sum()), int((f & ~truth & labelled).sum()), int((~f & truth & labelled).sum())])
    return np.array(ks, float), packed, np.array(counts)


def f1_of(counts: np.ndarray) -> np.ndarray:
    """F1 from (..., 3) frames rightly marked, wrongly marked, missed."""
    return 2 * counts[..., 0] / np.maximum(2 * counts[..., 0] + counts[..., 1] + counts[..., 2], 1)


def tidied(jobs: dict[str, tuple], pool: ProcessPoolExecutor, by: str = "kappa") -> tuple[dict[str, np.ndarray], dict[str, dict]]:
    """Each video's flags after the combination that does best on the other videos, and which it was. ``by``: "kappa", the
    best mean kappa per video; "f1", the best F1 over those videos joined.
    ``jobs``: {video: (time_s, probability, reference flags, scored rows)}."""
    vids = list(jobs)
    done = list(pool.map(_tidy_one, jobs.values()))
    kappa = np.stack([d[0] for d in done], axis=1)  # (combination, video)
    counts = np.stack([d[2] for d in done], axis=1)  # (combination, video, 3)
    flags, chosen = {}, {}
    for j, v in enumerate(vids):
        others = np.delete(kappa, j, axis=1)
        n = np.isfinite(others).sum(axis=1)
        mean = np.where(n > 0, np.nansum(others, axis=1) / np.maximum(n, 1), -np.inf)
        i = int(np.argmax(mean if by == "kappa" else f1_of(counts.sum(axis=1) - counts[:, j])))
        flags[v] = np.unpackbits(done[j][1][i])[: len(jobs[v][0])].astype(bool)
        chosen[v] = COMBOS[i]
    return flags, chosen


def _usual(chosen: dict[str, dict]) -> dict:
    """The combination chosen for most videos, and for how many."""
    names = [json.dumps(c) for c in chosen.values()]
    top = max(sorted(set(names)), key=names.count)
    return {**json.loads(top), "videos": names.count(top), "of": len(names)}


def sturman_tidied(tool: str, protocol: str, test: str, behaviours: list[str], pool: ProcessPoolExecutor) -> dict | None:
    folder = _folder(tool) / protocol
    vids = [v for v in json.loads((common.INPUTS / "manifest.json").read_text())["tests"][test]
            if (folder / f"{v}.npz").exists()]
    if len(vids) < 3:
        return None
    detected: dict = {v: {} for v in vids}
    usual = {}
    for b in behaviours:
        key = b.replace(" ", "_")
        jobs = {}
        for v in vids:
            inp, pred = _inputs(test, v), _load(folder / f"{v}.npz")
            if f"p_{key}" not in pred:
                return None
            jobs[v] = (inp["time_s"], pred[f"p_{key}"].astype(float), inp[f"label_{key}"], inp["labelled"])
        flags, chosen = tidied(jobs, pool)
        usual[b] = _usual(chosen)
        for v in vids:
            detected[v][b] = (jobs[v][0], flags[v])
    out = common.OUT / "tidied" / tool / protocol  # for the report's strips
    out.mkdir(parents=True, exist_ok=True)
    for v in vids:
        np.savez_compressed(out / f"{v}.npz", **{b.replace(" ", "_"): f for b, (_, f) in detected[v].items()})
    table = common.score_sturman(test, detected)
    return {b: {**table[b], "videos_predicted": len(vids), "usual_tidying": usual[b]} for b in behaviours if b in table}


def curve_tidied(tool: str, pool: ProcessPoolExecutor) -> dict | None:
    """The learning curve with each test video's tidying chosen on the 16 test videos of the other folds, at the same
    number of training videos."""
    splits = json.loads((common.INPUTS / "curve_splits.json").read_text())
    summary: dict = {b: {} for b in common.TARGETS["oft"]}
    for n in (1, 2, 4, 8, 16):
        for b in common.TARGETS["oft"]:
            jobs, fold = {}, {}
            for s in splits:
                for v in s["test"]:
                    p = _folder(tool) / "curve" / f"f{s['fold']}_n{n}" / f"{v}.npz"
                    if s["videos"] == n and p.exists():
                        inp, pred = _inputs("oft", v), _load(p)
                        if f"p_{b}" not in pred:
                            return None
                        jobs[v] = (inp["time_s"], pred[f"p_{b}"].astype(float), inp[f"label_{b}"], inp["labelled"])
                        fold[v] = s["fold"]
            if not jobs:
                continue
            done = dict(zip(jobs, pool.map(_tidy_one, jobs.values()), strict=True))
            per_fold, each = [], {}
            for f in sorted(set(fold.values())):
                others = np.stack([done[v][0] for v in jobs if fold[v] != f], axis=1)
                known = np.isfinite(others).sum(axis=1)
                i = int(np.argmax(np.where(known > 0, np.nansum(others, axis=1) / np.maximum(known, 1), -np.inf)))
                ks = [done[v][0][i] for v in jobs if fold[v] == f]
                each |= {v: round(float(done[v][0][i]), 4) for v in jobs if fold[v] == f}
                if np.isfinite(ks).any():
                    per_fold.append(float(np.nanmean(ks)))
            summary[b][n] = {"kappa": round(float(np.mean(per_fold)), 3), "folds": len(per_fold), "videos": each}
    return {"summary": summary} if any(summary.values()) else None


def calms21_tidied(tool: str, pool: ProcessPoolExecutor, by: str = "f1") -> dict | None:
    files = sorted((_folder(tool) / "calms21").glob("*.npz"))
    if not files:
        return None
    pred = {p.stem: _load(p) for p in files}
    truth = {p.stem: np.load(p)["annotations"] for p in common.calms_videos("test")}
    out: dict = {v: {} for v in pred}
    usual, per_video = {}, {}
    for b, code in common.CALMS_BEHAVIOURS.items():
        if any(f"p_{b}" not in d for d in pred.values()):
            return None
        jobs = {v: (np.arange(len(truth[v])) / common.CALMS_FPS, d[f"p_{b}"].astype(float), truth[v] == code,
                    np.ones(len(truth[v]), bool)) for v, d in pred.items()}
        flags, chosen = tidied(jobs, pool, by)
        usual[b] = _usual(chosen)
        per_video[b] = {}
        for v in pred:
            out[v][b] = f = flags[v]
            t = jobs[v][2]
            per_video[b][v] = [int((f & t).sum()), int((f & ~t).sum()), int((~f & t).sum())]
    return {**common.score_calms(out), "videos_predicted": len(pred), "usual_tidying": usual, "chosen_by": by,
            "frames_right_wrong_missed": per_video}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("tool")
    ap.add_argument("--processes", type=int, default=4)
    args = ap.parse_args()
    tool = args.tool
    res: dict = {"tool": tool}
    if (_folder(tool) / "settings.json").exists():
        res["settings"] = json.loads((_folder(tool) / "settings.json").read_text())
    res["lovo_oft"] = sturman_table(tool, "lovo_oft", "oft", common.TARGETS["oft"])
    res["lovo_epm"] = sturman_table(tool, "lovo_epm", "epm", common.TARGETS["epm"])
    res["curve_oft"] = curve(tool)
    res["transfer"] = {f"{a}->{b}": sturman_table(tool, f"transfer_{a}_{b}", b, ["Rearing", "Grooming"])
                       for a, b in (("oft", "epm"), ("epm", "oft"))}
    res["calms21"] = calms21(tool)
    with ProcessPoolExecutor(args.processes) as pool:
        res["lovo_oft_tidied"] = sturman_tidied(tool, "lovo_oft", "oft", common.TARGETS["oft"], pool)
        res["lovo_epm_tidied"] = sturman_tidied(tool, "lovo_epm", "epm", common.TARGETS["epm"], pool)
        res["curve_oft_tidied"] = curve_tidied(tool, pool)
        res["calms21_tidied"] = calms21_tidied(tool, pool)
        old = calms21_tidied(tool, pool, "kappa")
        if old:
            res["calms21_tidied"]["by_mean_kappa"] = {k: old[k] for k in (*common.CALMS_BEHAVIOURS, "macro_frame_f1")}
    common.RESULTS.mkdir(parents=True, exist_ok=True)
    (common.RESULTS / f"{tool}.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    for k in ("lovo_oft", "lovo_epm"):
        for b, t in (res[k] or {}).items():
            same = (res[f"{k}_tidied"] or {}).get(b)
            print(f"{k} {b}: kappa {t['kappa_software']['mean']}, with the same tidying "
                  f"{same['kappa_software']['mean'] if same else '-'} (people {t['kappa_people']['mean']})")
    for k in ("calms21", "calms21_tidied"):
        if res[k]:
            print(k, {b: res[k][b]["frame_f1"] for b in common.CALMS_BEHAVIOURS}, res[k]["macro_frame_f1"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
