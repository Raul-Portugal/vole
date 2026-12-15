"""Score one tool's predictions, every protocol, the same way for every tool (docs/BH-COMPARE.md).

    uv run python eval/tools/bh_compare/score.py TOOL      # eval/out/bh_compare/preds/TOOL -> eval/results/bh_compare/TOOL.json

Predictions: `eval/out/bh_compare/preds/<tool>/<protocol>/<video>.npz`, one bool array per behaviour on the
input's rows (PROTOCOL.md). Sturman: bouts in seconds from the rows, judged by `behaviour_sturman.agreement_table`
against each person beside the people's own agreement; the learning curve: kappa per test video against the
people's majority inside the stretch they all scored, averaged over the four test videos, then over folds.
CalMS21: frame F1 on the test set as the dataset's paper computes it.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

from vole.behaviour.bouts import moment_kappa  # noqa: E402

PREDS = common.OUT / "preds"
NAME = {"Head_Dip": "Head Dip"}
VARIANTS = {"simba_bp8": ("simba", "_bp8")}  # a tool's second way of running, kept inside its folder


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


def main() -> int:
    tool = sys.argv[1]
    res: dict = {"tool": tool}
    if (_folder(tool) / "settings.json").exists():
        res["settings"] = json.loads((_folder(tool) / "settings.json").read_text())
    res["lovo_oft"] = sturman_table(tool, "lovo_oft", "oft", common.TARGETS["oft"])
    res["lovo_epm"] = sturman_table(tool, "lovo_epm", "epm", common.TARGETS["epm"])
    res["curve_oft"] = curve(tool)
    res["transfer"] = {f"{a}->{b}": sturman_table(tool, f"transfer_{a}_{b}", b, ["Rearing", "Grooming"])
                       for a, b in (("oft", "epm"), ("epm", "oft"))}
    res["calms21"] = calms21(tool)
    common.RESULTS.mkdir(parents=True, exist_ok=True)
    (common.RESULTS / f"{tool}.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    for k in ("lovo_oft", "lovo_epm"):
        for b, t in (res[k] or {}).items():
            print(f"{k} {b}: kappa {t['kappa_software']['mean']} (people {t['kappa_people']['mean']})")
    if res["calms21"]:
        print("calms21", {b: res["calms21"][b]["frame_f1"] for b in common.CALMS_BEHAVIOURS}, res["calms21"]["macro_frame_f1"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
