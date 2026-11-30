"""D-bar 4, the replication: the syllable default chosen on diazepam and Sturman, on a set it was not chosen on.
(docs/PARITY.md)

    uv run python eval/tools/parity/syllables_yohimbine.py vole [--fits 5] [--states 20] [--name _k20]
    uv run python eval/tools/parity/syllables_yohimbine.py score DIR [DIR ...]

The Bohacek lab's yohimbine open field (Zenodo 8188683, CC BY 4.0; ``eval/data/bohacek_8188683/``): 32 mice, 8 each
after vehicle and 1, 3 and 6 mg/kg, with the lab's own DeepLabCut points (Sturman's 13 points; no videos in the
record, so the points are theirs, not Vole's). The same protocol as ``syllables_diazepam.py``: the first 10 minutes,
the same 11 body points, time from the row number at 30 frames per second (the record gives no timestamps; 53,957
rows for a 30-minute test), groups compared animal by animal with ``vole.behaviour.discover.compare_groups``
(usage and transitions, permutation tests), false alarms on 40 random 4-against-4 splits of the vehicle mice.
Writes ``eval/results/parity/syllables_yohimbine.json``.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(HERE))

DATA = REPO / "eval" / "data" / "bohacek_8188683"
OUT = REPO / "eval" / "out" / "parity" / "syllables_yohimbine"
FPS = 30.0
MINUTES = 10.0
# Sturman's names to TopViewMouse's (corpus.py), the 11 body points of the diazepam test
NAMES = {"nose": "nose", "headcentre": "head_midpoint", "neck": "neck", "earl": "left_ear", "earr": "right_ear",
         "bodycentre": "mouse_center", "bcl": "left_midside", "bcr": "right_midside", "hipl": "left_hip",
         "hipr": "right_hip", "tailbase": "tail_base"}
POINTS = list(NAMES.values())


def animals() -> list[tuple[str, str, str]]:
    """(animal, DeepLabCut file, group) for the 32 mice."""
    with open(DATA / "METADATA_ROCHE.csv", encoding="utf-8-sig") as fh:
        rows = list(csv.reader(fh, delimiter=";"))[1:]
    return [(r[0], r[1], "vehicle" if r[2] == "Control" else f"{float(r[3]):g} mg/kg") for r in rows if r]


def points(z: zipfile.ZipFile, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    member = next(n for n in z.namelist() if n.endswith("/" + name))
    lines = z.read(member).decode("utf-8").splitlines()
    parts = lines[1].split(",")
    rows = np.loadtxt(io.StringIO("\n".join(lines[3:])), delimiter=",")
    n = int(round(MINUTES * 60 * FPS))
    rows = rows[:n]
    p = np.full((len(rows), len(NAMES), 2), np.nan)
    c = np.zeros((len(rows), len(NAMES)))
    for k, src in enumerate(NAMES):
        j = parts.index(src)  # x column; y and likelihood follow
        p[:, k, 0], p[:, k, 1], c[:, k] = rows[:, j], rows[:, j + 1], rows[:, j + 2]
    return rows[:, 0] / FPS, p, c


def vole(fits: int, states: int, name: str) -> None:
    from vole.behaviour.syllables import SyllableInput, SyllableSettings, find_syllables

    inputs = {}
    with zipfile.ZipFile(DATA / "data.zip") as z:
        for animal, dlc, _g in animals():
            t, p, c = points(z, dlc)
            inputs[animal] = SyllableInput(p, c, t, POINTS, ["nose", "head_midpoint"], ["tail_base"])
    s = SyllableSettings(rate_hz=FPS, n_fits=fits, n_states=states)
    out_dir = OUT.with_name(OUT.name + name)
    t0 = time.perf_counter()
    res = find_syllables(inputs, s, progress=lambda i, n: print(f"fit {i}/{n}", flush=True))
    out_dir.mkdir(parents=True, exist_ok=True)
    for animal, inp in inputs.items():
        g = res.times[animal]
        idx = np.clip(np.searchsorted(g, inp.time_s - 0.5 / s.rate_hz), 0, len(g) - 1)
        lab = res.labels[animal][idx]
        np.savetxt(out_dir / f"{animal}.csv", np.c_[np.arange(len(lab)), lab], fmt="%d", delimiter=",",
                   header="frame,syllable", comments="")
    summary = {"tool": "vole.behaviour.syllables", "n_states": states, "rate_hz": s.rate_hz,
               "kappa": res.stickiness, "latent_dim": res.dims, "median_duration_s": res.median_duration_s,
               "n_syllables_above_0.5pct": res.n_syllables, "fitting_time_s": round(time.perf_counter() - t0, 1),
               "agreement_between_fits_ari": res.agreement_between_fits_ari}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
    print(json.dumps(summary, default=float))


def score(dirs: list[str]) -> None:
    from syllables_diazepam import _Groups

    from vole.behaviour.discover import compare_groups

    groups = {a: g for a, _f, g in animals()}
    dest = REPO / "eval" / "results" / "parity" / "syllables_yohimbine.json"
    out = json.loads(dest.read_text(encoding="utf-8")) if dest.exists() else {}
    out.update({"minutes": MINUTES, "points": POINTS, "points_from": "the lab's DeepLabCut (Zenodo 8188683)"})
    out.setdefault("results", {})
    for d in map(Path, dirs):
        summ = json.loads((d / "summary.json").read_text(encoding="utf-8"))
        labels = {a: np.loadtxt(d / f"{a}.csv", delimiter=",", skiprows=1, dtype=int)[:, 1] for a in groups}
        res = _Groups(labels)
        r: dict = {"summary": summ, "syllables": res.n_patterns}
        for high in ("6 mg/kg", "3 mg/kg"):
            pair = {a: g for a, g in groups.items() if g in ("vehicle", high)}
            c = compare_groups(res, pair, permutations=2000, seed=0)
            r[f"vehicle_vs_{high.split()[0]}mg"] = {
                "overall_p": c["overall"]["p"], "syllables_q_below_0.05": sum(1 for p in c["patterns"] if p["q"] < 0.05)}
        c4 = compare_groups(res, groups, permutations=2000, seed=0)
        r["all_four_groups"] = {"overall_p": c4["overall"]["p"],
                                "syllables_q_below_0.05": sum(1 for p in c4["patterns"] if p["q"] < 0.05)}
        rng = np.random.default_rng(0)
        controls = [a for a, g in groups.items() if g == "vehicle"]
        fp, trials = 0, 40
        for _ in range(trials):
            perm = rng.permutation(controls)
            g = {a: ("A" if k < 4 else "B") for k, a in enumerate(perm)}
            fp += compare_groups(res, g, permutations=200, seed=int(rng.integers(1 << 30)))["overall"]["p"] < 0.05
        r["shuffled_vehicle_only"] = {"trials": trials, "overall_p_below_0.05": int(fp)}
        out["results"][d.name] = r
        print(d.name, json.dumps({k: v for k, v in r.items() if k != "summary"}), flush=True)
    dest.write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("vole", "score"))
    ap.add_argument("dirs", nargs="*")
    ap.add_argument("--fits", type=int, default=5)
    ap.add_argument("--states", type=int, default=20)
    ap.add_argument("--name", default="_k20")
    a = ap.parse_args()
    if a.what == "vole":
        vole(a.fits, a.states, a.name)
    else:
        score(a.dirs or [str(OUT.with_name(OUT.name + "_k20"))])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
