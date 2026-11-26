"""D-bar 4: does a known drug effect show in the syllables, and do random splits of like animals stay quiet?
(docs/PARITY.md)

    uv run python eval/tools/parity/syllables_diazepam.py export          # pose points to DeepLabCut-style CSVs
    uv run python eval/tools/parity/syllables_diazepam.py vole [--fits 5] [--states 20 --name _k20]  # Vole's syllables
    uv run python eval/tools/parity/syllables_diazepam.py kpms [--seeds 3] # keypoint-MoSeq (eval/envs/kpms, CPU)
    uv run python eval/tools/parity/syllables_diazepam.py score DIR [DIR ...]

The Bohacek lab's diazepam open field (``eval/tools/diazepam.py``; 32 mice, 8 each after saline, 1, 2, 3 mg/kg),
first 10 minutes, points from a Vole pose model run by ``diazepam.py pose`` (into ``eval/out/diazepam_pose/``).
The same 11 body points as on Sturman's open field, in TopViewMouse names. Both tools get the same points at the
video's frames (30 per second); keypoint-MoSeq gets the stickiness that gave about 0.5 s syllables on Sturman.

``score`` compares groups animal by animal exactly as ``diazepam.py discover`` does for Vole's window patterns
(``vole.behaviour.discover.compare_groups``: share of time per syllable, transitions overall, permutation tests),
and counts false alarms on 40 random halves of the saline animals. Writes
``eval/results/parity/syllables_diazepam.json``.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "eval" / "tools"))
sys.path.insert(0, str(HERE))

POINTS = ["nose", "head_midpoint", "neck", "left_ear", "right_ear", "mouse_center", "left_midside",
          "right_midside", "left_hip", "right_hip", "tail_base"]  # Sturman's 11 (kpms_sturman.BODY), TVM names
POSE = REPO / "eval" / "out" / "diazepam_pose"
CSV_DIR = REPO / "eval" / "out" / "parity" / "diazepam_points"
VOLE_OUT = REPO / "eval" / "out" / "parity" / "syllables_diazepam"
KPMS_OUT = REPO / "eval" / "out" / "parity" / "kpms_diazepam"
MINUTES = 10.0


def _videos() -> list[tuple[str, str]]:
    from diazepam import metadata

    return [(Path(m["video"]).stem, f"{m['dose']:g} mg/kg") for m in metadata()]


def _points(stem: str):  # noqa: ANN202
    from vole.tracks import load_tracks

    tr = load_tracks(POSE / f"{stem}.vole-tracks.nc")
    keep = tr.time_s <= MINUTES * 60.0
    names = [p if p in tr.keypoints else f"pose_{p}" for p in POINTS]
    idx = [tr.keypoint_index(n) for n in names]
    p = tr.position[keep, 0][:, idx].astype(float)
    c = np.nan_to_num(tr.confidence[keep, 0][:, idx].astype(float), nan=0.0)
    return tr.time_s[keep], p, c


def export() -> None:
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    for stem, _ in _videos():
        _, p, c = _points(stem)
        rows = [["scorer"] + ["vole"] * 3 * len(POINTS), ["bodyparts"] + [q for q in POINTS for _ in range(3)],
                ["coords"] + ["x", "y", "likelihood"] * len(POINTS)]
        for t in range(len(p)):
            r = [str(t)]
            for k in range(len(POINTS)):
                x, y = p[t, k]
                r += (["", "", "0"] if not np.isfinite(x) else [f"{x:.2f}", f"{y:.2f}", f"{c[t, k]:.3f}"])
            rows.append(r)
        with open(CSV_DIR / f"{stem}.csv", "w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerows(rows)
        print(stem, len(p), "frames", flush=True)


def vole(fits: int, states: int = 50, name: str = "") -> None:
    from vole.behaviour.syllables import SyllableInput, SyllableSettings, find_syllables

    inputs = {}
    for stem, _ in _videos():
        t, p, c = _points(stem)
        inputs[stem] = SyllableInput(p, c, t, POINTS, ["nose", "head_midpoint"], ["tail_base"])
    fps = 1.0 / float(np.median(np.diff(next(iter(inputs.values())).time_s)))
    s = SyllableSettings(rate_hz=round(fps, 3), n_fits=fits, n_states=states)
    out_dir = VOLE_OUT.with_name(VOLE_OUT.name + name)
    t0 = time.perf_counter()
    res = find_syllables(inputs, s, progress=lambda i, n: print(f"fit {i}/{n}", flush=True))
    out_dir.mkdir(parents=True, exist_ok=True)
    for stem, inp in inputs.items():
        g = res.times[stem]
        idx = np.clip(np.searchsorted(g, inp.time_s - 0.5 / s.rate_hz), 0, len(g) - 1)
        lab = res.labels[stem][idx]
        np.savetxt(out_dir / f"{stem}.csv", np.c_[np.arange(len(lab)), lab], fmt="%d", delimiter=",",
                   header="frame,syllable", comments="")
    summary = {"tool": "vole.behaviour.syllables", "n_states": states, "rate_hz": s.rate_hz, "kappa": res.stickiness,
               "latent_dim": res.dims, "median_duration_s": res.median_duration_s,
               "n_syllables_above_0.5pct": res.n_syllables, "fitting_time_s": round(time.perf_counter() - t0, 1),
               "agreement_between_fits_ari": res.agreement_between_fits_ari}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
    print(json.dumps(summary, default=float))


def kpms(seeds: int, kappa: float, ar_kappa: float) -> None:
    py = REPO / "eval" / "envs" / "kpms" / "Scripts" / "python.exe"
    csvs = sorted(CSV_DIR.glob("*.csv"))
    cmd = [str(py), str(HERE / "kpms_fit.py"), "--input", *map(str, csvs), "--bodyparts", ",".join(POINTS),
           "--anterior", "nose,head_midpoint", "--posterior", "tail_base", "--fps", "30", "--kappa", str(kappa),
           "--ar-kappa", str(ar_kappa), "--jitter", "1e-2", "--parallel-message-passing", "off",
           "--seeds", str(seeds), "--ar-iters", "50", "--full-iters", "100", "--out", str(KPMS_OUT)]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


class _Groups:
    """Syllables per animal in the shape ``compare_groups`` reads (usage and transitions; -1 moments left out)."""

    def __init__(self, labels: dict[str, np.ndarray]) -> None:
        self.subjects = list(labels)
        used = np.concatenate([v[v >= 0] for v in labels.values()])
        names = np.unique(used)
        self.n_patterns = len(names)
        pos = {int(n): i for i, n in enumerate(names)}
        self.labels = {k: np.array([pos.get(int(x), -1) for x in v]) for k, v in labels.items()}

    def usage(self, k: str) -> np.ndarray:
        lab = self.labels[k][self.labels[k] >= 0]
        return np.bincount(lab, minlength=self.n_patterns) / max(len(lab), 1)

    def transitions(self, k: str) -> np.ndarray:
        lab = self.labels[k]
        out = np.zeros((self.n_patterns, self.n_patterns))
        ch = (lab[1:] != lab[:-1]) & (lab[1:] >= 0) & (lab[:-1] >= 0)
        np.add.at(out, (lab[:-1][ch], lab[1:][ch]), 1)
        return out


def score(dirs: list[str]) -> None:
    from vole.behaviour.discover import compare_groups

    vids = _videos()
    groups = dict(vids)
    out = {"minutes": MINUTES, "points": POINTS, "results": {}}
    dest = REPO / "eval" / "results" / "parity" / "syllables_diazepam.json"
    if dest.exists():
        out["results"] = json.loads(dest.read_text(encoding="utf-8")).get("results", {})
    for d in map(Path, dirs):
        summ = json.loads((d / "summary.json").read_text(encoding="utf-8"))
        seeds = sorted({p.stem.split("__")[1] for p in d.glob("*__seed*.csv")})
        best = summ.get("best_model")
        files = {s: f"{{}}__{s}.csv" for s in seeds} or {"best": "{}.csv"}
        res_d: dict = {"tool": summ.get("tool"), "median_duration_s": summ.get("median_duration_s"),
                       "best_model": best, "fits": {}}
        for s, path in files.items():
            labels = {v: np.loadtxt(d / path.format(v), delimiter=",", skiprows=1, dtype=int)[:, 1] for v, _ in vids}
            res = _Groups(labels)
            r: dict = {"syllables": res.n_patterns}
            sal3 = {v: g for v, g in groups.items() if g in ("0 mg/kg", "3 mg/kg")}
            c = compare_groups(res, sal3, permutations=2000, seed=0)
            r["saline_vs_3mg"] = {"overall_p": c["overall"]["p"],
                                  "syllables_q_below_0.05": sum(1 for p in c["patterns"] if p["q"] < 0.05),
                                  "largest_abs_hedges_g": round(max(abs(p["hedges_g"]) for p in c["patterns"]
                                                                    if np.isfinite(p["hedges_g"])), 3)}
            c4 = compare_groups(res, groups, permutations=2000, seed=0)
            r["all_four_doses"] = {"overall_p": c4["overall"]["p"],
                                   "syllables_q_below_0.05": sum(1 for p in c4["patterns"] if p["q"] < 0.05)}
            rng = np.random.default_rng(0)
            controls = [v for v, g in groups.items() if g == "0 mg/kg"]
            fp = 0
            trials = 40
            for _ in range(trials):
                perm = rng.permutation(controls)
                g = {v: ("A" if k < 4 else "B") for k, v in enumerate(perm)}
                fp += compare_groups(res, g, permutations=200, seed=int(rng.integers(1 << 30)))["overall"]["p"] < 0.05
            r["shuffled_saline_only"] = {"trials": trials, "overall_p_below_0.05": fp}
            res_d["fits"][s] = r
            print(d.name, s, json.dumps(r), flush=True)
        out["results"][d.name] = res_d
    vole_rec = REPO / "eval" / "results" / "discover" / "diazepam.json"
    if vole_rec.exists():
        v = json.loads(vole_rec.read_text(encoding="utf-8"))
        out["vole_window_patterns_recorded"] = {"saline_vs_3mg_overall_p": v["saline vs 3 mg/kg"]["overall"]["p"],
                                                "all_four_doses_overall_p": v["all four doses"]["overall"]["p"],
                                                "shuffled_saline_only": v.get("shuffled_saline_only")}
    dest.write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("export", "vole", "kpms", "score"))
    ap.add_argument("dirs", nargs="*")
    ap.add_argument("--fits", type=int, default=5)
    ap.add_argument("--states", type=int, default=50, help="Vole's upper bound on syllables")
    ap.add_argument("--name", default="", help="suffix of Vole's output folder (e.g. _k20)")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--kappa", type=float, default=2.32e3)
    ap.add_argument("--ar-kappa", type=float, default=2.32e6)
    a = ap.parse_args()
    if a.what == "export":
        export()
    elif a.what == "vole":
        vole(a.fits, a.states, a.name)
    elif a.what == "kpms":
        kpms(a.seeds, a.kappa, a.ar_kappa)
    else:
        score(a.dirs or [str(VOLE_OUT), str(KPMS_OUT)])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
