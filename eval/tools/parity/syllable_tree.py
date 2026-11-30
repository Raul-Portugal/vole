"""Merging syllables into coarser actions (docs/PARITY.md section 12, bar M2): does a tree help?

    uv run python eval/tools/parity/syllable_tree.py [--method transitions|posture] [--out NAME]

Reads the 20-state syllables already fitted (``syllables_sturman.py --states 20``, ``syllables_diazepam.py vole
--states 20 --name _k20``, ``syllables_yohimbine.py vole``). Builds a tree of syllables without any labels:

* ``transitions`` (VAME's communities, B-SOiD's grouping by what follows what; from the papers): the two groups that
  most often follow each other (symmetrised share of each group's changes going to the other) are merged, repeatedly.
* ``posture``: average-linkage clustering of the syllables' mean body-aligned pose and speed (keypoint-MoSeq's
  dendrogram, which uses the syllables' mean trajectories; here the mean of a few plain features per syllable).

Cut at 2-19 actions: agreement with Sturman's raters (NMI, AMI; supported rearing, unsupported rearing, grooming,
none), the number chosen on half of the videos and judged on the other half; and the drug effects with the same
group tests as before (diazepam saline against 3 mg/kg; yohimbine vehicle against 6 and 3 mg/kg; random halves of
the controls for false alarms). Result: ``eval/results/parity/syllable_tree_<method>.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "eval" / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

OUT = REPO / "eval" / "out" / "parity"


def load(dir_: Path, names: list[str] | None = None) -> dict[str, np.ndarray]:
    files = sorted(dir_.glob("*.csv")) if names is None else [dir_ / f"{n}.csv" for n in names]
    return {f.stem: np.loadtxt(f, delimiter=",", skiprows=1, dtype=int)[:, 1] for f in files if "__" not in f.stem}


def transition_tree(labels: dict[str, np.ndarray], n: int) -> list[list[int]]:
    """Merges, from ``n`` singletons to one group: the list of partitions (each a group id per syllable), finest
    first."""
    t = np.zeros((n, n))
    for lab in labels.values():
        ch = (lab[1:] != lab[:-1]) & (lab[1:] >= 0) & (lab[:-1] >= 0)
        np.add.at(t, (lab[:-1][ch], lab[1:][ch]), 1)
    groups = [[i] for i in range(n)]
    parts = []
    while True:
        part = [0] * n
        for g, members in enumerate(groups):
            for i in members:
                part[i] = g
        parts.append(part)
        if len(groups) == 1:
            return parts
        m = len(groups)
        c = np.array([[t[np.ix_(a, b)].sum() for b in groups] for a in groups])
        out = c.sum(1) - np.diag(c)  # changes leaving each group
        best, pair = -1.0, (0, 1)
        for i in range(m):
            for j in range(i + 1, m):
                s = 0.5 * (c[i, j] / max(out[i], 1) + c[j, i] / max(out[j], 1))
                if s > best:
                    best, pair = s, (i, j)
        i, j = pair
        groups[i] = groups[i] + groups[j]
        del groups[j]


def posture_tree(features: np.ndarray) -> list[list[int]]:
    """Average-linkage tree of the syllables' standardised mean features; partitions finest first."""
    from scipy.cluster.hierarchy import fcluster, linkage

    f = (features - features.mean(0)) / np.maximum(features.std(0), 1e-9)
    z = linkage(f, "average")
    n = len(f)
    return [list(fcluster(z, k, "maxclust") - 1) for k in range(n, 0, -1)]


def syllable_features(set_name: str, labels: dict[str, np.ndarray], n: int) -> np.ndarray:
    """Mean plain features per syllable from the points the syllables were fitted on: body length, nose height
    off the axis (head turn), speed of the body centre, change of length, in body lengths."""
    pts = _points(set_name)
    sums = np.zeros((n, 4))
    cnt = np.zeros(n)
    for k, lab in labels.items():
        if k not in pts:
            continue
        nose, tail, t = pts[k]
        m = min(len(lab), len(nose))
        nose, tail, lab, t = nose[:m], tail[:m], lab[:m], t[:m]
        L = np.nanmedian(np.linalg.norm(nose - tail, axis=1))
        c = (nose + tail) / 2
        d = nose - tail
        ln = np.linalg.norm(d, axis=1) / L
        dt = np.gradient(t)
        speed = np.linalg.norm(np.gradient(c, axis=0), axis=1) / dt / L
        head = np.abs(np.gradient(np.unwrap(np.arctan2(d[:, 1], d[:, 0])))) / dt
        dlen = np.abs(np.gradient(ln)) / dt
        f = np.stack([ln, speed, head, dlen], 1)
        ok = (lab >= 0) & np.isfinite(f).all(1)
        np.add.at(sums, lab[ok], f[ok])
        np.add.at(cnt, lab[ok], 1)
    return sums / np.maximum(cnt, 1)[:, None]


def _points(set_name: str) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Nose and tail base per frame of each video the syllables were fitted on, with times."""
    out = {}
    if set_name == "sturman":
        from pseudo import read_dlc_output
        from syllables_sturman import frame_rows

        for csv in sorted((REPO / "eval" / "data" / "sturman_dlc" / "OFT").glob("*.csv")):
            pts, nrow = read_dlc_output(csv.read_text(encoding="utf-8", errors="replace"))
            tr, rows = frame_rows(csv.stem)
            rows = np.clip(rows, 0, nrow - 1)
            out[csv.stem] = (pts["nose"][rows, :2], pts["tailbase"][rows, :2], tr.time_s)
    elif set_name == "diazepam":
        from syllables_diazepam import POINTS as DZ
        from syllables_diazepam import _points as dz_points
        from syllables_diazepam import _videos

        for v, _g in _videos():
            t, p, _c = dz_points(v)
            out[v] = (p[:, DZ.index("nose")], p[:, DZ.index("tail_base")], t)
    else:
        import zipfile

        from syllables_yohimbine import DATA, POINTS, animals, points

        with zipfile.ZipFile(DATA / "data.zip") as z:
            for a, f, _g in animals():
                t, p, _c = points(z, f)
                out[a] = (p[:, POINTS.index("nose")], p[:, POINTS.index("tail_base")], t)
    return out


def rater_moments(labels: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Per Sturman video: syllable and the raters' majority behaviour on a 0.1 s grid over the raters' span."""
    from behaviour_sturman import load_labels
    from discover_sturman import BEHAVIOURS
    from syllables_sturman import frame_rows

    from vole.behaviour.bouts import flags_from_bouts

    rl = load_labels("oft")
    zs, ys = {}, {}
    for vid in sorted(rl):
        tr, _rows = frame_rows(vid)
        t0, t1 = rl[vid]["span"]
        grid = np.arange(np.ceil(t0 * 10) / 10, t1, 0.1)
        idx = np.clip(np.searchsorted(tr.time_s, grid), 0, len(tr.time_s) - 1)
        votes = {b: sum(flags_from_bouts(grid, r.get(b, [])).astype(int) for r in rl[vid]["raters"].values()) >= 2
                 for b in BEHAVIOURS}
        y = np.full(len(grid), "none", dtype=object)
        for b in BEHAVIOURS:
            y[votes[b]] = b
        zs[vid], ys[vid] = labels[vid][idx], y.astype(str)
    return zs, ys


def agreement(zs: dict, ys: dict, part: list[int], vids: list[str]) -> dict:
    from discover_sturman import nmi
    from sklearn.metrics import adjusted_mutual_info_score

    p = np.asarray(part)
    z = np.concatenate([zs[v] for v in vids])
    y = np.concatenate([ys[v] for v in vids])
    ok = z >= 0
    a = p[z[ok]].astype(str)
    return {"nmi": round(nmi(a, y[ok]), 4), "ami": round(float(adjusted_mutual_info_score(y[ok], a)), 4)}


def drug(labels: dict[str, np.ndarray], part: list[int], groups: dict[str, str], pairs: list[tuple[str, str]],
         control: str) -> dict:
    from syllables_diazepam import _Groups

    from vole.behaviour.discover import compare_groups

    p = np.asarray(part)
    mapped = {k: np.where(v >= 0, p[np.clip(v, 0, None)], -1) for k, v in labels.items() if k in groups}
    res = _Groups(mapped)
    out = {"actions": res.n_patterns}
    for a, b in pairs:
        sel = {k: g for k, g in groups.items() if g in (a, b)}
        c = compare_groups(res, sel, permutations=2000, seed=0)
        out[f"{a} vs {b}"] = {"overall_p": c["overall"]["p"],
                              "q_below_0.05": sum(1 for x in c["patterns"] if x["q"] < 0.05)}
    rng = np.random.default_rng(0)
    ctl = [k for k, g in groups.items() if g == control]
    fp = 0
    for _ in range(40):
        perm = rng.permutation(ctl)
        g = {k: ("A" if i < len(ctl) // 2 else "B") for i, k in enumerate(perm)}
        fp += compare_groups(res, g, permutations=200, seed=int(rng.integers(1 << 30)))["overall"]["p"] < 0.05
    out["false_alarms_of_40"] = int(fp)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="transitions", choices=("transitions", "posture"))
    ap.add_argument("--cuts", default="2,3,4,5,6,8,10,12,15,full")
    a = ap.parse_args()
    from syllables_diazepam import _videos
    from syllables_yohimbine import animals

    sets = {
        "sturman": load(OUT / "syllables_sturman_k20"),
        "diazepam": load(OUT / "syllables_diazepam_k20"),
        "yohimbine": load(OUT / "syllables_yohimbine_k20"),
    }
    result: dict = {"method": a.method, "sets": {}}
    for name, labels in sets.items():
        n = int(max(v.max() for v in labels.values())) + 1
        parts = (transition_tree(labels, n) if a.method == "transitions"
                 else posture_tree(syllable_features(name, labels, n)))
        by_k = {len(set(p)): p for p in parts}
        cuts = [n if c == "full" else int(c) for c in a.cuts.split(",")]
        cuts = [c for c in cuts if c in by_k]
        r: dict = {"syllables": n, "cuts": {}}
        if name == "sturman":
            zs, ys = rater_moments(labels)
            vids = sorted(zs)
            half_a, half_b = vids[0::2], vids[1::2]
            for c in cuts:
                r["cuts"][c] = {"all": agreement(zs, ys, by_k[c], vids), "half_a": agreement(zs, ys, by_k[c], half_a),
                                "half_b": agreement(zs, ys, by_k[c], half_b), "partition": by_k[c]}
            pick = max(cuts, key=lambda c: r["cuts"][c]["half_a"]["nmi"])
            r["chosen_on_half_a"] = {"actions": pick, "half_b": r["cuts"][pick]["half_b"],
                                     "full_syllables_half_b": r["cuts"][n]["half_b"]}
        elif name == "diazepam":
            groups = dict(_videos())
            for c in cuts:
                r["cuts"][c] = drug(labels, by_k[c], groups, [("0 mg/kg", "3 mg/kg")], "0 mg/kg")
                r["cuts"][c]["partition"] = by_k[c]
        else:
            groups = {k: g for k, _f, g in animals()}
            for c in cuts:
                r["cuts"][c] = drug(labels, by_k[c], groups, [("vehicle", "6 mg/kg"), ("vehicle", "3 mg/kg")],
                                    "vehicle")
                r["cuts"][c]["partition"] = by_k[c]
        result["sets"][name] = r
        for c in cuts:
            print(name, c, json.dumps({k: v for k, v in r["cuts"][c].items() if k != "partition"}), flush=True)
        if "chosen_on_half_a" in r:
            print(name, "chosen", r["chosen_on_half_a"], flush=True)
    dest = REPO / "eval" / "results" / "parity" / f"syllable_tree_{a.method}.json"
    dest.write_text(json.dumps(result, indent=1, default=float), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
