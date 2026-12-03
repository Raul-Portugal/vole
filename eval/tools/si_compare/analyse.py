"""Score every approach against the owner-validated held-out frames and measure the whole videos.

    uv run python eval/tools/si_compare/analyse.py FOLDER     # -> eval/results/si_compare/comparison.json

Inputs: ``eval/out/si_compare/common/<approach>__<video>.npz`` (``convert.py``), the held-out labels
(``eval/out/si_compare/data/test.json``), each tool's timing file.

Held-out frames: in each frame the labelled mice are paired with the approach's mice by the smallest mean distance
over their shared points (Hungarian); a pair further apart than half a body length is not a match (the mouse was
missed). Errors are per point, in video pixels and in mm (12.37 px per cm from the arena, assuming a 50 cm floor).

Whole videos, from the moment both mice are in (session 30's test start):
* both found: frames where each of the two animals has at least three of nose, ears and tail base;
* on one mouse: frames where the two animals' points are within 10 px of each other on average (two tracks on one
  mouse);
* swaps: frames where the two names fit the previous positions better crossed than kept (each animal's points
  against the last frame both were seen, within 1 s; only when the crossed fit is less than half the kept one and
  the kept one is over 30 px); a proxy, not checked against a person;
* jumps: an animal moving more than 40 px (about 3 cm, i.e. 1 m/s) from one frame to the next (the median over its
  points given in both frames);
* jitter: the median distance of the nose from the midpoint of the frames before and after it.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

REPO = Path(__file__).resolve().parents[3]
SC = REPO / "eval" / "out" / "si_compare"
COMMON = SC / "common"
RUNS = REPO / "eval" / "out" / "si_app_gpu3" / "results" / "videos"
RES = REPO / "eval" / "results" / "si_compare"
POINTS = ["nose", "left_ear", "right_ear", "tail_base"]
APPROACHES = [
    ("vole_general", "Vole", "General model (prebuilt)"),
    ("vole_taught", "Vole", "Taught on your frames"),
    ("dlc_superanimal", "DeepLabCut", "SuperAnimal-TopViewMouse (prebuilt)"),
    ("dlc_trained", "DeepLabCut", "Multi-animal, trained on your frames"),
    ("sleap_trained", "SLEAP", "Top-down, trained on your frames"),
]
PX_PER_MM = 1.2371375


def load(approach: str, stem: str) -> dict | None:
    p = COMMON / f"{approach}__{stem}.npz"
    if not p.exists():
        return None
    z = np.load(p, allow_pickle=False)
    names = [str(n) for n in z["names"]]
    idx = [names.index(k) if k in names else None for k in POINTS]
    pos = np.stack([z["pos"][:, :, i] if i is not None else np.full(z["pos"].shape[:2] + (2,), np.nan)
                    for i in idx], axis=2)
    return {"pos": pos, "names": names, "all": z["pos"], "conf": z["conf"]}


def test_score(sets: dict, test: dict, close: dict, length: float) -> dict:
    """Errors on the held-out frames for one approach. ``sets``: stem -> loaded arrays."""
    rows = []
    missed = matched = 0
    swaps = ears = 0
    for fr in test["frames"]:
        d = sets.get(fr["stem"])
        if d is None or fr["frame"] >= d["pos"].shape[0]:
            missed += len(fr["animals"])
            continue
        pred = d["pos"][fr["frame"]]  # (I, 4, 2)
        gt = np.array([[a[p] if a[p] is not None else [np.nan, np.nan] for p in POINTS] for a in fr["animals"]],
                      float)
        cost = np.full((len(gt), len(pred)), 1e6)
        for i, g in enumerate(gt):
            for j, q in enumerate(pred):
                e = np.linalg.norm(g - q, axis=1)
                if np.isfinite(e).any():
                    cost[i, j] = np.nanmean(e)
        ri, ci = linear_sum_assignment(cost)
        pairs = {i: j for i, j in zip(ri, ci, strict=False) if cost[i, j] < 0.5 * length}
        is_close = fr["frame"] in close.get(fr["stem"], [])
        for i, g in enumerate(gt):
            if i not in pairs:
                missed += 1
                for k, p in enumerate(POINTS):
                    if np.isfinite(g[k]).all():
                        rows.append({"point": p, "error": None, "close": is_close, "missed_animal": True})
                continue
            matched += 1
            q = pred[pairs[i]]
            for k, p in enumerate(POINTS):
                if not np.isfinite(g[k]).all():
                    continue
                e = float(np.linalg.norm(g[k] - q[k])) if np.isfinite(q[k]).all() else None
                rows.append({"point": p, "error": e, "close": is_close, "missed_animal": False})
            if np.isfinite(g[1:3]).all() and np.isfinite(q[1:3]).all():
                ears += 1
                kept = np.linalg.norm(g[1] - q[1]) + np.linalg.norm(g[2] - q[2])
                crossed = np.linalg.norm(g[1] - q[2]) + np.linalg.norm(g[2] - q[1])
                swaps += int(crossed < kept)

    def summ(sel: list[dict]) -> dict:
        e = np.array([r["error"] for r in sel if r["error"] is not None], float)
        n = len(sel)
        if not n:
            return {"labelled": 0}
        return {"labelled": n, "scored": int(len(e)), "not_given": n - len(e),
                "median_px": float(np.median(e)) if len(e) else None,
                "mean_px": float(np.mean(e)) if len(e) else None,
                "p90_px": float(np.percentile(e, 90)) if len(e) else None,
                # within 5 px (4 mm) and 10 px (8 mm) counted over all labelled points: a point not given fails
                "within_5px": float(np.sum(e <= 5) / n), "within_10px": float(np.sum(e <= 10) / n)}

    out = {"all": summ(rows), "mice_matched": matched, "mice_missed": missed,
           "ear_pairs": ears, "ears_swapped": swaps,
           "apart": summ([r for r in rows if not r["close"]]), "close": summ([r for r in rows if r["close"]]),
           "per_point": {p: summ([r for r in rows if r["point"] == p]) for p in POINTS},
           "rows": [[r["point"], r["error"], r["close"]] for r in rows]}
    return out


def video_measures(pos: np.ndarray, start: int, fps: float = 30.0) -> dict:
    pos = pos[start:, :2]
    n_t = len(pos)
    have = np.isfinite(pos).all(-1)  # (T, 2, 4)
    found = have.sum(-1) >= 3
    both = found.all(1)
    centre = np.nanmean(np.where(have[..., None], pos, np.nan), axis=2)  # (T, 2, 2)
    dup = np.zeros(n_t, bool)
    m = have[:, 0] & have[:, 1]
    with np.errstate(all="ignore"):
        dd = np.nanmean(np.where(m[..., None], np.linalg.norm(pos[:, 0] - pos[:, 1], axis=-1)[..., None], np.nan)[..., 0],
                        axis=1)
    dup = np.nan_to_num(dd, nan=1e9) < 10
    # swaps against the last frame where both were seen (within 1 s)
    swaps = 0
    last, last_t = None, -10**9
    for t in range(n_t):
        if not (np.isfinite(centre[t]).all() and not dup[t]):
            continue
        if last is not None and t - last_t <= fps:
            p = pos[t]
            q = pos[last_t]

            def fit(a: np.ndarray, b: np.ndarray) -> float:
                e = np.linalg.norm(a - b, axis=-1)
                return float(np.nanmean(e)) if np.isfinite(e).any() else np.nan

            kept = fit(p[0], q[0]) + fit(p[1], q[1])
            crossed = fit(p[0], q[1]) + fit(p[1], q[0])
            if np.isfinite(kept) and np.isfinite(crossed) and kept > 30 and crossed < 0.5 * kept:
                swaps += 1
        last, last_t = True, t
    # each point against itself in the next frame (a point missing in one of them does not move the animal)
    with np.errstate(all="ignore"):
        step = np.nanmedian(np.linalg.norm(np.diff(pos, axis=0), axis=-1), axis=-1)  # (T-1, 2)
    jumps = int(np.nansum(step > 40))
    nose = pos[:, :, 0]
    mid = (nose[:-2] + nose[2:]) / 2
    jit = np.linalg.norm(nose[1:-1] - mid, axis=-1)
    minutes = n_t / fps / 60
    return {"frames": int(n_t), "both_found": float(both.mean()), "on_one_mouse": float(dup.mean()),
            "swaps": swaps, "swaps_per_min": swaps / minutes, "jumps": jumps, "jumps_per_min": jumps / minutes,
            "jitter_nose_px": float(np.nanmedian(jit)) if np.isfinite(jit).any() else None}


def agreement(a: np.ndarray, b: np.ndarray, start: int) -> float | None:
    """Median nose distance between two approaches, mice paired per frame (every 10th frame)."""
    ds = []
    for t in range(start, min(len(a), len(b)), 10):
        pa, pb = a[t, :2, 0], b[t, :2, 0]
        c = np.array([[np.linalg.norm(x - y) for y in pb] for x in pa])
        if not np.isfinite(c).all():
            continue
        ri, ci = linear_sum_assignment(c)
        ds += list(c[ri, ci])
    return float(np.median(ds)) if ds else None


def main() -> int:
    folder = Path(sys.argv[1])
    stems = [v.stem for v in sorted(folder.glob("SI_Test_*.mp4"))]
    test = json.loads((SC / "data" / "test.json").read_text())
    sel = json.loads((RES / "frames.json").read_text())
    close = {Path(k).stem: v["close"] for k, v in sel["videos"].items()}
    # body length from the held-out labels (nose to tail base)
    ls = [np.linalg.norm(np.subtract(a["nose"], a["tail_base"])) for f in test["frames"] for a in f["animals"]
          if a["nose"] and a["tail_base"]]
    length = float(np.median(ls))
    starts = {}
    for s in stems:
        rec = json.loads(next(RUNS.glob(f"{s}/*_run.json")).read_text())
        starts[s] = int(np.ceil(max(a.get("trial_start_found_s") or 0 for a in rec["animals"]) * 30))
    out = {"body_length_px": length, "px_per_mm": PX_PER_MM, "test_frames": len(test["frames"]),
           "test_mice": sum(len(f["animals"]) for f in test["frames"]),
           "test_points": sum(1 for f in test["frames"] for a in f["animals"] for p in a.values() if p),
           "test_close_frames": sum(1 for f in test["frames"] if f["frame"] in close.get(f["stem"], [])),
           "train": json.loads((SC / "data" / "train.json").read_text())["frames"].__len__(),
           "starts": starts, "approaches": {}}
    loaded = {}
    for key, tool, name in APPROACHES:
        sets = {s: load(key, s) for s in stems}
        loaded[key] = sets
        if not any(sets.values()):
            continue
        r = {"tool": tool, "name": name, "points_given": sorted({n for d in sets.values() if d for n in d["names"]}),
             "test": test_score(sets, test, close, length), "videos": {}}
        for s in stems:
            if sets[s] is not None:
                r["videos"][s] = video_measures(sets[s]["pos"], starts[s])
        out["approaches"][key] = r
        a = r["test"]["all"]
        print(f"{key:16s} median {a.get('median_px') or float('nan'):5.2f} px  within5 {a.get('within_5px', 0):.2f}  "
              f"missed mice {r['test']['mice_missed']}  ears swapped {r['test']['ears_swapped']}/{r['test']['ear_pairs']}")
    keys = list(out["approaches"])
    out["agreement_nose_px"] = {
        a: {b: (None if a == b else np.nanmedian([agreement(loaded[a][s]["pos"], loaded[b][s]["pos"], starts[s])
                                                  for s in stems if loaded[a][s] is not None and loaded[b][s] is not None]
                                                 or [np.nan]).item())
            for b in keys} for a in keys}
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "comparison.json").write_text(json.dumps(out, indent=1, default=float))
    print("written", RES / "comparison.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
