"""Vole's tracking against Sturman et al.'s DeepLabCut tracking on their open-field and plus-maze
videos, frame by frame and measure by measure.

    uv run python eval/tools/sturman_dlc.py --test oft|epm [--out eval/out/sturman_oft] [--reuse] [--jobs 4]

Videos: eval/data/sturman (Zenodo 3608658, CC-BY 4.0). DeepLabCut output: eval/data/sturman_dlc
(github.com/ETHZ-INS/DLCAnalyzer data/*/Output_DLC, GPL-3; read here for evaluation only). Their
network was trained on these set-ups and tracks the arena (open-field corners; plus-maze arm ends
and centre-square corners) as well as 13 body points; it is not ground truth, but a strong,
independent reference on real video.

* The arena is built from the median of DeepLabCut's arena points (likelihood > 0.95), so both
  trackers are scored on the same zones. Open field: 45 cm side (Sturman's centre is 1012.5 cm2,
  half the floor). Plus maze: 30 cm arms ASSUMED (not stated in our sources); this only sets the
  scale (distance, and the 2 cm entry depth).
* DeepLabCut's rows are matched to video frames by the shift (within +-10 frames) that brings its
  body centre closest to Vole's (the open-field files have 6 rows more than the videos have frames).
* Positions: Vole's body centre (outline centroid, tail excluded) against DeepLabCut's
  "bodycentre" point (likelihood > 0.9), in cm.
* Measures: the same definition, window and zone rule (body centre, 2 cm entry depth: DeepLabCut
  has no outline, so the body-share rule cannot be used for it) applied to both tracks with the
  window start Vole found; 10 minutes for both tests (the length of these recordings).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from vole.app.arena_fit import OpenFieldFit, PlusMazeFit  # noqa: E402
from vole.arena import Arena  # noqa: E402
from vole.measures import compute_assay, elevated_plus_maze, open_field  # noqa: E402
from vole.tracks import FrameState, Tracks, load_tracks, save_tracks  # noqa: E402

VIDEOS = Path("eval/data/sturman")
DLC = Path("eval/data/sturman_dlc")
SIDE_CM = 45.0
ARM_CM = 30.0  # assumed
WINDOW_S = 600.0
MAIN = {"oft": ["distance_total", "centre_time", "centre_entries", "wall_time", "latency_centre"],
        "epm": ["open_time", "closed_time", "centre_time", "open_entries", "closed_entries", "distance_total"]}


def read_dlc(path: Path) -> dict[str, np.ndarray]:
    d = pd.read_csv(path, header=[1, 2], index_col=0)
    parts = dict.fromkeys(p for p, _ in d.columns)
    return {p: d[p][["x", "y", "likelihood"]].to_numpy(float) for p in parts}


def median_point(dlc: dict, name: str) -> np.ndarray:
    a = dlc[name]
    ok = a[:, 2] > 0.95
    return np.median(a[ok, :2], axis=0)


def arena_for(test: str, dlc: dict) -> Arena:
    if test == "oft":
        corners = [median_point(dlc, k) for k in ("tl", "tr", "br", "bl")]
        return OpenFieldFit(corners=corners, side_cm=SIDE_CM).to_arena("Sturman open field")
    return plus_fit(dlc).to_arena("Sturman plus maze (30 cm arms assumed)")


def plus_fit(dlc: dict) -> PlusMazeFit:
    """The plus-maze outline from DeepLabCut's maze points (their medians over the video)."""
    p = {k: median_point(dlc, k) for k in ("tl", "tr", "bl", "br", "lt", "lb", "rt", "rb", "ctl", "ctr", "cbl", "cbr")}
    centre = np.mean([p["ctl"], p["ctr"], p["cbl"], p["cbr"]], axis=0)
    left, right = (p["lt"] + p["lb"]) / 2, (p["rt"] + p["rb"]) / 2
    up, down = (p["tl"] + p["tr"]) / 2, (p["bl"] + p["br"]) / 2
    u = (right - left) / np.linalg.norm(right - left)
    rot = float(np.degrees(np.arctan2(u[1], u[0])))
    v = np.array([-u[1], u[0]])  # "down" after rotation
    width = float(np.mean([np.linalg.norm(p["lt"] - p["lb"]), np.linalg.norm(p["rt"] - p["rb"]),
                           np.linalg.norm(p["tl"] - p["tr"]), np.linalg.norm(p["bl"] - p["br"])]))
    lengths = {"left": float(np.dot(centre - left, u)) - width / 2, "right": float(np.dot(right - centre, u)) - width / 2,
               "up": float(np.dot(centre - up, v)) - width / 2, "down": float(np.dot(down - centre, v)) - width / 2}
    return PlusMazeFit(centre=tuple(centre), arm_width_px=width, arm_lengths_px=lengths, rotation_deg=rot,
                       open_axis="horizontal", arm_length_cm=ARM_CM)


def definition_for(test: str):  # noqa: ANN201
    base = open_field() if test == "oft" else elevated_plus_maze()
    return replace(base, duration_s=WINDOW_S,
                   zone_rule=replace(base.zone_rule, point="body_centre", entry_depth_cm=2.0))


def dlc_tracks(vole: Tracks, dlc: dict, shift: int) -> Tracks:
    """DeepLabCut's body centre, nose and tail base on Vole's frames (row = frame - shift)."""
    tr = Tracks.empty(vole.time_s, frame=vole.frame)
    rows = vole.frame - shift
    ok_row = (rows >= 0) & (rows < len(dlc["bodycentre"]))
    for k, name in enumerate(tr.keypoints):
        src = {"body_centre": "bodycentre", "nose": "nose", "tail_base": "tailbase"}[name]
        a = np.full((len(rows), 3), np.nan)
        a[ok_row] = dlc[src][rows[ok_row]]
        a[a[:, 2] <= 0.9, :2] = np.nan
        tr.position[:, 0, k] = a[:, :2]
    have = np.isfinite(tr.position[:, 0, 0, 0])
    tr.state[:, 0] = np.where(have, FrameState.GOOD, FrameState.NOT_FOUND)
    return tr


def best_shift(vole: Tracks, dlc: dict) -> tuple[int, dict]:
    v = vole.point("body_centre")
    scores = {}
    for s in range(-10, 11):
        rows = vole.frame - s
        ok = (rows >= 0) & (rows < len(dlc["bodycentre"]))
        d = dlc["bodycentre"][rows[ok]]
        good = (d[:, 2] > 0.9) & np.isfinite(v[ok, 0])
        scores[s] = float(np.median(np.hypot(*(v[ok][good] - d[good, :2]).T)))
    return min(scores, key=scores.get), scores


def one(args: tuple) -> dict:
    test, vid, out, reuse = args
    from vole.pipeline import analyse_video, measure

    dlc = read_dlc(DLC / test.upper() / f"{vid}.csv")
    arena = arena_for(test, dlc)
    definition = definition_for(test)
    video = VIDEOS / f"{vid}.mp4"
    track_file = Path(out) / f"{vid}.vole-tracks.nc"
    started = time.monotonic()
    if reuse and track_file.exists():
        a = measure(video, load_tracks(track_file), arena, definition)
    else:
        a = analyse_video(video, arena, definition)
        save_tracks(a.tracks, track_file)
    seconds = time.monotonic() - started
    vole = a.tracks
    shift, _ = best_shift(vole, dlc)
    ref = dlc_tracks(vole, dlc, shift)
    w0, w1 = a.result.window_s
    inside = (vole.time_s >= w0) & (vole.time_s < w1)
    pv, pr = vole.point("body_centre"), ref.point("body_centre")
    both = inside & np.isfinite(pv[:, 0]) & np.isfinite(pr[:, 0])
    dist_cm = np.hypot(*(pv[both] - pr[both]).T) / arena.px_per_cm
    r = compute_assay(ref, arena, definition, start_s=w0)
    return {
        "video": vid, "window_s": [round(w0, 2), round(w1, 2)], "dlc_row_shift": shift, "seconds": round(seconds, 1),
        "px_per_cm": round(arena.px_per_cm, 3),
        "vole_found_share": round(float(np.mean(np.isfinite(pv[inside, 0]))), 4),
        "dlc_confident_share": round(float(np.mean(np.isfinite(pr[inside, 0]))), 4),
        "position_cm": {"median": round(float(np.median(dist_cm)), 3), "p95": round(float(np.percentile(dist_cm, 95)), 3),
                        "share_over_2cm": round(float(np.mean(dist_cm > 2.0)), 4), "n_frames": int(both.sum())},
        "measures": {m: {"vole": _r(a.result.values.get(m)), "dlc": _r(r.values.get(m))} for m in MAIN[test]},
        "zone_same_share": round(float(np.sum(r.occupancy.dt[inside & (r.occupancy.zone == a.result.occupancy.zone)])
                                       / max(w1 - w0, 1e-9)), 4),
    }


def _r(x) -> float | None:  # noqa: ANN001
    return None if x is None or not np.isfinite(x) else round(float(x), 2)


def summarise(test: str, rows: list[dict]) -> dict:
    # a DeepLabCut file that covers less than half the window is incomplete (EPM_15: 533 rows)
    left_out = [r["video"] for r in rows if r["dlc_confident_share"] < 0.5]
    rows = [r for r in rows if r["dlc_confident_share"] >= 0.5]
    out = {"n_videos": len(rows), "left_out_incomplete_reference": left_out,
           "vole_found_share_range": [min(r["vole_found_share"] for r in rows), max(r["vole_found_share"] for r in rows)],
           "position_cm_median_of_medians": round(float(np.median([r["position_cm"]["median"] for r in rows])), 3),
           "position_cm_p95_worst": round(float(max(r["position_cm"]["p95"] for r in rows)), 3),
           "zone_same_share_mean": round(float(np.mean([r["zone_same_share"] for r in rows])), 4),
           "measures": {}}
    for m in MAIN[test]:
        pairs = [(r["measures"][m]["vole"], r["measures"][m]["dlc"]) for r in rows]
        pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
        if not pairs:
            continue
        v, d = np.array(pairs).T
        diff = v - d
        out["measures"][m] = {
            "n": len(pairs), "mean_vole": round(float(v.mean()), 2), "mean_dlc": round(float(d.mean()), 2),
            "mean_diff": round(float(diff.mean()), 2), "mean_abs_diff": round(float(np.abs(diff).mean()), 2),
            "largest_abs_diff": round(float(np.abs(diff).max()), 2),
            "pearson_r": round(float(np.corrcoef(v, d)[0, 1]), 3) if v.std() > 0 and d.std() > 0 else None,
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", choices=("oft", "epm"), required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--reuse", action="store_true")
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    out = Path(args.out or f"eval/out/sturman_{args.test}")
    out.mkdir(parents=True, exist_ok=True)
    vids = sorted((p.stem for p in (DLC / args.test.upper()).glob("*.csv")), key=lambda v: int(v.split("_")[1]))
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(one, [(args.test, v, str(out), args.reuse) for v in vids]))
    summary = {"test": args.test, "summary": summarise(args.test, rows), "videos": rows}
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary["summary"], indent=1))
    for r in rows:
        print(r["video"], r["dlc_row_shift"], r["vole_found_share"], r["position_cm"], r["zone_same_share"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
