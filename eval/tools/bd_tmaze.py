"""T-maze on BehaviorDEPOT's demo 5: Vole's trials and choices against the authors' DeepLabCut.

    uv run python eval/tools/bd_tmaze.py [--out eval/out/bd_tmaze] [--reuse]

Data (eval/data/behaviordepot, not in git): Gabriel et al. (2022) eLife 11:e74314, BehaviorDEPOT,
GPL-3.0, evaluation only. Demo 5: a mouse with a head implant and cable in a T-maze, 1280 x 720,
29.4 fps, 7.4 minutes; between runs it is lifted into a home cage that is in the picture but outside
the maze. The authors' DeepLabCut tracking (nose, ears, implant, tail base) comes with it. Nobody
scored the choices by hand: the reference is another tool, not a person.

Vole's first real T-maze video. The maze is drawn by eye (``ARENA``; arm lengths in pixels, scale
from an assumed 30 cm goal arm, not published here). A run is a stretch with the animal found in the
maze (gaps under ``GAP_S`` joined, runs under ``MIN_RUN_S`` dropped); the trials compared are
DeepLabCut's runs in the maze (from 2 s before), so both sides are judged over the same windows,
and Vole's own runs are counted beside them. For each trial: the goal arm
entered first, by Vole's rule (85% of the outline in the arm) and from DeepLabCut's points (the
middle of the ears and tail base in the arm, as the body-centre rule), over the same window.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from vole.arena.model import t_maze  # noqa: E402
from vole.measures import compute_assay  # noqa: E402
from vole.measures.definitions import t_maze_alternation  # noqa: E402
from vole.measures.zones import ZoneRule  # noqa: E402
from vole.pipeline import track  # noqa: E402
from vole.pose.importers import read_dlc_results  # noqa: E402
from vole.tracks import FrameState, Tracks, load_tracks, save_tracks  # noqa: E402

DATA = REPO / "eval" / "data" / "behaviordepot"
VIDEO = DATA / "videos" / "demo5_video.mp4"
DLC = DATA / "demo5" / "demo5_tracking.csv"
# by eye on frame 100: the junction's middle, the corridors' width, each arm from the junction's edge
ARENA = {"centre": (700.0, 223.5), "arm_width_px": 127.0,
         "arm_lengths_px": {"left": 432.0, "right": 432.0, "down": 338.0}}  # stem ends at the start-box door
GOAL_ARM_CM = 30.0  # assumed
GAP_S, MIN_RUN_S = 3.0, 3.0
MIN_SCORE = 0.9


def dlc_tracks(vole: Tracks, table, shift: int) -> Tracks:  # noqa: ANN001
    tr = Tracks.empty(vole.time_s, frame=vole.frame)
    rows = vole.frame - shift
    ok = (rows >= 0) & (rows < table.n_rows)

    def pt(name: str) -> np.ndarray:
        k = table.points.index(name)
        xy = np.full((vole.n_frames, 2), np.nan)
        sc = np.zeros(vole.n_frames)
        xy[ok], sc[ok] = table.xy[rows[ok], 0, k], table.score[rows[ok], 0, k]
        xy[sc <= MIN_SCORE] = np.nan
        return xy

    ears = (pt("LeftEar") + pt("RightEar")) / 2
    tail = pt("Tailbase")
    tr.position[:, 0, tr.keypoint_index("body_centre")] = (ears + tail) / 2
    tr.position[:, 0, tr.keypoint_index("nose")] = pt("Nose")
    tr.position[:, 0, tr.keypoint_index("tail_base")] = tail
    have = np.isfinite(tr.point("body_centre")[:, 0])
    tr.state[:, 0] = np.where(have, FrameState.GOOD, FrameState.NOT_FOUND)
    return tr


def best_shift(vole: Tracks, table) -> int:  # noqa: ANN001
    k = table.points.index("Implant")
    v = vole.point("body_centre")
    scores = {}
    for s in range(-10, 11):
        rows = vole.frame - s
        ok = (rows >= 0) & (rows < table.n_rows)
        d = table.xy[rows[ok], 0, k]
        good = (table.score[rows[ok], 0, k] > MIN_SCORE) & np.isfinite(v[ok, 0])
        if good.sum() > 50:
            scores[s] = float(np.median(np.hypot(*(v[ok][good] - d[good]).T)))
    return min(scores, key=scores.get) if scores else 0


def runs(found: np.ndarray, t: np.ndarray) -> list[tuple[float, float]]:
    idx = np.flatnonzero(found)
    if not len(idx):
        return []
    out, a, b = [], idx[0], idx[0]
    for i in idx[1:]:
        if t[i] - t[b] > GAP_S:
            out.append((float(t[a]), float(t[b])))
            a = i
        b = i
    out.append((float(t[a]), float(t[b])))
    return [(a, b) for a, b in out if b - a >= MIN_RUN_S]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "eval" / "out" / "bd_tmaze"))
    ap.add_argument("--reuse", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    arena = t_maze(ARENA["centre"], ARENA["arm_lengths_px"], ARENA["arm_width_px"],
                   arm_length_cm=GOAL_ARM_CM, name="BehaviorDEPOT demo 5 T-maze (30 cm arms assumed)")
    tf = out / "demo5.vole-tracks.nc"
    started = time.monotonic()
    if a.reuse and tf.exists():
        vole = load_tracks(tf)
    else:
        vole = track(VIDEO, arena, "dark", 9.0)
        save_tracks(vole, tf)
    table = read_dlc_results(DLC)
    shift = best_shift(vole, table)
    ref = dlc_tracks(vole, table, shift)
    definition = t_maze_alternation()
    dlc_def = replace(definition, zone_rule=ZoneRule(point="body_centre", entry_depth_cm=0.0, min_visit_s=0.0,
                                                     max_gap_s=0.5))
    # DeepLabCut's points inside the maze only (it also tracks the mouse in the home cage)
    inside = np.zeros(ref.n_frames, bool)
    p = ref.point("body_centre")
    for poly in arena.zones.values():
        c = np.asarray(poly, np.float32).reshape(-1, 1, 2)
        for i in np.flatnonzero(np.isfinite(p[:, 0])):
            inside[i] |= cv2.pointPolygonTest(c, (float(p[i, 0]), float(p[i, 1])), False) >= 0
    t = vole.time_s
    vole_runs, dlc_runs = runs(vole.found(0), t), runs(inside, t)
    trials = []
    for r0, r1 in [(max(float(t[0]), d0 - 2.0), d1) for d0, d1 in dlc_runs]:
        rv = compute_assay(vole, arena, definition, start_s=r0, duration_s=r1 - r0 + 1.0)
        rd = compute_assay(ref, arena, dlc_def, start_s=r0, duration_s=r1 - r0 + 1.0)
        trials.append({"start_s": round(r0, 1), "stop_s": round(r1, 1),
                       "vole": {"choice": rv.texts.get("choice", ""), "latency_s": _r(rv.values.get("choice_latency")),
                                "sequence": rv.texts.get("goal_sequence", "")},
                       "deeplabcut": {"choice": rd.texts.get("choice", ""),
                                      "latency_s": _r(rd.values.get("choice_latency")),
                                      "sequence": rd.texts.get("goal_sequence", ""),
                                      "confident_share": round(float(np.mean(
                                          np.isfinite(ref.point("body_centre")[(t >= r0) & (t <= r1), 0]))), 3)}})
    both = [tr for tr in trials if tr["vole"]["choice"] and tr["deeplabcut"]["choice"]]
    res = {"trials_from": "DeepLabCut's runs in the maze", "n_runs": {"vole": len(vole_runs), "deeplabcut": len(dlc_runs)},
           "video": VIDEO.name, "dlc_row_shift": shift, "px_per_cm": round(arena.px_per_cm, 3),
           "vole_found_share": round(float(np.mean(vole.found(0))), 4),
           "dlc_in_maze_share": round(float(np.mean(inside)), 4),
           "runs": {"vole": [[round(x, 1) for x in r] for r in vole_runs],
                    "deeplabcut": [[round(x, 1) for x in r] for r in dlc_runs]},
           "trials": trials,
           "choices_same": f"{sum(tr['vole']['choice'] == tr['deeplabcut']['choice'] for tr in both)} of {len(both)}",
           "seconds": round(time.monotonic() - started, 1)}
    (out / "summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return 0


def _r(x) -> float | None:  # noqa: ANN001
    return None if x is None or not np.isfinite(x) else round(float(x), 2)


if __name__ == "__main__":
    raise SystemExit(main())
