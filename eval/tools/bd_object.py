"""Novel object on BehaviorDEPOT's demo 6: Vole's nose and exploration against the authors' DeepLabCut.

    uv run python eval/tools/bd_object.py [--out eval/out/bd_object] [--reuse] [--model M.onnx --tracker-from DIR]

``--model`` scores another pose model (an adapted one, say); ``--tracker-from`` takes the fast tracker's file from
an earlier run's folder, so only the pose model runs again.

Data (eval/data/behaviordepot, not in git): Gabriel et al. (2022) eLife 11:e74314, BehaviorDEPOT,
GPL-3.0, evaluation only. Demo 6: one mouse in an open box with one object in the middle, 1920 x
1080, 30 fps, 10 minutes, with the authors' DeepLabCut tracking (nose, both ears, tail base; a
network trained in their lab, `DLC_resnet101_OpenFieldJan28`). Nobody scored exploration by hand on
it: the reference is another tool, not a person. The set-up was never used to train Vole's general
pose model (a fourth lab for it).

Compared on Vole's frames (the DeepLabCut row offset found from the nose):
* the nose: Vole's general pose model, and the nose from the tracker's outline alone, against
  DeepLabCut's (likelihood > 0.9), in cm and in body lengths;
* exploring the object (Vole's novel-object rule: nose within 2 cm outside to 2 cm inside the object,
  head pointing at it, body centre and tail base not on it), from each nose: seconds, bouts,
  latency, moment-by-moment agreement (kappa).
The scale is not published for this box (the paper could not be read here): it is set so that the
90th percentile of DeepLabCut's nose-to-tail-base distance is 9 cm (Vole's default animal length),
and the exploration seconds are given at that scale and 15% either side. Both sides of every
comparison use the same arena, scale and rule, so the comparison itself does not depend on it.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from vole.arena.model import object_box  # noqa: E402
from vole.behaviour.bouts import moment_kappa  # noqa: E402
from vole.measures.definitions import novel_object  # noqa: E402
from vole.measures.exploration import exploration_measures, exploring  # noqa: E402
from vole.pipeline import run_pose_model, track  # noqa: E402
from vole.pose.importers import read_dlc_results  # noqa: E402
from vole.tracks import FrameState, Tracks, load_tracks, save_tracks  # noqa: E402

DATA = REPO / "eval" / "data" / "behaviordepot"
VIDEO = DATA / "videos" / "demo6_video.mp4"
DLC = DATA / "demo6" / "demo6_tracking.csv"
MODEL = REPO / "src" / "vole" / "pose" / "models" / "general_mouse_topview.onnx"
# picked by eye on frame 9000 (full resolution): the floor's corners (top-left, top-right,
# bottom-right, bottom-left) and the object's outline where it meets the floor
FLOOR = [(538, 145), (1380, 122), (1422, 972), (548, 1000)]
OBJECT = [(893, 502), (1013, 502), (1013, 615), (893, 615)]
ANIMAL_CM = 9.0
MIN_SCORE = 0.9
POINTS = {"nose": "Nose", "left_ear": "LeftEar", "right_ear": "RightEar", "tail_base": "Tailbase"}


def dlc_tracks(vole: Tracks, table, shift: int) -> Tracks:  # noqa: ANN001 - PoseTable
    """DeepLabCut's points on Vole's frames (row = frame - shift); the body centre is the middle of
    the ears and the tail base (they track no body centre)."""
    names = ["body_centre", "nose", "left_ear", "right_ear", "tail_base"]
    tr = Tracks.empty(vole.time_s, frame=vole.frame, keypoints=names)
    rows = vole.frame - shift
    ok = (rows >= 0) & (rows < table.n_rows)
    for name, theirs in POINTS.items():
        k = table.points.index(theirs)
        xy = np.full((vole.n_frames, 2), np.nan)
        sc = np.zeros(vole.n_frames)
        xy[ok] = table.xy[rows[ok], 0, k]
        sc[ok] = table.score[rows[ok], 0, k]
        xy[sc <= MIN_SCORE] = np.nan
        tr.position[:, 0, names.index(name)] = xy
    mid = np.nanmean(np.stack([tr.point("left_ear"), tr.point("right_ear")]), axis=0)
    tr.position[:, 0, 0] = (mid + tr.point("tail_base")) / 2
    have = np.isfinite(tr.point("nose")[:, 0])
    tr.state[:, 0] = np.where(have, FrameState.GOOD, FrameState.NOT_FOUND)
    return tr


def best_shift(nose: np.ndarray, frames: np.ndarray, table) -> int:  # noqa: ANN001
    k = table.points.index("Nose")
    scores = {}
    for s in range(-10, 11):
        rows = frames - s
        ok = (rows >= 0) & (rows < table.n_rows)
        d = table.xy[rows[ok], 0, k]
        good = (table.score[rows[ok], 0, k] > MIN_SCORE) & np.isfinite(nose[ok, 0])
        scores[s] = float(np.median(np.hypot(*(nose[ok][good] - d[good]).T)))
    return min(scores, key=scores.get)


def dist_stats(a: np.ndarray, b: np.ndarray, px_per_cm: float, body_px: float) -> dict:
    d = np.hypot(*(a - b).T)
    d = d[np.isfinite(d)]
    return {"n_frames": int(d.size), "median_cm": round(float(np.median(d)) / px_per_cm, 3),
            "p90_cm": round(float(np.percentile(d, 90)) / px_per_cm, 3),
            "share_over_1cm": round(float(np.mean(d > px_per_cm)), 4),
            "median_body_lengths": round(float(np.median(d)) / body_px, 3)}


def explore(tr: Tracks, px_per_cm: float, rule, t0: float, t1: float) -> tuple[dict, np.ndarray]:  # noqa: ANN001
    ex = exploring(tr, np.asarray(OBJECT, float), px_per_cm, rule)
    m = exploration_measures(ex, tr.time_s, t0, t1)
    return {k: (None if not np.isfinite(v) else round(float(v), 2)) for k, v in m.items()}, ex.frames


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "eval" / "out" / "bd_object"))
    ap.add_argument("--reuse", action="store_true")
    ap.add_argument("--model", default=str(MODEL))
    ap.add_argument("--tracker-from", default="")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    table = read_dlc_results(DLC)
    k_n, k_t = table.points.index("Nose"), table.points.index("Tailbase")
    good = (table.score[:, 0, k_n] > MIN_SCORE) & (table.score[:, 0, k_t] > MIN_SCORE)
    body_px = float(np.percentile(np.hypot(*(table.xy[good, 0, k_n] - table.xy[good, 0, k_t]).T), 90))
    px_per_cm = body_px / ANIMAL_CM
    floor_side_px = float(np.mean([np.hypot(*np.subtract(FLOOR[i], FLOOR[(i + 1) % 4])) for i in range(4)]))
    arena = object_box(FLOOR, {"object_1": np.asarray(OBJECT, float)}, side_cm=floor_side_px / px_per_cm,
                       roles={"novel": ["object_1"]}, name="BehaviorDEPOT demo 6 (scale from the mouse)")

    tracker_file, posed_file = out / "demo6.tracker.vole-tracks.nc", out / "demo6.pose.vole-tracks.nc"
    started = time.monotonic()
    if a.reuse and posed_file.exists():
        tracker, posed = load_tracks(tracker_file), load_tracks(posed_file)
    elif a.tracker_from:
        tracker = load_tracks(Path(a.tracker_from) / tracker_file.name)
        save_tracks(tracker, tracker_file)
        posed = run_pose_model(VIDEO, tracker, Path(a.model))
        save_tracks(posed, posed_file)
    else:
        tracker = track(VIDEO, arena, "dark", ANIMAL_CM)
        save_tracks(tracker, tracker_file)
        t1 = time.monotonic()
        posed = run_pose_model(VIDEO, tracker, Path(a.model))
        save_tracks(posed, posed_file)
        print(f"tracked in {t1 - started:.0f} s, pose model {time.monotonic() - t1:.0f} s", flush=True)
    shift = best_shift(posed.point("nose"), posed.frame, table)
    ref = dlc_tracks(posed, table, shift)

    w0, w1 = float(posed.time_s[0]), float(posed.time_s[-1])
    res: dict = {
        "video": VIDEO.name, "pose_model": Path(a.model).name, "frames": int(posed.n_frames), "dlc_row_shift": shift,
        "scale": {"px_per_cm": round(px_per_cm, 3), "body_px_p90": round(body_px, 1),
                  "implied_floor_side_cm": round(floor_side_px / px_per_cm, 1),
                  "basis": f"90th percentile of DeepLabCut nose-to-tail-base = {ANIMAL_CM} cm (assumed)"},
        "found_share": {"vole_tracker": round(float(np.mean(tracker.found(0))), 4),
                        "vole_model_nose": round(float(np.mean(np.isfinite(posed.point("nose")[:, 0]))), 4),
                        "dlc_nose_confident": round(float(np.mean(np.isfinite(ref.point("nose")[:, 0]))), 4)},
        "nose": {"model": dist_stats(posed.point("nose"), ref.point("nose"), px_per_cm, body_px),
                 "outline": dist_stats(tracker.point("nose"), ref.point("nose"), px_per_cm, body_px)},
        "tail_base": {"model": dist_stats(posed.point("tail_base"), ref.point("tail_base"), px_per_cm, body_px),
                      "outline": dist_stats(tracker.point("tail_base"), ref.point("tail_base"), px_per_cm, body_px)},
        "ears": {e: dist_stats(posed.point(e), ref.point(e), px_per_cm, body_px) for e in ("left_ear", "right_ear")},
    }
    # near the object only: the frames that decide exploration
    obj_c = np.mean(OBJECT, axis=0)
    near = np.hypot(*(ref.point("nose") - obj_c).T) < 120 + 4 * px_per_cm
    res["nose_near_object"] = {"model": dist_stats(posed.point("nose")[near], ref.point("nose")[near], px_per_cm, body_px),
                               "outline": dist_stats(tracker.point("nose")[near], ref.point("nose")[near], px_per_cm,
                                                     body_px)}
    rule = novel_object().exploration_rule
    res["exploration"] = {}
    for label, f in (("at_scale", 1.0), ("scale_minus_15pct", 0.85), ("scale_plus_15pct", 1.15)):
        ppc = px_per_cm * f
        mm, fm = explore(posed, ppc, rule, w0, w1)
        mo, fo = explore(tracker, ppc, rule, w0, w1)
        md, fd = explore(ref, ppc, rule, w0, w1)
        both = np.isfinite(posed.point("nose")[:, 0]) & np.isfinite(ref.point("nose")[:, 0])
        bo = np.isfinite(tracker.point("nose")[:, 0]) & np.isfinite(ref.point("nose")[:, 0])
        res["exploration"][label] = {
            "vole_model": mm, "vole_outline": mo, "deeplabcut": md,
            "kappa_model_vs_dlc": round(float(moment_kappa(fd, fm, both)), 3),
            "kappa_outline_vs_dlc": round(float(moment_kappa(fd, fo, bo)), 3)}
        if label == "at_scale":
            for lag_name, lag in (("min_bout_0.25s", 0.25),):
                r2 = replace(rule, min_bout_s=lag)
                res["exploration"][f"at_scale_{lag_name}"] = {
                    "vole_model": explore(posed, ppc, r2, w0, w1)[0], "deeplabcut": explore(ref, ppc, r2, w0, w1)[0]}
    res["seconds"] = round(time.monotonic() - started, 1)
    (out / "summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
