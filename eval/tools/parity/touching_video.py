"""P5 on real videos of mice that touch: does a pose point land inside another mouse's outline?

    uv run --extra train python eval/tools/parity/touching_video.py MODEL.onnx [MODEL.onnx ...] [--clips udmt,calms21,...]

Starts from the stored several-animal tracks (``udmt_real.py``, ``damm_real.py``: the fast tracker's outlines and
names), runs each pose model as the application does (``vole.pose.run.run_pose``: a conditioned model gets each
animal's and the others' ellipses from the tracker), and counts, on moments where two animals' body centres are
within one body length, the share of animals whose nose (or tail base, or either ear) lies inside another animal's
outline and not its own. No person placed these points: a point inside the neighbour's outline is wrong, but a point
inside its own outline may also be wrong, so this counts one kind of error only.
Writes ``eval/results/parity/touching_video.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))

CLIPS = {
    "udmt": ("eval/out/udmt/auto/tracks.nc", "eval/data/udmt/mice_3_652x636_67Hz_6min57s.mp4"),
    "calms21": ("eval/out/damm/calms21_off/tracks.nc",
                "eval/data/damm/tracking_datasets/multi_animal_tracking/mouse024_task1_annotator1/"
                "mouse024_task1_annotator1.mp4"),
    "homecage": ("eval/out/damm/homecage_off/tracks.nc",
                 "eval/data/damm/tracking_datasets/multi_animal_tracking/golden_mouse_home_cage_social_72/"
                 "golden_mouse_home_cage_social_72.mp4"),
    "operant": ("eval/out/damm/operant_off/tracks.nc",
                "eval/data/damm/tracking_datasets/multi_animal_tracking/golden_mouse_operant_chamber_social_self_admin_09/"
                "golden_mouse_operant_chamber_social_self_admin_09.mp4"),
    "white3": ("eval/out/damm/white3_off/tracks.nc",
               "eval/data/damm/tracking_datasets/multi_animal_tracking/top_white_iphone_3/top_white_iphone_3.mp4"),
}
POINTS = ("nose", "left_ear", "right_ear", "tail_base")


def inside(poly: np.ndarray, p: np.ndarray) -> bool:
    if poly is None or len(poly) < 3 or not np.isfinite(p).all():
        return False
    return cv2.pointPolygonTest(poly.astype(np.float32).reshape(-1, 1, 2), (float(p[0]), float(p[1])), False) >= 0


def score(tracks, posed) -> dict:  # noqa: ANN001
    n_t, n_i = tracks.n_frames, tracks.n_individuals
    cen = np.stack([tracks.point("body_centre", i) for i in range(n_i)], 1)
    length = float(np.nanmedian(tracks.length))
    counts = {p: [0, 0] for p in POINTS}  # [on the neighbour, judged]
    touching = 0
    for t in range(n_t):
        for i in range(n_i):
            if not np.isfinite(cen[t, i]).all():
                continue
            d = [np.linalg.norm(cen[t, i] - cen[t, j]) for j in range(n_i) if j != i and np.isfinite(cen[t, j]).all()]
            if not d or min(d) > length:
                continue
            touching += 1
            own = tracks.outlines.get(t, i)
            for p in POINTS:
                name = p if p in posed.keypoints else f"pose_{p}"
                if name not in posed.keypoints:
                    continue
                q = posed.position[t, i, posed.keypoint_index(name)]
                if not np.isfinite(q).all():
                    continue
                counts[p][1] += 1
                if inside(own, q):
                    continue
                if any(inside(tracks.outlines.get(t, j), q) for j in range(n_i) if j != i):
                    counts[p][0] += 1
    return {"touching_animal_moments": touching,
            "on_neighbour_pct": {p: round(100 * a / max(b, 1), 2) for p, (a, b) in counts.items()},
            "judged": {p: b for p, (_a, b) in counts.items()}}


def main() -> int:
    from vole.pose.run import PoseModel, run_pose
    from vole.tracks import load_tracks

    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--clips", default=",".join(CLIPS))
    a = ap.parse_args()
    dest = REPO / "eval" / "results" / "parity" / "touching_video.json"
    out = json.loads(dest.read_text(encoding="utf-8")) if dest.exists() else {}
    for clip in a.clips.split(","):
        tr_path, video = CLIPS[clip]
        tracks = load_tracks(REPO / tr_path)
        for mp in a.models:
            t0 = time.monotonic()
            model = PoseModel.load(REPO / mp)
            try:
                posed = run_pose(model, REPO / video, tracks)
            except ValueError as e:  # e.g. white mice on white bedding: the tracker rarely finds them
                print(clip, Path(mp).stem, "skipped:", e, flush=True)
                out.setdefault(clip, {})[Path(mp).stem] = {"skipped": str(e)}
                continue
            r = score(tracks, posed)
            r["seconds"] = round(time.monotonic() - t0, 1)
            r["conditioned"] = model.conditioned
            out.setdefault(clip, {})[Path(mp).stem] = r
            print(clip, Path(mp).stem, json.dumps(r), flush=True)
            dest.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
