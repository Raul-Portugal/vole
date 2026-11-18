"""Pose models on a fourth lab's plus maze, against SLEAP's points: the `movement` test video.

    uv run python eval/tools/pose_transfer_movement.py MODEL.onnx [MODEL2.onnx ...] [--every 10]

Uses Vole's stored tracks of the video (``eval/out/movement_epm/vole.vole-tracks.nc``, made by
``eval/tools/movement_epm.py``) for the crops, as the application does, on every ``--every``-th frame. Compares
each model's nose, ears and tail base, and Vole's outline nose and tail base, with SLEAP's points (score > 0.9,
rows matched to frames with the offset found against the body centre). Errors in pixels and as a share of the
mouse's median SLEAP nose-to-tail-base length (no real scale comes with the data). Also: the share of frames
where the tracker found the mouse and the model was sure of the nose. The reference is SLEAP, a model, not a
person. Writes ``eval/results/pose/transfer_movement_epm.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "eval" / "tools"))

from pose_transfer_sturman import thin  # noqa: E402

from vole.pose.importers import read_pose_file, suggest_frame_offset, table_to_tracks  # noqa: E402
from vole.pose.run import PoseModel, run_pose  # noqa: E402
from vole.tracks.io import load_tracks  # noqa: E402

DATA = REPO / "eval" / "data" / "movement_sleap"
VIDEO = DATA / "single-mouse_EPM_video.mp4"
TRACKS = REPO / "eval" / "out" / "movement_epm" / "vole.vole-tracks.nc"
PAIRS = {"nose": "snout", "left_ear": "left_ear", "right_ear": "right_ear", "tail_base": "tail_base"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--every", type=int, default=10)
    a = ap.parse_args()
    vole_full = load_tracks(TRACKS)
    table = read_pose_file(DATA / "SLEAP_single-mouse_EPM.analysis.h5")
    offset, _ = suggest_frame_offset(table, vole_full, point="centre")
    mapping = {"body_centre": "centre", "nose": "snout", "tail_base": "tail_base"}
    ref_full = table_to_tracks(table, vole_full.time_s, mapping=mapping, min_score=0.9, frame_offset=offset)
    vole, ref = thin(vole_full, a.every), thin(ref_full, a.every)
    L = float(np.nanmedian(np.hypot(*(ref.point("nose") - ref.point("tail_base")).T)))
    found = np.isfinite(vole.point("body_centre")).all(1)

    def stats(d: np.ndarray) -> dict:
        d = d[np.isfinite(d)]
        return {"n": int(d.size), "median_px": round(float(np.median(d)), 2),
                "median_pct_length": round(float(100 * np.median(d) / L), 2),
                "p90_pct_length": round(float(100 * np.percentile(d, 90) / L), 2),
                "share_over_10pct": round(float(np.mean(d > 0.1 * L)), 4)}

    out = {"video": VIDEO.name, "reference": "SLEAP predictions, score > 0.9", "sleap_row_offset": int(offset),
           "every": a.every, "frames": int(vole.n_frames), "found_frames": int(found.sum()),
           "median_length_px": round(L, 1),
           "outline": {p: stats(np.hypot(*(vole.point(p) - ref.point(p)).T)) for p in ("nose", "tail_base")},
           "models": {}}
    for m in a.models:
        res = run_pose(PoseModel.load(m, threads=4), VIDEO, vole)
        name = {p: (p if p in ("nose", "tail_base") else f"pose_{p}") for p in PAIRS}
        model_pts = {}
        for p in PAIRS:
            key = name[p] if name[p] in res.keypoints else p
            model_pts[p] = res.point(key)
        # nose and tail base in the result are the model's where it is sure and the outline's elsewhere, as the
        # application uses them; the model alone is measured on the frames where it was sure
        info = res.attrs["pose_model"]
        r = {p: stats(np.hypot(*(model_pts[p] - ref.point(p)).T)) for p in PAIRS}
        r["nose_from_model_share"] = info.get("nose_from_model_share")
        # the head direction for exploration starts between the ears: a left-right swap does not move it
        mid = (model_pts["left_ear"] + model_pts["right_ear"]) / 2
        r["between_ears"] = stats(np.hypot(*(mid - (ref.point("left_ear") + ref.point("right_ear")) / 2).T))
        sw = np.hypot(*(model_pts["left_ear"] - ref.point("right_ear")).T)
        st = np.hypot(*(model_pts["left_ear"] - ref.point("left_ear")).T)
        k = np.isfinite(sw) & np.isfinite(st)
        r["left_ear_nearer_their_right_share"] = round(float(np.mean(sw[k] < st[k])), 4) if k.any() else None
        own = ~np.isclose(res.point("nose"), vole.point("nose")).all(1) & np.isfinite(res.point("nose")).all(1)
        r["nose_where_model_sure"] = stats(np.where(own, np.hypot(*(res.point("nose") - ref.point("nose")).T), np.nan))
        out["models"][Path(m).name] = r
        print(Path(m).name, json.dumps(r), flush=True)
    dst = REPO / "eval" / "results" / "pose" / "transfer_movement_epm.json"
    dst.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "models"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
