"""A pose model on a set-up it was never trained on: Sturman et al.'s open-field videos.

    uv run python eval/tools/pose_transfer_sturman.py MODEL.onnx [--videos 5] [--every 5]

Runs the model on every ``--every``-th frame of the first ``--videos`` open-field videos, with crops
from Vole's stored tracks (``eval/out/sturman_oft``, made by ``eval/tools/sturman_dlc.py``), and
compares nose, ears and tail base with the DeepLabCut points Sturman's lab trained on these
set-ups (likelihood > 0.9, with the frame offset found in ``eval/results/sturman_dlc``). Vole's
outline-based nose and tail base are compared too. The reference is a model, not a person. Writes
``eval/out/pose_transfer/summary.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from vole.pose.importers import read_dlc_results  # noqa: E402
from vole.pose.run import PoseModel, run_pose  # noqa: E402
from vole.tracks.io import load_tracks  # noqa: E402
from vole.tracks.model import Tracks  # noqa: E402

DLC = REPO / "eval" / "data" / "sturman_dlc" / "OFT"
VIDEOS = REPO / "eval" / "data" / "sturman"
TRACKS = REPO / "eval" / "out" / "sturman_oft"
SUMMARY = REPO / "eval" / "results" / "sturman_dlc" / "oft_summary.json"
# model point -> Sturman's point
PAIRS = {"nose": "nose", "left_ear": "earl", "right_ear": "earr", "tail_base": "tailbase"}


def thin(tr: Tracks, every: int) -> Tracks:
    keep = np.arange(0, tr.n_frames, every)
    out = Tracks.empty(tr.time_s[keep], frame=tr.frame[keep], individuals=tr.individuals,
                       keypoints=tr.keypoints, attrs=dict(tr.attrs))
    out.position[:] = tr.position[keep]
    out.confidence[:] = tr.confidence[keep]
    out.state[:] = tr.state[keep]
    out.length[:] = tr.length[keep]
    out.orientation[:] = tr.orientation[keep]
    return out


def stats(d: np.ndarray) -> dict:
    d = d[np.isfinite(d)]
    if not d.size:
        return {"n": 0}
    return {"n": int(d.size), "median_cm": round(float(np.median(d)), 3),
            "p90_cm": round(float(np.percentile(d, 90)), 3), "share_over_1cm": round(float(np.mean(d > 1)), 4)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--videos", type=int, default=5)
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--out", default=str(REPO / "eval" / "out" / "pose_transfer"))
    a = ap.parse_args()
    model = PoseModel.load(a.model)
    names = model.skeleton.points
    # the model may use other names for the same points (an imported DeepLabCut skeleton)
    alias = {"snout": "nose", "leftear": "left_ear", "rightear": "right_ear", "tailbase": "tail_base"}
    summ = {v["video"]: v for v in json.loads(SUMMARY.read_text())["videos"]}
    rows = []
    for vid in sorted(summ, key=lambda v: int(v.split("_")[1]))[: a.videos]:
        t0 = time.time()
        vole = thin(load_tracks(TRACKS / f"{vid}.vole-tracks.nc"), a.every)
        posed = run_pose(model, VIDEOS / f"{vid}.mp4", vole)
        table = read_dlc_results(DLC / f"{vid}.csv")
        shift, ppc = summ[vid]["dlc_row_shift"], summ[vid]["px_per_cm"]
        rows_idx = vole.frame - shift
        ok = (rows_idx >= 0) & (rows_idx < table.n_rows)
        res = {"video": vid, "frames": int(ok.sum()), "seconds": round(time.time() - t0, 1), "points": {}}
        for mp in names:
            std = alias.get(mp, mp)
            if std not in PAIRS:
                continue
            k = table.points.index(PAIRS[std])
            ref = np.full((vole.n_frames, 2), np.nan)
            sc = np.zeros(vole.n_frames)
            ref[ok] = table.xy[rows_idx[ok], 0, k]
            sc[ok] = table.score[rows_idx[ok], 0, k]
            ref[sc <= 0.9] = np.nan
            pm = posed.point(mp)
            res["points"][std] = {"model": stats(np.hypot(*(pm - ref).T) / ppc)}
            if std in ("nose", "tail_base"):
                res["points"][std]["outline"] = stats(np.hypot(*(vole.point(std) - ref).T) / ppc)
        res["model_found_nose_share"] = round(float(np.mean(np.isfinite(posed.point(
            next(n for n in names if alias.get(n, n) == "nose"))[:, 0]))), 4)
        print(json.dumps(res), flush=True)
        rows.append(res)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    doc = {"model": Path(a.model).name, "card": model.card.get("trained"), "every": a.every, "videos": rows}
    (out / "summary.json").write_text(json.dumps(doc, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
