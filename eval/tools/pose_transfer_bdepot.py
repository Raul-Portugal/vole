"""A pose model on a fourth lab's set-ups: BehaviorDEPOT's demo videos (Gabriel et al. 2022, GPL-3.0 demo data).

    uv run python eval/tools/pose_transfer_bdepot.py MODEL.onnx [MODEL2.onnx ...] [--demos 5,6] [--every 30]

Demo 6 is a novel-object test (1080p, about 10 min), demo 5 a T-maze with a head implant. Each comes with the
authors' DeepLabCut points (nose, ears, tail base). On every ``--every``-th frame where all four have
likelihood > 0.9, the model's crop is centred on their nose-tail-base midpoint and sized from the median
nose-to-tail-base length, so only the model is measured, not Vole's tracker. Error is given in pixels and as
a share of that length. The reference is DeepLabCut, a model, not a person. Writes
``eval/results/pose/transfer_bdepot.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from vole.pose.importers import read_dlc_results  # noqa: E402
from vole.pose.run import PoseModel  # noqa: E402
from vole.video.reader import VideoReader  # noqa: E402

BD = REPO / "eval" / "data" / "behaviordepot"
PAIRS = {"nose": "Nose", "left_ear": "LeftEar", "right_ear": "RightEar", "tail_base": "Tailbase"}


def load(demo: int) -> tuple[Path, np.ndarray, np.ndarray]:
    t = read_dlc_results(BD / f"demo{demo}" / f"demo{demo}_tracking.csv")
    xy = np.stack([t.xy[:, 0, t.points.index(PAIRS[p])] for p in PAIRS], 1)  # (T, 4, 2)
    sc = np.stack([t.score[:, 0, t.points.index(PAIRS[p])] for p in PAIRS], 1)
    return BD / "videos" / f"demo{demo}_video.mp4", xy, sc


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--demos", default="5,6")
    ap.add_argument("--every", type=int, default=30)
    a = ap.parse_args()
    models = [PoseModel.load(m) for m in a.models]
    out: dict = {"reference": "BehaviorDEPOT authors' DeepLabCut points, likelihood > 0.9", "every": a.every, "demos": {}}
    for demo in [int(d) for d in a.demos.split(",")]:
        video, xy, sc = load(demo)
        good = (sc > 0.9).all(1) & np.isfinite(xy).all((1, 2))
        length = np.hypot(*(xy[:, 0] - xy[:, 3]).T)
        L = float(np.median(length[good]))
        frames = [i for i in range(0, len(xy), a.every) if good[i]]
        errs = {m: [] for m in a.models}
        with VideoReader(video) as r:
            n_video = r.n_frames if hasattr(r, "n_frames") else None
            for i in frames:
                img = r.read(i, fmt="gray")
                c = (xy[i, 0] + xy[i, 3]) / 2
                for path, model in zip(a.models, models, strict=True):
                    p, s = model.predict_image(img, c, L)
                    row = []
                    for k, name in enumerate(PAIRS):
                        j = model.skeleton.points.index(name)
                        row.append(float(np.hypot(*(p[j] - xy[i, k]))) if s[j] >= 0.2 else np.nan)
                    errs[path].append(row)
        res = {"video": video.name, "rows": len(xy), "video_frames": n_video, "frames_compared": len(frames),
               "median_length_px": round(L, 1), "models": {}}
        for path in a.models:
            e = np.array(errs[path])
            pm = {}
            for k, name in enumerate(PAIRS):
                d = e[:, k]
                ok = np.isfinite(d)
                pm[name] = {"n": int(ok.sum()), "sure_share": round(float(ok.mean()), 3),
                            "median_px": round(float(np.median(d[ok])), 2),
                            "median_pct_length": round(float(100 * np.median(d[ok]) / L), 2),
                            "p90_pct_length": round(float(100 * np.percentile(d[ok], 90) / L), 2),
                            "share_over_10pct": round(float(np.mean(d[ok] > 0.1 * L)), 3)}
            res["models"][Path(path).name] = pm
        out["demos"][f"demo{demo}"] = res
        print(json.dumps(res, indent=1), flush=True)
    dst = REPO / "eval" / "results" / "pose" / "transfer_bdepot.json"
    dst.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
