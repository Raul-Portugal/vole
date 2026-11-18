"""Score a pose model (ONNX) against a DeepLabCut project's hand-labelled frames.

    uv run python eval/tools/pose_on_labels.py MODEL.onnx PROJECT_DIR [--groups g1,g2] [--out OUT.json]

The crop is centred on the labelled body centre (the midpoint of nose and tail base where there is none)
and sized from each video's median labelled nose-to-tail-base length, as the fast tracker would give;
so the error is the model's alone, not the tracker's. Error per point in pixels and as a share of the
animal's length; a point counts only where both the person and the model gave it (the model's share of
labelled points it was sure of is reported beside).
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from vole.pose.labels import PRESETS, from_dlc_labels, read_picture, relabel  # noqa: E402
from vole.pose.run import PoseModel  # noqa: E402


def score(model_path: str, project: str, groups: list[str] | None = None, min_score: float = 0.2) -> dict:
    model = PoseModel.load(model_path)
    sk = PRESETS["mouse_5"]
    csvs = sorted(glob.glob(str(Path(project) / "labeled-data" / "*" / "CollectedData_*.csv")))
    store = relabel(from_dlc_labels(csvs, project), sk)
    frames = [f for f in store.frames if groups is None or f.group in groups]
    pts = sk.points
    ni, ti, ci = pts.index("nose"), pts.index("tail_base"), pts.index("body_centre")
    lengths: dict[str, list[float]] = {}
    for f in frames:
        lengths.setdefault(f.group, []).append(float(np.hypot(*(f.xy[ni] - f.xy[ti]))))
    med = {g: float(np.nanmedian(v)) for g, v in lengths.items()}
    mp = list(model.skeleton.points)
    errs, rel, sure = [], [], []
    for f in frames:
        c = f.xy[ci] if np.isfinite(f.xy[ci]).all() else (f.xy[ni] + f.xy[ti]) / 2
        if not np.isfinite(c).all() or not np.isfinite(med[f.group]):
            continue
        img = read_picture(f)
        p, s = model.predict_image(img, c, med[f.group])
        e = np.full(len(pts), np.nan)
        ok = np.zeros(len(pts), bool)
        for k, name in enumerate(pts):
            if name in mp and np.isfinite(f.xy[k]).all():
                j = mp.index(name)
                ok[k] = s[j] >= min_score
                if ok[k]:
                    e[k] = float(np.hypot(*(p[j] - f.xy[k])))
        errs.append(e)
        rel.append(e / med[f.group])
        sure.append(np.where(np.isfinite(f.xy).all(1), ok, np.nan))
    e, q, su = np.array(errs), np.array(rel), np.array(sure, float)

    def stats(a: np.ndarray, b: np.ndarray, s: np.ndarray) -> dict:
        k = np.isfinite(a)
        if not k.any():
            return {"n": 0}
        return {"n": int(k.sum()), "mean_px": round(float(a[k].mean()), 2), "median_px": round(float(np.median(a[k])), 2),
                "p90_px": round(float(np.percentile(a[k], 90)), 2), "median_pct_length": round(float(100 * np.median(b[k])), 2),
                "p90_pct_length": round(float(100 * np.percentile(b[k], 90)), 2),
                "sure_share": round(float(np.nanmean(s)), 3)}

    return {"model": str(model_path), "project": str(project), "n_frames": len(errs), "n_videos": len(med),
            "median_length_px": round(float(np.median(list(med.values()))), 1),
            "all": stats(e.ravel(), q.ravel(), su.ravel()),
            "points": {p: stats(e[:, k], q[:, k], su[:, k]) for k, p in enumerate(pts)}}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("project")
    ap.add_argument("--groups", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    r = score(a.model, a.project, a.groups.split(",") if a.groups else None)
    print(json.dumps(r, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(r, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
