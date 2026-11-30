"""Where two pose models disagree on touching mice in a real video, show the pictures (for judging by eye).

    uv run --extra train python eval/tools/parity/touching_disagree.py MODEL_A.onnx MODEL_B.onnx [--clip udmt] [--n 24]

Runs both models as the application does on the stored tracks of a clip from ``touching_video.py``, finds moments
where two animals touch and one model's nose lies inside another animal's outline (and not its own) while the
other model's does not, and draws a sheet of close-ups: model A's nose red, model B's blue, the tracker's outlines
thin grey, the animal in question's yellow. Picks spread over the video. Writes ``eval/out/parity/disagree_<clip>.jpg`` and a JSON list of the moments
for scoring (``--score`` reads a judged list back: per moment "a", "b", "both", "neither").
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from touching_video import CLIPS, inside  # noqa: E402


def nose(posed, t: int, i: int) -> np.ndarray:  # noqa: ANN001
    name = "nose" if "nose" in posed.keypoints else "pose_nose"
    return posed.position[t, i, posed.keypoint_index(name)]


def main() -> int:
    from vole.pose.run import PoseModel, run_pose
    from vole.tracks import load_tracks
    from vole.video import VideoReader

    ap = argparse.ArgumentParser()
    ap.add_argument("model_a")
    ap.add_argument("model_b")
    ap.add_argument("--clip", default="udmt")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--far", type=float, default=0.15, help="show only moments where the noses are this far apart")
    a = ap.parse_args()
    tr_path, video = CLIPS[a.clip]
    tracks = load_tracks(REPO / tr_path)
    posed = [run_pose(PoseModel.load(REPO / m), REPO / video, tracks) for m in (a.model_a, a.model_b)]
    n_t, n_i = tracks.n_frames, tracks.n_individuals
    cen = np.stack([tracks.point("body_centre", i) for i in range(n_i)], 1)
    length = float(np.nanmedian(tracks.length))
    cases = []
    for t in range(n_t):
        for i in range(n_i):
            if not np.isfinite(cen[t, i]).all():
                continue
            d = [np.linalg.norm(cen[t, i] - cen[t, j]) for j in range(n_i) if j != i and np.isfinite(cen[t, j]).all()]
            if not d or min(d) > length:
                continue
            own = tracks.outlines.get(t, i)
            on = []
            for p in posed:
                q = nose(p, t, i)
                on.append(bool(np.isfinite(q).all() and not inside(own, q)
                               and any(inside(tracks.outlines.get(t, j), q) for j in range(n_i) if j != i)))
            if on[0] != on[1]:
                gap = float(np.linalg.norm(nose(posed[0], t, i) - nose(posed[1], t, i))) / length
                cases.append((t, i, "a" if on[0] else "b", gap))
    gaps = np.array([c[3] for c in cases])
    far = [c for c in cases if c[3] > a.far]
    print(f"{len(cases)} disagreements: A on the neighbour {sum(c[2] == 'a' for c in cases)}, "
          f"B {sum(c[2] == 'b' for c in cases)}; noses apart median {np.median(gaps):.3f} L; "
          f"more than {a.far} L apart: {len(far)} (A on the neighbour {sum(c[2] == 'a' for c in far)}, "
          f"B {sum(c[2] == 'b' for c in far)})", flush=True)
    cases = far
    rng = np.random.default_rng(0)
    pick = sorted(rng.choice(len(cases), size=min(a.n, len(cases)), replace=False).tolist())
    reader = VideoReader(REPO / video)
    tiles, listed = [], []
    half = int(1.2 * length)
    for k, ci in enumerate(pick):
        t, i, who, gap = cases[ci]
        img = reader.read(int(tracks.frame[t]), "bgr")
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()
        for j in range(n_i):
            o = tracks.outlines.get(t, j)
            if o is not None and len(o) >= 3:
                cv2.polylines(img, [o.astype(np.int32).reshape(-1, 1, 2)], True, (150, 150, 150), 1)
        mine = tracks.outlines.get(t, i)
        if mine is not None and len(mine) >= 3:
            cv2.polylines(img, [mine.astype(np.int32).reshape(-1, 1, 2)], True, (0, 220, 255), 1)
        for p, col in zip(posed, ((0, 0, 255), (255, 0, 0)), strict=True):
            q = nose(p, t, i)
            if np.isfinite(q).all():
                cv2.circle(img, (int(q[0]), int(q[1])), 4, col, 2)
        c = cen[t, i].astype(int)
        y0, x0 = max(c[1] - half, 0), max(c[0] - half, 0)
        tile = cv2.resize(img[y0:y0 + 2 * half, x0:x0 + 2 * half], (240, 240))
        cv2.putText(tile, f"{k + 1}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        tiles.append(tile)
        listed.append({"n": k + 1, "row": int(t), "frame": int(tracks.frame[t]), "animal": int(i),
                       "on_neighbour_by_outline": who,
                       "apart_lengths": round(gap, 3)})
    while len(tiles) % 6:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[r:r + 6]) for r in range(0, len(tiles), 6)])
    out = REPO / "eval" / "out" / "parity" / f"disagree_{a.clip}.jpg"
    cv2.imwrite(str(out), sheet)
    out.with_suffix(".json").write_text(json.dumps({"model_a": a.model_a, "model_b": a.model_b, "clip": a.clip,
                                                    "disagreements": len(cases), "moments": listed}, indent=1),
                                        encoding="utf-8")
    print("wrote", out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
