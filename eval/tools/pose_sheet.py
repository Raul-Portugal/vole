"""A contact sheet of a pose run, to judge by eye whether the points sit where they should: frames spread over the
video (or chosen), each animal cut out and enlarged with its points drawn, a skeleton joining them and a key of
colours; the frames where the model was least sure are added at the end.

    uv run python eval/tools/pose_sheet.py VIDEO TRACKS.h5 OUT.jpg [--n 16] [--worst 4] [--min-score 0]

TRACKS.h5 is a run's track file (``*_tracks.h5`` beside the run record, or ``*_tracks_corrected.h5``).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from vole.tracks import load_tracks
from vole.video import VideoReader

# RGB, in the order of the general model's points: nose red, head middle orange, neck brown, left ear blue, right ear
# purple, body centre green, flanks pink and cyan, hips light pink and lavender, tail base white
COLOURS = [(255, 40, 40), (255, 150, 0), (140, 80, 20), (40, 110, 255), (150, 50, 240), (0, 200, 120),
           (255, 0, 170), (0, 220, 255), (255, 170, 210), (190, 160, 255), (255, 255, 255), (0, 245, 212)]
LINKS = [("nose", "head_midpoint"), ("head_midpoint", "neck"), ("left_ear", "head_midpoint"),
         ("right_ear", "head_midpoint"), ("neck", "mouse_center"), ("mouse_center", "tail_base"),
         ("left_midside", "mouse_center"), ("right_midside", "mouse_center"), ("left_hip", "tail_base"),
         ("right_hip", "tail_base")]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("tracks", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--worst", type=int, default=4)
    ap.add_argument("--tile", type=int, default=240)
    args = ap.parse_args()
    tr = load_tracks(args.tracks)
    pose = tr.attrs.get("pose_model") or {}
    names = [p for p in (pose.get("points") or []) if p in tr.keypoints] or [
        k for k in tr.keypoints if k not in ("body_centre",)]
    found_all = np.all([tr.found(i) for i in range(tr.n_individuals)], axis=0)
    rows = np.flatnonzero(found_all)
    pick = list(rows[np.linspace(0, len(rows) - 1, args.n).astype(int)]) if len(rows) else []
    if args.worst and "nose" in tr.keypoints:
        k = tr.keypoints.index("nose")
        s = np.nanmin(np.nan_to_num(tr.confidence[:, :, k], nan=0.0), axis=1)
        s[~found_all] = np.inf
        pick += [r for r in np.argsort(s)[: args.worst * 20: 20] if np.isfinite(s[r])][: args.worst]
    length = float(np.nanmedian(np.hypot(*(tr.point("nose", 0) - tr.point("tail_base", 0)).T)))
    half = int(max(40, 1.1 * length))
    tiles = []
    with VideoReader(args.video) as reader:
        for row in pick:
            img = reader.read(int(tr.frame[row]), "bgr")
            for i in range(tr.n_individuals):
                c = tr.point("body_centre", i)[row]
                if not np.all(np.isfinite(c)):
                    continue
                x0, y0 = int(c[0]) - half, int(c[1]) - half
                big = cv2.copyMakeBorder(img, half, half, half, half, cv2.BORDER_CONSTANT)
                crop = big[y0 + half:y0 + 3 * half, x0 + half:x0 + 3 * half].copy()
                f = args.tile / crop.shape[0]
                crop = cv2.resize(crop, (args.tile, args.tile), interpolation=cv2.INTER_CUBIC)
                pts = {n: (tr.point(n, i)[row] - (x0, y0)) * f for n in names}
                for a, b in LINKS:
                    if a in pts and b in pts and np.all(np.isfinite(pts[a])) and np.all(np.isfinite(pts[b])):
                        cv2.line(crop, tuple(np.round(pts[a]).astype(int)), tuple(np.round(pts[b]).astype(int)),
                                 (230, 230, 230), 1, cv2.LINE_AA)
                for k, n in enumerate(names):
                    p = pts[n]
                    if np.all(np.isfinite(p)):
                        col = COLOURS[k % len(COLOURS)][::-1]
                        cv2.circle(crop, tuple(np.round(p).astype(int)), 5, (255, 255, 255), -1, cv2.LINE_AA)
                        cv2.circle(crop, tuple(np.round(p).astype(int)), 4, col, -1, cv2.LINE_AA)
                label = f"{tr.time_s[row]:.1f}s {tr.individuals[i]}" + (" least sure" if row in pick[args.n:] else "")
                cv2.putText(crop, label, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(crop, label, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
                tiles.append(crop)
    key = np.full((args.tile, args.tile, 3), 30, np.uint8)
    for k, n in enumerate(names):
        cv2.circle(key, (12, 14 + 19 * k), 5, COLOURS[k % len(COLOURS)][::-1], -1, cv2.LINE_AA)
        cv2.putText(key, n, (24, 19 + 19 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    tiles.insert(0, key)
    cols = 8
    while len(tiles) % cols:
        tiles.append(np.zeros_like(key))
    sheet = np.vstack([np.hstack(tiles[r:r + cols]) for r in range(0, len(tiles), cols)])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("saved", args.out, sheet.shape)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
