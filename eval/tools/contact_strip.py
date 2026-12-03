"""Frames through one contact with each animal's name at its body centre, to judge by eye whether the names stay on
the same animals (several animals sharing an arena).

    uv run python eval/tools/contact_strip.py VIDEO TRACKS.h5 START_S STOP_S OUT.jpg [--step 0.2] [--pad 1.0]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from vole.tracks import load_tracks
from vole.video import VideoReader

COLOURS = [(0, 165, 255), (255, 170, 60), (60, 220, 60), (200, 80, 255)]  # BGR, as Review's animal colours roughly


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("tracks", type=Path)
    ap.add_argument("start", type=float)
    ap.add_argument("stop", type=float)
    ap.add_argument("out", type=Path)
    ap.add_argument("--step", type=float, default=0.2)
    ap.add_argument("--pad", type=float, default=1.0)
    ap.add_argument("--size", type=int, default=260)
    args = ap.parse_args()
    tr = load_tracks(args.tracks)
    times = np.arange(args.start - args.pad, args.stop + args.pad + 1e-9, args.step)
    rows = sorted({int(np.clip(np.searchsorted(tr.time_s, t), 0, tr.n_frames - 1)) for t in times})
    cen = np.stack([tr.point("body_centre", i) for i in range(tr.n_individuals)], 1)  # (T, I, 2)
    mid = np.nanmedian(cen[rows].reshape(-1, 2), axis=0)
    half = args.size // 2
    tiles = []
    with VideoReader(args.video) as reader:
        for r in rows:
            img = reader.read(int(tr.frame[r]), "bgr")
            big = cv2.copyMakeBorder(img, half, half, half, half, cv2.BORDER_CONSTANT)
            x0, y0 = int(mid[0]) - half, int(mid[1]) - half
            crop = big[y0 + half:y0 + 3 * half, x0 + half:x0 + 3 * half].copy()
            for i in range(tr.n_individuals):
                p = cen[r, i]
                if np.all(np.isfinite(p)):
                    q = (int(p[0] - x0), int(p[1] - y0))
                    cv2.circle(crop, q, 6, COLOURS[i % 4], -1, cv2.LINE_AA)
                    cv2.putText(crop, str(tr.individuals[i])[-3:], (q[0] + 7, q[1] - 7), cv2.FONT_HERSHEY_SIMPLEX,
                                0.5, (0, 0, 0), 3, cv2.LINE_AA)
                    cv2.putText(crop, str(tr.individuals[i])[-3:], (q[0] + 7, q[1] - 7), cv2.FONT_HERSHEY_SIMPLEX,
                                0.5, COLOURS[i % 4], 1, cv2.LINE_AA)
            inside = args.start <= tr.time_s[r] <= args.stop
            cv2.putText(crop, f"{tr.time_s[r]:.2f}s" + (" *" if inside else ""), (4, 16), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (0, 0, 255), 1, cv2.LINE_AA)
            tiles.append(crop)
    cols = 8
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[k:k + cols]) for k in range(0, len(tiles), cols)])
    cv2.imwrite(str(args.out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("saved", args.out, sheet.shape)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
