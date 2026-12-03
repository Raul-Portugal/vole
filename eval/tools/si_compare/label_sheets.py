"""Close-ups of every validated labelled mouse, for checking the labels by eye.

    uv run python eval/tools/si_compare/label_sheets.py [--only "STEM5 FRAME" ...]   # -> eval/out/si_compare/label_check/

Each tile: one mouse, 200 px around it at 2x; N nose, L left ear, R right ear, T tail base, this mouse's points in
orange, the other mouse's in blue (small). The left half of each tile is the bare picture.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from analyse import POINTS, RES, SC  # noqa: E402
from frames import read_frame  # noqa: E402

FOLDER = Path(sys.argv[1]) if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else None
LET = {"nose": "N", "left_ear": "L", "right_ear": "R", "tail_base": "T"}
HALF, Z = 100, 2


def tile(img: np.ndarray, f: dict, i: int) -> np.ndarray:
    a = f["animals"][i]
    q = np.array([a[p] for p in POINTS if a[p]], float)
    c = q.mean(0)
    pad = cv2.copyMakeBorder(img, 200, 200, 200, 200, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    x0, y0 = int(c[0]) - HALF, int(c[1]) - HALF
    crop = pad[y0 + 200:y0 + 200 + 2 * HALF, x0 + 200:x0 + 200 + 2 * HALF]
    big = cv2.resize(crop, (2 * HALF * Z, 2 * HALF * Z), interpolation=cv2.INTER_CUBIC)
    bare = big.copy()
    for j, an in enumerate(f["animals"]):
        for p in POINTS:
            if not an[p]:
                continue
            u = (int((an[p][0] - x0) * Z), int((an[p][1] - y0) * Z))
            if j == i:
                cv2.circle(big, u, 5, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(big, u, 4, (0, 120, 255), -1, cv2.LINE_AA)
                cv2.putText(big, LET[p], (u[0] + 7, u[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 3,
                            cv2.LINE_AA)
                cv2.putText(big, LET[p], (u[0] + 7, u[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 90, 220), 2,
                            cv2.LINE_AA)
            else:
                cv2.circle(big, u, 3, (255, 160, 40), -1, cv2.LINE_AA)
    out = np.hstack([bare, np.full((big.shape[0], 4, 3), 255, np.uint8), big])
    miss = [LET[p] for p in POINTS if not a[p]]
    txt = f"{Path(f['video']).stem[8:15]}  frame {f['frame']}  mouse {i + 1}  {f['split']}" + \
          (f"  missing {''.join(miss)}" if miss else "")
    bar = np.full((28, out.shape[1], 3), 30, np.uint8)
    cv2.putText(bar, txt, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, out])


def main() -> int:
    only = set(sys.argv[sys.argv.index("--only") + 1:]) if "--only" in sys.argv else None
    d = json.loads((RES / "labels.json").read_text())
    root = Path(FOLDER) if FOLDER else Path(json.loads((SC / "data" / "test.json").read_text())["frames"][0]["video"]).parent
    out = SC / "label_check"
    out.mkdir(parents=True, exist_ok=True)
    tiles = []
    for f in d["frames"]:
        if not f.get("checked"):
            continue
        if only and f"{Path(f['video']).stem[8:15]} {f['frame']}" not in only:
            continue
        img = read_frame(root / f["video"], f["frame"])
        for i in range(len(f["animals"])):
            tiles.append(tile(img, f, i))
    per = 4
    for s in range(0, len(tiles), per):
        grp = tiles[s:s + per]
        while len(grp) < per:
            grp.append(np.full_like(tiles[0], 255))
        rows = [np.hstack([grp[0], np.full((grp[0].shape[0], 10, 3), 255, np.uint8), grp[1]]),
                np.hstack([grp[2], np.full((grp[2].shape[0], 10, 3), 255, np.uint8), grp[3]])]
        sheet = np.vstack([rows[0], np.full((10, rows[0].shape[1], 3), 255, np.uint8), rows[1]])
        cv2.imwrite(str(out / f"sheet_{s // per + 1:02d}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(len(tiles), "mice on", (len(tiles) + per - 1) // per, "sheets in", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
