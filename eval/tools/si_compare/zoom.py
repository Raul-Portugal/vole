"""Zoom on part of a labelling crop: zoom.py CROP_ID X0 Y0 SIDE -> eval/out/si_compare/zoom.png (crop pixels, 5 px grid)."""
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from frames import OUT, RES, crops, read_frame  # noqa: E402

# the folder of the owner's videos: VOLE_SI_FOLDER, else $VOLE_DATA/owner-videos/20261012/si (the data disk)
FOLDER = Path(os.environ.get("VOLE_SI_FOLDER")
              or Path(os.environ.get("VOLE_DATA", "D:/vole-data")) / "owner-videos" / "20261012" / "si")
cid, x0, y0, side = sys.argv[1], *map(int, sys.argv[2:5])
cr = next(c for c in crops(json.loads((RES / "frames.json").read_text())) if c["id"] == cid)
img = read_frame(FOLDER / cr["video"], cr["frame"])
X0, Y0 = cr["x0"] + x0, cr["y0"] + y0
img = cv2.copyMakeBorder(img, 300, 300, 300, 300, cv2.BORDER_CONSTANT, value=(255, 255, 255))
patch = img[Y0 + 300:Y0 + 300 + side, X0 + 300:X0 + 300 + side]
k = 600 // side
big = cv2.resize(patch, (side * k, side * k), interpolation=cv2.INTER_CUBIC)
big = cv2.convertScaleAbs(big, alpha=1.6, beta=-30)
P = 30
out = np.full((side * k + 2 * P, side * k + 2 * P, 3), 255, np.uint8)
out[P:-P, P:-P] = big
for g in range(0, side + 1, 5):
    p = g * k + P
    col = (0, 0, 255) if (g + x0) % 10 == 0 else (180, 180, 180)
    cv2.line(out, (p, P), (p, P + side * k), col, 1)
    coly = (0, 0, 255) if (g + y0) % 10 == 0 else (180, 180, 180)
    cv2.line(out, (P, p), (P + side * k, p), coly, 1)
    if (g + x0) % 10 == 0:
        cv2.putText(out, str(g + x0), (p - 8, P - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    if (g + y0) % 10 == 0:
        cv2.putText(out, str(g + y0), (0, p + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
cv2.imwrite(str(OUT / "zoom.png"), out)
