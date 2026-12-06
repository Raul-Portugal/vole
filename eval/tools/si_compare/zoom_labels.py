"""A labelled frame up close with a 10 px grid: zoom_labels.py STEM5 FRAME X0 Y0 SIZE OUT.jpg (5x)."""
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from analyse import POINTS, RES  # noqa: E402
from frames import read_frame  # noqa: E402

# the folder of the owner's videos: VOLE_SI_FOLDER, else $VOLE_DATA/owner-videos/20261012/si (the data disk)
ROOT = Path(os.environ.get("VOLE_SI_FOLDER")
            or Path(os.environ.get("VOLE_DATA", "D:/vole-data")) / "owner-videos" / "20261012" / "si")
stem5, frame, x0, y0, size, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
Z = 5
f = [x for x in json.loads((RES / "labels.json").read_text())["frames"] if stem5 in x["video"] and x["frame"] == frame][0]
img = read_frame(ROOT / f["video"], frame)
crop = cv2.resize(img[y0:y0 + size, x0:x0 + size], (size * Z, size * Z), interpolation=cv2.INTER_CUBIC)
bare = crop.copy()
for i in range(0, size, 10):
    cv2.line(crop, (i * Z, 0), (i * Z, size * Z), (190, 190, 190), 1)
    cv2.line(crop, (0, i * Z), (size * Z, i * Z), (190, 190, 190), 1)
    cv2.putText(crop, str(x0 + i), (i * Z + 2, 12), 0, 0.4, (0, 0, 255), 1)
    cv2.putText(crop, str(y0 + i), (2, i * Z + 24), 0, 0.4, (0, 0, 255), 1)
for j, a in enumerate(f["animals"]):
    for p in POINTS:
        if a[p]:
            u = (int((a[p][0] - x0) * Z), int((a[p][1] - y0) * Z))
            cv2.circle(crop, u, 5, [(0, 120, 255), (255, 140, 0)][j], -1)
            cv2.putText(crop, f"{j + 1}{p[0].upper() if p != 'tail_base' else 'T'}{'' if 'ear' not in p else ''}"
                        .replace("1L", "1L").replace("N", "N"), (u[0] + 6, u[1] - 4), 0, 0.5, (255, 255, 255), 2)
cv2.imwrite(out, np.hstack([bare, crop]))
print(f["animals"])
