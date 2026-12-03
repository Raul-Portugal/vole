"""The owner-validated labels as one training set and one scoring set, written for every tool.

    uv run python eval/tools/si_compare/dataset.py FOLDER

Uses only frames the owner marked checked in the label editor (``labels.json``). Writes to
``eval/out/si_compare/data/``: ``train.json`` / ``test.json`` (video, frame, image, two animals, points in
video pixels), the frames as PNG (``images/<video>/img<frame>.png``, read with Vole's exact reader), and Vole's
label file ``vole_labels.json`` (skeleton mouse_4, one entry per animal).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from frames import OUT, POINTS, RES, read_frame  # noqa: E402

DATA = OUT / "data"


def main() -> int:
    folder = Path(sys.argv[1])
    doc = json.loads((RES / "labels.json").read_text())
    DATA.mkdir(parents=True, exist_ok=True)
    sets: dict[str, list] = {"train": [], "test": []}
    for f in doc["frames"]:
        if not f.get("checked"):
            continue
        stem = Path(f["video"]).stem
        img = DATA / "images" / stem / f"img{f['frame']:05d}.png"
        if not img.exists():
            img.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(img), read_frame(folder / f["video"], f["frame"]))
        sets[f["split"]].append({"video": str(folder / f["video"]), "stem": stem, "frame": f["frame"],
                                 "image": str(img), "animals": f["animals"]})
    for s, rows in sets.items():
        (DATA / f"{s}.json").write_text(json.dumps({"points": POINTS, "frames": rows}, indent=1))
        n_pts = sum(1 for r in rows for a in r["animals"] for p in a.values() if p)
        print(s, len(rows), "frames,", sum(len(r["animals"]) for r in rows), "mice,", n_pts, "points")

    from vole.pose.labels import PRESETS, LabelledFrame, LabelStore

    sk = PRESETS["mouse_4"]
    frames = [LabelledFrame(np.array([[np.nan, np.nan] if a[p] is None else a[p] for p in sk.points], np.float32),
                            video=r["video"], frame=r["frame"], group=r["stem"], animal=str(i + 1))
              for r in sets["train"] for i, a in enumerate(r["animals"])]
    LabelStore(sk, frames).save(DATA / "vole_labels.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
