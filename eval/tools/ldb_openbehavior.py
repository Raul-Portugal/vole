"""The light/dark box on a real video: OpenBehavior's "Pennington_mouse_light dark box_exploration_01"
(Zachary Pennington and Denise Cai, CC BY 4.0; eval/data/openbehavior_ldb/, see SOURCE.txt).

    uv run python eval/tools/ldb_openbehavior.py run      # track the four boxes, measure (~1 min)
    uv run python eval/tools/ldb_openbehavior.py sheets   # pictures of random moments, for blind labelling
    uv run python eval/tools/ldb_openbehavior.py score    # Vole's zone against the labels

The video (320 x 180, 25 fps, 12 min) shows four boxes from above, two per panel, black mice, the lit
compartment at the top and the dark one (uncovered, dark floor) at the bottom of each box. The boxes are
analysed one at a time, each with its own outline (the tracker searches only inside it).

* Outlines measured by eye on a frame enlarged with a pixel grid (BOXES below).
* Scale ASSUMED: 50 cm for the whole floor (the box is twice as long as wide, and a mouse's body is
  about 16 pixels). It sets the 2 cm entry depth (4 pixels) and the expected size of the mouse.
* Window: 600 s from the start Vole finds (the definition's default is 300 s).
* Reference: one person's (or model's) blind labels of random moments, "light", "dark" or "line"
  (on the line between them), from crops without any marks; written to labels.json by hand.
"""

from __future__ import annotations

import json
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from vole.arena.model import light_dark_box  # noqa: E402
from vole.measures import BUILT_IN  # noqa: E402
from vole.tracks import load_tracks, save_tracks  # noqa: E402

VIDEO = Path("eval/data/openbehavior_ldb/Pennington_ldb_01.mp4")
OUT = Path("eval/out/ldb_openbehavior")
RESULTS = Path("eval/results/ldb_openbehavior")
FLOOR_CM = 50.0  # assumed
WINDOW_S = 600.0
# (left, top, right, bottom) of each box's whole floor; the line between light (top) and dark is at y = 70.5
BOXES = {"A": (18, 19, 69, 121), "B": (99, 18, 151, 121), "C": (175, 19, 227, 121), "D": (250, 20, 300, 121)}
CUT_Y = 70.5
N_MOMENTS = 40
SEED = 17


def arena_for(box: str):  # noqa: ANN201
    x0, y0, x1, y1 = BOXES[box]
    # the template cuts along its own x axis; make that axis run down the picture, so "right" is the bottom
    corners = [(x0, y0), (x0, y1), (x1, y1), (x1, y0)]
    return light_dark_box(corners, dark_share=(y1 - CUT_Y) / (y1 - y0), dark_side="right", length_cm=FLOOR_CM,
                          name=f"OpenBehavior light/dark box {box} (50 cm floor assumed)")


def definition():  # noqa: ANN201
    from dataclasses import replace

    return replace(BUILT_IN["light_dark_box"](), duration_s=WINDOW_S)


def one(box: str) -> dict:
    from vole.pipeline import analyse_video, measure

    arena = arena_for(box)
    track_file = OUT / f"{box}.vole-tracks.nc"
    if track_file.exists():
        a = measure(VIDEO, load_tracks(track_file), arena, definition())
    else:
        a = analyse_video(VIDEO, arena, definition(), animal_length_cm=8.0)
        save_tracks(a.tracks, track_file)
    r = a.result
    t = a.tracks.time_s
    inside = (t >= r.window_s[0]) & (t < r.window_s[1])
    found = float(np.mean(np.isfinite(a.tracks.point("body_centre")[inside, 0])))
    np.save(OUT / f"{box}_zone.npy", np.stack([t, r.occupancy.zone.astype(float)]))
    return {"box": box, "window_s": [round(x, 2) for x in r.window_s], "found_share": round(found, 4),
            "zones": r.occupancy.zone_names,
            "measures": {k: (round(float(v), 2) if v == v else None) for k, v in r.values.items()},
            "warnings": list(r.warnings)}


def run() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(4) as ex:
        rows = list(ex.map(one, BOXES))
    (OUT / "summary.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(json.dumps(rows, indent=1))


def moments() -> list[tuple[str, int]]:
    from vole.video import build_index

    n = len(build_index(VIDEO).time_s)
    rng = random.Random(SEED)
    return [(box, rng.randrange(int(0.05 * n), n)) for box in BOXES for _ in range(N_MOMENTS)]


def sheets() -> None:
    """One sheet per box: N_MOMENTS crops, enlarged 3x, numbered, no marks of the tracker."""
    from vole.video import VideoReader, build_index

    OUT.mkdir(parents=True, exist_ok=True)
    reader = VideoReader(VIDEO, build_index(VIDEO))
    by_box: dict[str, list] = {}
    for k, (box, frame) in enumerate(moments()):
        x0, y0, x1, y1 = BOXES[box]
        crop = reader.read(frame, fmt="bgr")[y0 - 3:y1 + 3, x0 - 3:x1 + 3]
        crop = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        cv2.putText(crop, str(k), (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
        by_box.setdefault(box, []).append(cv2.copyMakeBorder(crop, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
    for box, crops in by_box.items():
        rows = [np.hstack(crops[i:i + 10]) for i in range(0, len(crops), 10)]
        cv2.imwrite(str(OUT / f"sheet_{box}.jpg"), np.vstack(rows))
    print("sheets in", OUT, "- label each number light / dark / line in", OUT / "labels.json")


def score() -> None:
    labels = json.loads((OUT / "labels.json").read_text(encoding="utf-8"))  # {"0": "light", ...}
    from vole.video import build_index

    t_all = build_index(VIDEO).time_s
    summary = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    names = {row["box"]: row["zones"] for row in summary}
    windows = {row["box"]: row["window_s"] for row in summary}
    out = {}
    for k, (box, frame) in enumerate(moments()):
        lab = labels.get(str(k))
        if lab is None:
            continue
        t_zone = np.load(OUT / f"{box}_zone.npy")
        i = int(np.searchsorted(t_zone[0], t_all[frame]))
        z = int(t_zone[1][min(i, len(t_zone[1]) - 1)])
        vole = names[box][z] if z >= 0 else "none"
        in_window = bool(windows[box][0] <= t_all[frame] < windows[box][1])
        out.setdefault(box, []).append({"k": k, "label": lab, "vole": vole, "in_window": in_window})
    report = {}
    for box, rows in out.items():
        clear = [r for r in rows if r["label"] in ("light", "dark")]
        agree = sum(r["label"] == r["vole"] for r in clear)
        report[box] = {"labelled": len(rows), "clear": len(clear), "agree": agree,
                       "disagree": [r for r in clear if r["label"] != r["vole"]],
                       "line": [r for r in rows if r["label"] == "line"]}
    allc = sum(v["clear"] for v in report.values())
    alla = sum(v["agree"] for v in report.values())
    report["all"] = {"clear": allc, "agree": alla, "share": round(alla / max(allc, 1), 4)}
    (OUT / "score.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    {"run": run, "sheets": sheets, "score": score}[sys.argv[1]]()
