"""Blind check of zone assignment on the owner's plus-maze videos.

Step 1 (``make``): sample frames, write numbered contact sheets with the zone borders drawn
(the borders are the user's arena, not tracker output) and NO tracking overlay, plus a key file
kept apart from the sheets.
Step 2: a labeller who has not seen the tracker's output writes ``labels.json``:
``{"<number>": "<zone>"}`` with zone one of open_left, open_right, closed_top, closed_bottom,
centre, on_a_line, not_visible.
Step 3 (``score``): compare with the zone holding the tracked body centre.

    uv run python eval/tools/blind_zone_check.py make  --tracks eval/out/epm --out eval/out/blind_epm
    uv run python eval/tools/blind_zone_check.py score --tracks eval/out/epm --out eval/out/blind_epm
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from vole.measures import ZoneRule, assign_zones
from vole.tracks import load_tracks
from vole.video import VideoReader

from epm_real import VIDEOS, owner_epm_arena  # noqa: I001

NAMES = {"open_1": "open_left", "open_2": "open_right", "closed_1": "closed_top",
         "closed_2": "closed_bottom", "centre": "centre"}
CROP = (270, 0, 910, 720)  # x0, y0, x1, y1: the maze
PER_VIDEO_UNIFORM, PER_VIDEO_NEAR_CHANGE = 40, 20


def sample(tracks, rng) -> tuple[np.ndarray, np.ndarray]:
    t0 = tracks.attrs["trial_start_s"]
    in_window = np.flatnonzero((tracks.time_s >= t0) & (tracks.time_s < t0 + 300))
    uniform = rng.choice(in_window, PER_VIDEO_UNIFORM, replace=False)
    occ = assign_zones(tracks, owner_epm_arena(), ZoneRule(entry_depth_cm=0.0))
    changes = np.flatnonzero(np.diff(occ.zone) != 0)
    changes = changes[np.isin(changes, in_window)]
    near = np.unique(np.clip(rng.choice(changes, PER_VIDEO_NEAR_CHANGE, replace=len(changes) < PER_VIDEO_NEAR_CHANGE)
                             + rng.integers(-15, 16, PER_VIDEO_NEAR_CHANGE), in_window[0], in_window[-1]))
    return np.sort(uniform), near


def make(tracks_dir: Path, out: Path) -> None:
    rng = np.random.default_rng(20261113)
    arena = owner_epm_arena()
    items = []
    for video in VIDEOS:
        tracks = load_tracks(tracks_dir / f"{video.stem}_tracks.h5")
        uniform, near = sample(tracks, rng)
        items += [(video, int(i), "uniform") for i in uniform] + [(video, int(i), "near_change") for i in near]
    order = rng.permutation(len(items))  # shuffle so neighbours on a sheet are unrelated
    sheets = out / "sheets"
    sheets.mkdir(parents=True, exist_ok=True)
    key, tiles = {}, []
    readers = {v: VideoReader(v) for v in VIDEOS}
    x0, y0, x1, y1 = CROP
    for number, k in enumerate(order, start=1):
        video, frame, kind = items[k]
        img = readers[video].read(frame, "bgr")
        for poly in arena.zones.values():
            cv2.polylines(img, [np.round(poly).astype(np.int32)], True, (0, 255, 255), 1, cv2.LINE_AA)
        tile = np.ascontiguousarray(img[y0:y1, x0:x1])
        cv2.rectangle(tile, (0, 0), (70, 30), (0, 0, 0), -1)
        cv2.putText(tile, str(number), (6, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(tile)
        key[str(number)] = {"video": video.name, "frame": frame, "kind": kind}
        if len(tiles) == 4:
            cv2.imwrite(str(sheets / f"sheet_{(number - 1) // 4 + 1:03d}.jpg"), np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])]),
                        [cv2.IMWRITE_JPEG_QUALITY, 90])
            tiles = []
    if tiles:
        while len(tiles) < 4:
            tiles.append(np.zeros_like(tiles[0]))
        cv2.imwrite(str(sheets / f"sheet_{len(key) // 4 + 1:03d}.jpg"), np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])]))
    for r in readers.values():
        r.close()
    (out / "key").mkdir(exist_ok=True)
    (out / "key" / "key.json").write_text(json.dumps(key, indent=1))
    print(f"{len(key)} frames on {len(list(sheets.glob('*.jpg')))} sheets in {sheets}")


def score(tracks_dir: Path, out: Path) -> None:
    key = json.loads((out / "key" / "key.json").read_text())
    labels = json.loads((out / "labels.json").read_text())
    arena = owner_epm_arena()
    cache = {}
    rows = []
    for number, info in key.items():
        if number not in labels:
            continue
        if info["video"] not in cache:
            tracks = load_tracks(tracks_dir / f"{Path(info['video']).stem}_tracks.h5")
            cache[info["video"]] = (tracks, assign_zones(tracks, arena, ZoneRule(entry_depth_cm=0.0)))
        tracks, occ = cache[info["video"]]
        i = info["frame"]
        z = occ.zone_name(i) if np.isfinite(tracks.point("body_centre")[i, 0]) else None
        xy = tracks.point("body_centre")[i]
        border = min(abs(float(arena.signed_distance(n, xy[None])[0])) for n in arena.zone_names) if z else np.nan
        rows.append({"n": number, "kind": info["kind"], "label": labels[number],
                     "tracker": NAMES[z] if z else "not_found", "px_to_border": border})
    report = {}
    for kind in ("uniform", "near_change", "all"):
        sub = [r for r in rows if kind == "all" or r["kind"] == kind]
        clear = [r for r in sub if r["label"] not in ("on_a_line", "not_visible")]
        agree = [r for r in clear if r["label"] == r["tracker"]]
        report[kind] = {
            "frames": len(sub),
            "labelled_on_a_line": sum(r["label"] == "on_a_line" for r in sub),
            "labelled_not_visible": sum(r["label"] == "not_visible" for r in sub),
            "tracker_not_found": sum(r["tracker"] == "not_found" for r in sub),
            "clear_frames": len(clear),
            "agree": len(agree),
            "agreement": round(len(agree) / len(clear), 4) if clear else None,
            "disagreements": [{k: (round(v, 1) if isinstance(v, float) else v) for k, v in r.items()}
                              for r in clear if r["label"] != r["tracker"]],
        }
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["make", "score"])
    ap.add_argument("--tracks", default="eval/out/epm")
    ap.add_argument("--out", default="eval/out/blind_epm")
    a = ap.parse_args()
    (make if a.step == "make" else score)(Path(a.tracks), Path(a.out))
