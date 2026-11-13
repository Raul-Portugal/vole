"""Feasibility test: how accurate is the outline-based nose and tail base on real mice?

Data: the DeepLabCut open-field set (CC-BY 4.0), 1,066 frames with snout, ears and tail base
labelled by a person. Each frame is analysed ON ITS OWN: no direction of travel, no continuity
between frames. That is the hardest case for telling head from tail, so the flip rate here is
an upper bound on what the tracker (which sees the whole video) should produce.

Run from the repository root:
    uv run python eval/spikes/nose_feasibility/run.py [--sheet out.jpg]
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from vole.tracking.classical.background import build_background
from vole.tracking.classical.segment import SegmentParams, find_candidates
from vole.tracking.classical.shape import analyse_shape

DATA = Path("eval/data/dlc-openfield/openfield-Pranav-2018-08-20/labeled-data")
TARGET_BODY_PX = 70.0  # analyse at a size typical of assay videos


def read_labels(folder: Path) -> dict[str, np.ndarray]:
    """file name -> (4, 2) array: snout, left ear, right ear, tail base (NaN where unlabelled)."""
    out = {}
    with open(next(folder.glob("CollectedData_*.csv")), newline="") as f:
        rows = list(csv.reader(f))
    for row in rows[3:]:
        vals = [float(v) if v not in ("", "nan", "NaN") else np.nan for v in row[1:9]]
        out[Path(row[0]).name] = np.array(vals, float).reshape(4, 2)
    return out


def analyse_folder(folder: Path, tiles: list) -> list[dict]:
    """Analyse one recording. A folder may mix picture sizes; each size is handled as its own
    camera view, with its own background."""
    labels = read_labels(folder)
    names = sorted(n for n in labels if (folder / n).exists())
    images = {n: cv2.imread(str(folder / n), cv2.IMREAD_GRAYSCALE) for n in names}
    if len({im.shape for im in images.values()}) != 1:
        return []  # every frame is a different crop of the camera picture: no common background
    return _analyse_view(folder, names, [images[n] for n in names], labels, tiles)


def _analyse_view(folder: Path, names: list[str], full: list, labels: dict, tiles: list) -> list[dict]:
    body_px = np.nanmedian([np.hypot(*(labels[n][0] - labels[n][3])) for n in names])
    scale = min(1.0, TARGET_BODY_PX / body_px)
    small = [cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else im
             for im in full]
    background = build_background(np.stack(small), "dark")
    expected_area = 0.27 * (body_px * scale) ** 2  # the tracker's figure for a mouse
    params = SegmentParams(min_area=0.15 * expected_area)
    rows = []
    for name, im, im_full in zip(names, small, full, strict=True):
        lab = labels[name]
        snout, tail = lab[0], lab[3]
        if not (np.isfinite(snout).all() and np.isfinite(tail).all()):
            continue
        length = float(np.hypot(*(snout - tail)))
        row = {"folder": folder.name, "name": name, "view": f"{im_full.shape[1]}x{im_full.shape[0]}",
               "length_px": length, "found": False}
        # choose as the tracker does: animal-sized, then the strongest
        cands = [c for c in find_candidates(im, background, params)
                 if 0.3 * expected_area <= c.core_area <= 3.0 * expected_area]
        cands.sort(key=lambda c: c.core_area * c.strength, reverse=True)
        shape = None
        if cands:
            c = cands[0]
            shape = analyse_shape(c.core, c.loose, offset=(c.x0, c.y0), difference=c.difference,
                                  boundary=c.boundary)
        if shape is not None:
            nose = np.array(shape.nose) / scale
            tb = np.array(shape.tail_base) / scale
            flipped = np.dot(nose - tb, snout - tail) < 0
            n_ok, t_ok = (tb, nose) if flipped else (nose, tb)  # error if the ends were named right
            ang = np.arctan2(*(nose - tb)[::-1]) - np.arctan2(*(snout - tail)[::-1])
            row.update(
                found=True, flipped=bool(flipped), tail_found=shape.tail_found,
                evidence=shape.head_evidence,
                nose_err=float(np.hypot(*(nose - snout))),
                tail_err=float(np.hypot(*(tb - tail))),
                nose_err_if_ends_right=float(np.hypot(*(n_ok - snout))),
                tail_err_if_ends_right=float(np.hypot(*(t_ok - tail))),
                heading_err_deg=float(abs(np.degrees(np.arctan2(np.sin(ang), np.cos(ang))))),
                centre_offset=float(_distance_to_segment(np.array(shape.centre) / scale, snout, tail)),
            )
            if len(tiles) < 24 and (len(rows) % 9 == 0):
                tiles.append(_tile(im_full, lab, nose, tb, np.array(shape.centre) / scale, flipped))
        rows.append(row)
    return rows


def _distance_to_segment(p, a, b):
    ab = b - a
    t = np.clip(np.dot(p - a, ab) / np.dot(ab, ab), 0, 1)
    return np.hypot(*(p - (a + t * ab)))


def _tile(im, lab, nose, tb, centre, flipped, size=200):
    vis = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    for p, col in ((lab[0], (0, 255, 0)), (lab[3], (255, 128, 0))):  # human: green snout, blue tail base
        cv2.circle(vis, (int(p[0]), int(p[1])), 5, col, 1)
    cv2.drawMarker(vis, (int(nose[0]), int(nose[1])), (0, 0, 255), cv2.MARKER_CROSS, 9, 1)  # ours: red nose
    cv2.drawMarker(vis, (int(tb[0]), int(tb[1])), (0, 255, 255), cv2.MARKER_CROSS, 9, 1)  # ours: yellow tail
    cv2.circle(vis, (int(centre[0]), int(centre[1])), 2, (255, 0, 255), -1)
    c = np.nanmean(lab, axis=0).astype(int)
    half = int(max(60, 1.1 * np.hypot(*(lab[0] - lab[3]))))
    x0, y0 = max(c[0] - half, 0), max(c[1] - half, 0)
    crop = vis[y0 : y0 + 2 * half, x0 : x0 + 2 * half]
    return cv2.resize(crop, (size, size))


def summarise(rows: list[dict]) -> dict:
    n = len(rows)
    found = [r for r in rows if r["found"]]
    if not found:
        return {"frames": n, "found_rate": 0.0}

    def pct(key, q, sub=found, rel=True):
        v = np.array([r[key] / (r["length_px"] if rel else 1.0) for r in sub])
        return float(np.percentile(v, q) * (100 if rel else 1))

    right = [r for r in found if not r["flipped"]]
    with_tail = [r for r in found if r["tail_found"]]
    sure = [r for r in found if r["evidence"] >= 0.6]
    return {
        "frames": n,
        "found_rate": len(found) / n,
        "median_body_length_px": float(np.median([r["length_px"] for r in rows])),
        "tail_visible_rate": len(with_tail) / len(found),
        "head_tail_wrong_rate_single_frame": 1 - len(right) / len(found),
        "head_tail_wrong_rate_when_tail_seen": (
            sum(r["flipped"] for r in with_tail) / len(with_tail) if with_tail else float("nan")),
        "share_of_frames_with_strong_evidence": len(sure) / len(found),
        "head_tail_wrong_rate_when_evidence_strong": (
            sum(r["flipped"] for r in sure) / len(sure) if sure else float("nan")),
        "nose_error_pct_body_if_ends_right": {"median": pct("nose_err_if_ends_right", 50), "p90": pct("nose_err_if_ends_right", 90)},
        "tail_base_error_pct_body_if_ends_right": {"median": pct("tail_err_if_ends_right", 50), "p90": pct("tail_err_if_ends_right", 90)},
        "nose_error_px_if_ends_right": {"median": pct("nose_err_if_ends_right", 50, rel=False), "p90": pct("nose_err_if_ends_right", 90, rel=False)},
        "heading_error_deg_when_right": {"median": pct("heading_err_deg", 50, right, rel=False), "p90": pct("heading_err_deg", 90, right, rel=False)},
        "body_centre_distance_from_snout_tail_line_pct_body": {"median": pct("centre_offset", 50), "p90": pct("centre_offset", 90)},
    }


# Recordings whose failure cases were looked at while the method was adjusted. The others were
# never inspected and serve as an untouched check.
LOOKED_AT = {"m1s1", "m1s2", "m2s1"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", default=None, help="write a contact sheet of overlays here")
    ap.add_argument("--json", default=None)
    ap.add_argument("--body-px", type=float, default=70.0,
                    help="analyse with the animal shrunk to this many pixels long")
    args = ap.parse_args()
    globals()["TARGET_BODY_PX"] = args.body_px
    rows, tiles, skipped = [], [], []
    for folder in sorted(p for p in DATA.iterdir() if p.is_dir()):
        got = analyse_folder(folder, tiles)
        if got:
            rows += got
        else:
            skipped.append(folder.name)
    report = {
        "all_usable_frames": summarise(rows),
        "recordings_inspected_during_tuning": summarise([r for r in rows if r["folder"] in LOOKED_AT]),
        "recordings_never_inspected": summarise([r for r in rows if r["folder"] not in LOOKED_AT]),
        "per_recording": {f: summarise([r for r in rows if r["folder"] == f])
                          for f in sorted({r["folder"] for r in rows})},
        "skipped_recordings": skipped,
        "why_skipped": "each frame is a different crop of the camera picture, so no common "
                       "empty-arena picture can be built from the labelled frames alone",
    }
    print(json.dumps(report, indent=1))
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=1))
    if args.sheet and tiles:
        tiles = tiles[: len(tiles) - len(tiles) % 6]
        sheet = np.vstack([np.hstack(tiles[i : i + 6]) for i in range(0, len(tiles), 6)])
        cv2.imwrite(args.sheet, sheet)


if __name__ == "__main__":
    main()
