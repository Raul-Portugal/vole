"""The owner's three tail-suspension videos (four mice each, side view) end to end: find each
mouse in its compartment, the movement signal, when each was hung, and the immobility measures.

    uv run python eval/tools/tst_real.py [--out eval/out/tst] [--reuse] [--threshold X]

Writes per video a track file, a picture of the movement signal per mouse, and summary.json.
The compartments were placed by hand from the walls seen in the pictures (the third video's
camera sits 5 pixels further left).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from vole.measures import ImmobilityRule, compute_assay, immobility, tail_suspension  # noqa: E402
from vole.tracking.compartments import even_compartments, track_compartments  # noqa: E402
from vole.tracks import load_tracks, save_tracks  # noqa: E402

FOLDER = Path("20261012/tst")
VIDEOS = sorted(FOLDER.glob("TST_*.mp4"))
RATE_TOP = 4.0  # top of the signal pictures: share of the body changing per second
SHIFT_X = {"TST_MIR365-368": -5.0}  # measured from the walls


def owner_compartments(video: Path):  # noqa: ANN201
    dx = SHIFT_X.get(video.stem[:14], 0.0)
    return even_compartments(192 + dx, 15, 1038 + dx, 615, 4, gap=18)


def animals(video: Path) -> list[str]:
    """MIR357-360 -> MIR357, MIR358, MIR359, MIR360 (left to right, as burned into the picture)."""
    code = video.stem.split("_")[1]
    first, last = code.split("-")
    prefix = "".join(c for c in first if not c.isdigit())
    a = int(first[len(prefix):])
    return [f"{prefix}{a + k}" for k in range(int(last) - a + 1)]


def signal_picture(tracks, rule: ImmobilityRule, names: list[str]) -> np.ndarray:  # noqa: ANN001
    """One strip per mouse: the smoothed movement rate over time (grey), the threshold (red),
    immobile stretches (blue band), not found (black band), window start (green line)."""
    w, h = 1600, 140
    t = tracks.time_s
    x = ((t - t[0]) / (t[-1] - t[0]) * (w - 1)).astype(int)
    strips = []
    for i, name in enumerate(names):
        img = np.full((h, w, 3), 255, np.uint8)
        imm = immobility(tracks, rule, i)

        y = lambda v: (h - 25 - np.clip(v / RATE_TOP, 0, 1) * (h - 35)).astype(int)  # noqa: E731
        img[h - 18:h - 10, x[imm.immobile]] = (200, 120, 40)
        img[h - 8:h, x[~imm.known]] = (0, 0, 0)
        ok = np.isfinite(imm.rate)
        ys = y(np.where(ok, imm.rate, 0.0))
        for k in np.flatnonzero(ok[:-1] & ok[1:]):
            cv2.line(img, (int(x[k]), int(ys[k])), (int(x[k + 1]), int(ys[k + 1])), (120, 120, 120), 1)
        ty = int(y(np.array([rule.threshold]))[0])
        cv2.line(img, (0, ty), (w, ty), (0, 0, 255), 1)
        start = tracks.attrs["trial_starts_s"][i]
        if start is not None:
            sx = int((start - t[0]) / (t[-1] - t[0]) * (w - 1))
            cv2.line(img, (sx, 0), (sx, h), (0, 160, 0), 2)
        cv2.putText(img, name, (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        strips.append(img)
    return np.vstack(strips)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="eval/out/tst")
    ap.add_argument("--reuse", action="store_true")
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--signal", default=None, help="changed_share or shape_change")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    definition = tail_suspension()
    if args.threshold is not None:
        definition = replace(definition, immobility_rule=replace(definition.immobility_rule, threshold=args.threshold))
    if args.signal is not None:
        definition = replace(definition, immobility_rule=replace(definition.immobility_rule, signal=args.signal))
    rule = definition.immobility_rule
    summary = {}
    for video in VIDEOS:
        arena = owner_compartments(video)
        path = out / f"{video.stem}_tracks.h5"
        t0 = time.perf_counter()
        if args.reuse and path.exists():
            tracks = load_tracks(path)
        else:
            tracks = track_compartments(video, arena)
            save_tracks(tracks, path)
        elapsed = time.perf_counter() - t0
        names = animals(video)
        for sig in ("changed_share", "shape_change"):
            cv2.imwrite(str(out / f"{video.stem}_{sig}.png"), signal_picture(tracks, replace(rule, signal=sig), names))
        per = {}
        for i, name in enumerate(names):
            r = compute_assay(tracks, arena, definition, individual=i)
            share = tracks.signals[rule.signal][:, i]
            per[name] = {
                "start_s": tracks.attrs["trial_starts_s"][i],
                "presence_start_s": (tracks.attrs.get("presence_starts_s") or tracks.attrs["trial_starts_s"])[i],
                "window_s": [round(v, 2) for v in r.window_s],
                "found_in_window": round(float(tracks.found(i)[(tracks.time_s >= r.window_s[0])
                                                              & (tracks.time_s < r.window_s[1])].mean()), 4),
                "median_area_px": float(np.nanmedian(tracks.area[:, i])),
                "changed_share_median": float(np.nanmedian(share)),
                **{k: (None if not np.isfinite(v) else round(float(v), 2)) for k, v in r.values.items()},
                "warnings": r.warnings,
            }
        summary[video.name] = {"seconds": round(elapsed, 1), "animals": per}
        print(video.name, json.dumps(per, indent=1))
    (out / "summary.json").write_text(json.dumps({"rule": rule.to_dict(), "videos": summary}, indent=1))


if __name__ == "__main__":
    main()
