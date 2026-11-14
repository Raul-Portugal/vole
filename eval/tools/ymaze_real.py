"""Analyse the owner's three Y-maze videos end to end and write results and pictures.

    uv run python eval/tools/ymaze_real.py [--out eval/out/ymaze] [--arm-cm 50]

The arena was fitted by hand to these videos (all three are framed identically): arm A points
down, B up and to the right, C up and to the left, as the paper labels beside the maze say. The
end of arm A is cut off by the bottom of the picture. The scale assumes 50 cm arms, which is NOT
confirmed by the owner (it makes the mice about 9 cm long, as they are in the plus-maze videos
if those arms are 30 cm): distances are provisional, and so is the entry depth in pixels.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from vole.arena import Arena, y_maze
from vole.export import write_frames_csv, write_long_csv, write_run_record, write_wide_csv
from vole.measures import ZoneRule, compute_assay, y_maze_alternation
from vole.pipeline import measure, track
from vole.tracks import FrameState, load_tracks, save_tracks
from vole.video import VideoReader

VIDEOS = sorted(Path("20261012/ymaze").glob("*.mp4"))
SEQUENCE_KEYS = ("arm_sequence", "start_arm")
VALUE_KEYS = ("arm_entries", "alternations", "alternation_pct", "same_arm_returns", "alternate_arm_returns",
              "alternation_pct_per_entry", "alternation_pct_without_returns", "alternation_pct_with_start",
              "arm_a_entries", "arm_b_entries", "arm_c_entries", "arm_a_time", "arm_b_time", "arm_c_time",
              "centre_time", "unknown_time", "distance_total", "mean_speed")


def owner_y_arena(arm_cm: float = 50.0, shift: tuple[float, float] = (0.0, 0.0)) -> Arena:
    """Arms B and C are drawn 32 pixels past the end of the floor, out to the top of the end
    walls, because the walls lean outward in the picture and a mouse sniffing at the end wall has
    its head over that wall. This did NOT cure the loss of the animal at the ends of those arms
    (found in 96.0%, 98.3%, 98.4% of the test with either outline); the cause is still open. The
    scale is taken from the floor length of an arm, 400 pixels."""
    arena = y_maze((632 + shift[0], 302 + shift[1]), arm_length_px=400, arm_width_px=116, rotation_deg=180,
                   clockwise=False, arm_lengths_px={"b": 432, "c": 432},
                   name=f"Owner's Y-maze ({arm_cm:g} cm arms assumed)")
    arena.calibrate(400.0, arm_cm)
    return arena


def path_picture(video: Path, analysis, arena: Arena) -> np.ndarray:
    with VideoReader(video) as reader:
        base = reader.read(30, "bgr")
    colours = {"arm_a": (60, 200, 60), "arm_b": (230, 120, 40), "arm_c": (60, 60, 230), "centre": (0, 200, 255)}
    for z, poly in arena.zones.items():
        cv2.polylines(base, [np.round(poly).astype(np.int32)], True, colours[z], 1, cv2.LINE_AA)
    occ = analysis.result.occupancy
    xy = analysis.result.motion.xy
    t0, t1 = analysis.result.window_s
    idx = np.flatnonzero(np.isfinite(xy[:, 0]) & (occ.time_s >= t0) & (occ.time_s < t1))
    for a, b in zip(idx[:-1], idx[1:], strict=True):
        if b - a > 3:
            continue
        cv2.line(base, tuple(np.round(xy[a]).astype(int)), tuple(np.round(xy[b]).astype(int)),
                 colours.get(occ.zone_name(int(b)) or "", (200, 200, 200)), 1, cv2.LINE_AA)
    return base


def _numbers(result) -> dict:
    out = {k: result.texts.get(k, "") for k in SEQUENCE_KEYS}
    out.update({k: (None if np.isnan(result.values[k]) else round(result.values[k], 2)) for k in VALUE_KEYS})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="eval/out/ymaze")
    ap.add_argument("--arm-cm", type=float, default=50.0)
    ap.add_argument("--reuse", action="store_true", help="measure again from track files already in --out")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    arena = owner_y_arena(args.arm_cm)
    definition = y_maze_alternation()
    results, summary = {}, {}
    for video in VIDEOS:
        stem = video.stem
        t0 = time.perf_counter()
        if args.reuse and (out / f"{stem}_tracks.h5").exists():
            tracks = load_tracks(out / f"{stem}_tracks.h5")
        else:
            tracks = track(video, arena)
        elapsed = time.perf_counter() - t0
        a = measure(video, tracks, arena, definition)
        save_tracks(a.tracks, out / f"{stem}_tracks.h5")
        write_frames_csv(out / f"{stem}_frames.csv", a.tracks, arena, a.result)
        write_run_record(out / f"{stem}_run.json", a.record)
        cv2.imwrite(str(out / f"{stem}_path.jpg"), path_picture(video, a, arena))
        results[video.name] = a.result
        state = a.tracks.state[:, 0]
        w0, w1 = a.result.window_s
        in_window = (a.tracks.time_s >= w0) & (a.tracks.time_s < w1)
        # the same tracks under other entry rules, another assumed scale, and the arena moved
        alt = {}
        for label, rule in (("body centre, no depth", ZoneRule(entry_depth_cm=0.0)),
                            ("body centre, 1 cm depth", ZoneRule(entry_depth_cm=1.0)),
                            ("body centre, 3 cm depth", ZoneRule(entry_depth_cm=3.0)),
                            ("85% of body in zone", ZoneRule(point="body_share", body_share=0.85))):
            r = compute_assay(a.tracks, arena, replace(definition, zone_rule=rule))
            alt[label] = {k: _numbers(r)[k] for k in ("arm_sequence", "arm_entries", "alternation_pct",
                                                      "same_arm_returns")}
        r35 = compute_assay(a.tracks, owner_y_arena(35.0), definition)
        alt["35 cm arms assumed"] = {k: _numbers(r35)[k] for k in ("arm_sequence", "arm_entries",
                                                                  "alternation_pct", "distance_total")}
        moved = {}
        for dx, dy in ((6, 0), (-6, 0), (0, 6), (0, -6)):
            r = compute_assay(a.tracks, owner_y_arena(args.arm_cm, (dx, dy)), definition)
            moved[f"{dx:+d},{dy:+d} px"] = {k: _numbers(r)[k] for k in ("arm_sequence", "alternation_pct")}
        summary[video.name] = {
            "seconds_to_track": round(elapsed, 1),
            "times_real_time": round(float(a.tracks.time_s[-1]) / elapsed, 1) if not args.reuse else None,
            "trial_start_s": round(w0, 2), "window_end_s": round(w1, 2),
            "found_in_window": round(float(a.tracks.found(0)[in_window].mean()), 4),
            "doubtful_in_window": round(float((state[in_window] == FrameState.DOUBTFUL).mean()), 4),
            "default rule (centre, 2 cm depth)": _numbers(a.result),
            **alt,
            "arena moved": moved,
            "warnings": a.result.warnings,
        }
    write_long_csv(out / "ymaze_results_long.csv", results)
    write_wide_csv(out / "ymaze_results_wide.csv", results)
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
