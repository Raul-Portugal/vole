"""Analyse the owner's three plus-maze videos end to end and write results and pictures.

    uv run python eval/tools/epm_real.py [--out eval/out/epm]

The arena was fitted by hand to these videos (all three are framed identically). Its scale
assumes 30 cm arms, which is NOT confirmed by the owner: distances are provisional.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from vole.arena import Arena, plus_maze
from vole.export import write_frames_csv, write_long_csv, write_run_record, write_wide_csv
from vole.measures import ZoneRule, compute_assay, elevated_plus_maze
from vole.pipeline import analyse_video
from vole.tracks import FrameState, save_tracks
from vole.video import VideoReader

VIDEOS = sorted(Path("20261012/epm").glob("*.mp4"))


def owner_epm_arena() -> Arena:
    """Open arms left and right, closed arms up and down. The closed-arm zones are drawn out to
    the wall tops (y = 14 and 702), which perspective places beyond the floor ends."""
    arena = plus_maze((585, 360), arm_length_px=268, arm_width_px=52, open_axis="horizontal",
                      arm_length_cm=30.0, name="Owner's plus maze (30 cm arms assumed)")
    arena.zones["closed_1"] = np.array([[559, 14], [611, 14], [611, 334], [559, 334]], float)
    arena.zones["closed_2"] = np.array([[559, 386], [611, 386], [611, 702], [559, 702]], float)
    return arena


def path_picture(video: Path, analysis, arena: Arena) -> np.ndarray:
    with VideoReader(video) as reader:
        base = reader.read(30, "bgr")
    colours = {"open": (60, 200, 60), "closed": (60, 60, 230), "centre": (0, 200, 255)}
    for group, members in arena.groups.items():
        for z in members:
            cv2.polylines(base, [np.round(arena.zones[z]).astype(np.int32)], True, colours[group], 1, cv2.LINE_AA)
    occ = analysis.result.occupancy
    xy = analysis.result.motion.xy
    t0, t1 = analysis.result.window_s
    idx = np.flatnonzero(np.isfinite(xy[:, 0]) & (occ.time_s >= t0) & (occ.time_s < t1))
    for a, b in zip(idx[:-1], idx[1:], strict=True):
        if b - a > 3:
            continue
        name = occ.zone_name(int(b)) or ""
        group = next((g for g, m in arena.groups.items() if name in m), "centre")
        cv2.line(base, tuple(np.round(xy[a]).astype(int)), tuple(np.round(xy[b]).astype(int)),
                 colours[group], 1, cv2.LINE_AA)
    return base


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="eval/out/epm")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    arena = owner_epm_arena()
    definition = elevated_plus_maze()
    results, summary = {}, {}
    for video in VIDEOS:
        t0 = time.perf_counter()
        a = analyse_video(video, arena, definition)
        elapsed = time.perf_counter() - t0
        stem = video.stem
        save_tracks(a.tracks, out / f"{stem}_tracks.h5")
        write_frames_csv(out / f"{stem}_frames.csv", a.tracks, arena, a.result)
        write_run_record(out / f"{stem}_run.json", a.record)
        cv2.imwrite(str(out / f"{stem}_path.jpg"), path_picture(video, a, arena))
        results[video.name] = a.result
        state = a.tracks.state[:, 0]
        w0, w1 = a.result.window_s
        in_window = (a.tracks.time_s >= w0) & (a.tracks.time_s < w1)
        v = a.result.values
        # the same tracks under the two alternative entry rules
        alt = {}
        for label, rule in (("body centre, no depth", ZoneRule(entry_depth_cm=0.0)),
                            ("80% of body in zone", ZoneRule(point="body_share", body_share=0.8))):
            r = compute_assay(a.tracks, arena, replace(definition, zone_rule=rule))
            alt[label] = {k: round(r.values[k], 2) for k in
                          ("open_time", "closed_time", "centre_time", "open_entries", "closed_entries")}
        summary[video.name] = {
            "seconds_to_analyse": round(elapsed, 1),
            "times_real_time": round(float(a.tracks.time_s[-1]) / elapsed, 1),
            "trial_start_s": round(w0, 2), "window_end_s": round(w1, 2),
            "found_in_window": round(float(a.tracks.found(0)[in_window].mean()), 4),
            "doubtful_in_window": round(float((state[in_window] == FrameState.DOUBTFUL).mean()), 4),
            "default rule (centre, 2 cm depth)": {k: round(v[k], 2) for k in
                ("open_time", "closed_time", "centre_time", "unknown_time", "open_entries", "closed_entries",
                 "open_time_pct_of_arms", "open_entries_pct", "latency_open", "distance_total", "mean_speed")},
            **alt,
            "raw_distance_cm": round(a.result.motion.raw_distance_px(in_window) / arena.px_per_cm, 1),
            "warnings": a.result.warnings,
        }
    write_long_csv(out / "epm_results_long.csv", results)
    write_wide_csv(out / "epm_results_wide.csv", results)
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
