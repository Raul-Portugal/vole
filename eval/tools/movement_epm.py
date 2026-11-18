"""Vole's fast tracker on a fourth lab's plus maze, against SLEAP's tracking of the same video.

    uv run python eval/tools/movement_epm.py [--reuse]

Data: the `movement` project's test data (gin.g-node.org/neuroinformatics/movement-test-data, CC BY 4.0;
shared by N. Sirmpilatze, Sainsbury Wellcome Centre): one mouse on an elevated plus maze with tall closed-arm
walls seen in perspective, 1300 x 1028, 30 fps, 10 minutes, and SLEAP's predictions (a model, not a person).
The maze was fitted by eye on one frame; the scale assumes 30 cm open arms (not given with the data), so
distances are compared in pixels and as a share of the mouse's length. Writes eval/out/movement_epm/summary.json
and copies it to eval/results/movement_epm/.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from vole.arena import plus_maze  # noqa: E402
from vole.measures.definitions import elevated_plus_maze  # noqa: E402
from vole.measures.engine import compute_assay  # noqa: E402
from vole.pose.importers import read_pose_file, suggest_frame_offset, table_to_tracks  # noqa: E402
from vole.tracks.io import load_tracks, save_tracks  # noqa: E402

D = REPO / "eval" / "data" / "movement_sleap"
VIDEO = D / "single-mouse_EPM_video.mp4"
SLEAP = D / "SLEAP_single-mouse_EPM.analysis.h5"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse", action="store_true")
    a = ap.parse_args()
    out = REPO / "eval" / "out" / "movement_epm"
    out.mkdir(parents=True, exist_ok=True)
    # fitted by eye on frame 600: centre square 593-708 x 460-575; open arms end at x 335 and 975
    arena = plus_maze((651.0, 517.5), 260.0, 115.0, open_axis="horizontal",
                      arm_lengths_px={"left": 258.0, "right": 266.0, "up": 460.0, "down": 454.0}, arm_length_cm=30.0)
    table = read_pose_file(SLEAP)
    sn, tb = table.points.index("snout"), table.points.index("tail_base")
    body_px = float(np.nanmedian(np.hypot(*(table.xy[:, 0, sn] - table.xy[:, 0, tb]).T)))
    length_cm = body_px / arena.px_per_cm
    from vole.pipeline import track

    tf = out / "vole.vole-tracks.nc"
    if a.reuse and tf.exists():
        vole = load_tracks(tf)
    else:
        vole = track(VIDEO, arena, "dark", length_cm)
        save_tracks(vole, tf)
    offset, scores = suggest_frame_offset(table, vole, point="centre")
    ref = table_to_tracks(table, vole.time_s, mapping={"body_centre": "centre"}, min_score=0.9, frame_offset=offset)
    pv, pr = vole.point("body_centre"), ref.point("body_centre")
    both = np.isfinite(pv[:, 0]) & np.isfinite(pr[:, 0])
    d = np.hypot(*(pv[both] - pr[both]).T)
    defn = elevated_plus_maze()
    start = vole.attrs.get("trial_start_s") or 0.0
    rv = compute_assay(vole, arena, defn, start_s=start)
    ref06 = table_to_tracks(table, vole.time_s, mapping={"body_centre": "centre"}, min_score=0.6, frame_offset=offset)
    rr = compute_assay(ref06, arena, defn, start_s=start)  # measures: SLEAP's points at the usual 0.6 cut-off
    keys = ("open_time", "closed_time", "centre_time", "open_entries", "closed_entries")
    summary = {
        "video": VIDEO.name, "frames": int(vole.n_frames), "sleap_row_offset": offset,
        "mouse_length_px": round(body_px, 1), "assumed_px_per_cm": round(arena.px_per_cm, 3),
        "vole_found_share": round(float(vole.found().mean()), 4),
        "sleap_confident_share": round(float(np.isfinite(pr[:, 0]).mean()), 4),
        "sleap_share_over_0.6": round(float(np.isfinite(ref06.point("body_centre")[:, 0]).mean()), 4),
        "unknown_time_s": {"vole": round(rv.values["unknown_time"], 2), "sleap": round(rr.values["unknown_time"], 2)},
        "centre_distance_px": {"median": round(float(np.median(d)), 2), "p95": round(float(np.percentile(d, 95)), 2),
                               "median_pct_length": round(float(100 * np.median(d) / body_px), 2),
                               "share_over_quarter_length": round(float(np.mean(d > body_px / 4)), 4),
                               "n": int(both.sum())},
        "trial_start_s": start,
        "measures": {k: {"vole": round(rv.values[k], 2), "sleap": round(rr.values[k], 2)} for k in keys},
        "zone_same_share_where_both_sure": round(float(np.mean(rv.occupancy.zone[both] == rr.occupancy.zone[both])), 4),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    dst = REPO / "eval" / "results" / "movement_epm"
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy(out / "summary.json", dst / "summary.json")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
