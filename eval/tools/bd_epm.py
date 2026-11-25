"""Plus maze on BehaviorDEPOT's demo 3: Vole against the authors' own analysis, on their zones.

    uv run python eval/tools/bd_epm.py [--out eval/out/bd_epm] [--reuse]

Data (eval/data/behaviordepot, not in git): Gabriel et al. (2022) eLife 11:e74314, BehaviorDEPOT,
GPL-3.0, evaluation only. Demo 3: a mouse with a head implant and cable on a plus maze turned 45
degrees, 1280 x 720, 60 fps, 8.3 minutes; with the authors' DeepLabCut tracking (nose, ears, tail
base, implant; `DLC_resnet101_EPMJan24`) and BehaviorDEPOT's analysis of it (`demo3_analyzed`:
the five zone outlines they used, the zone of every frame, and the totals). Their stored calibration,
23 px/cm (the value their wiki gives for demo 2), would make the arms 12-15 cm long and the mouse a
third of its expected size in the picture, so Vole's tracker rejected it (found on 7% of frames); the
scale here comes from the mouse instead: the 90th percentile of DeepLabCut's nose-to-tail-base
distance taken as 9 cm (assumed). Zone times and entries do not depend on the scale. No person scored
it: the reference is another tool's pipeline, not a person.

Vole's arena is their five outlines, unchanged, so the comparison is about finding the animal and
the zone rule, not the drawing of the maze:
* frame by frame, which zone, Vole's body centre against BehaviorDEPOT's own zone of the frame;
* which of DeepLabCut's points (or their mean) reproduces BehaviorDEPOT's zones best (what their rule reads);
* Vole's body centre against DeepLabCut's (the middle of the ears and the tail base), in pixels and cm;
* time and entries per zone: BehaviorDEPOT's totals, Vole with the body centre and no entry rule (as
  theirs), and Vole's default plus-maze rule.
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
import scipy.io as sio

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from vole.arena.model import Arena  # noqa: E402
from vole.measures import compute_assay  # noqa: E402
from vole.measures.definitions import elevated_plus_maze  # noqa: E402
from vole.measures.zones import ZoneRule  # noqa: E402
from vole.pipeline import track  # noqa: E402
from vole.pose.importers import read_dlc_results  # noqa: E402
from vole.tracks import load_tracks, save_tracks  # noqa: E402

DATA = REPO / "eval" / "data" / "behaviordepot"
VIDEO = DATA / "videos" / "demo3_video.mp4"
DLC = DATA / "demo3" / "demo3_tracking.csv"
ANALYSED = DATA / "demo3" / "demo3_analyzed"
THEIRS = {"O1": "open_1", "O2": "open_2", "C1": "closed_1", "C2": "closed_2", "Center": "centre"}
MIN_SCORE = 0.9


def load_theirs():  # noqa: ANN201
    p = sio.loadmat(ANALYSED / "Params.mat", squeeze_me=True, struct_as_record=False)["Params"]
    b = sio.loadmat(ANALYSED / "Behavior.mat", squeeze_me=True, struct_as_record=False)["Behavior"].EPM
    zones = {THEIRS[lab]: np.asarray(lim, float) for lab, lim in zip(p.EPM.ROI_Labels, p.EPM.ROI_Limits, strict=True)}
    per_frame = {THEIRS[lab]: np.asarray(getattr(p.EPM, lab).inROIvector, bool) for lab in THEIRS}
    totals = {"open_s": float(b.Open.TotalTime), "closed_s": float(b.Closed.TotalTime),
              "centre_s": float(b.Center.TotalTime), "open_entries": int(b.Open.Entries),
              "closed_entries": int(b.Closed.Entries), "centre_entries": int(b.Center.Entries),
              "open_pct": round(100 * float(b.Open.PercentTime), 2)}
    return zones, per_frame, totals, float(p.px2cm)


def zone_of(points: np.ndarray, zones: dict[str, np.ndarray]) -> np.ndarray:
    """The zone each point is in ("" outside every zone or unknown); first match in a fixed order."""
    out = np.full(len(points), "", dtype=object)
    for name, poly in zones.items():
        c = np.asarray(poly, np.float32).reshape(-1, 1, 2)
        for i in np.flatnonzero(np.isfinite(points[:, 0]) & (out == "")):
            if cv2.pointPolygonTest(c, (float(points[i, 0]), float(points[i, 1])), False) >= 0:
                out[i] = name
    return out


def group(z: np.ndarray) -> np.ndarray:
    return np.array([s.split("_")[0] if s else "" for s in z], dtype=object)


def dlc_points(table, frames: np.ndarray) -> dict[str, np.ndarray]:  # noqa: ANN001
    ok = (frames >= 0) & (frames < table.n_rows)
    out = {}
    for name in table.points:
        k = table.points.index(name)
        xy = np.full((len(frames), 2), np.nan)
        sc = np.zeros(len(frames))
        xy[ok], sc[ok] = table.xy[frames[ok], 0, k], table.score[frames[ok], 0, k]
        xy[sc <= MIN_SCORE] = np.nan
        out[name] = xy
    out["ears_tail_mid"] = ((out["LeftEar"] + out["RightEar"]) / 2 + out["Tailbase"]) / 2
    with np.errstate(all="ignore"):
        allp = np.stack([table.xy[np.clip(frames, 0, table.n_rows - 1), 0, k] for k in range(len(table.points))])
    out["mean_of_all"] = np.nanmean(allp, axis=0)  # their centroid of every point, whatever its likelihood
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "eval" / "out" / "bd_epm"))
    ap.add_argument("--reuse", action="store_true")
    ap.add_argument("--grow", type=float, default=0.0,
                    help="track with every zone widened by this many pixels (measures stay on their zones)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    zones, their_frames, their_totals, their_px2cm = load_theirs()
    table = read_dlc_results(DLC)
    k_n, k_t = table.points.index("Nose"), table.points.index("Tailbase")
    good = (table.score[:, 0, k_n] > MIN_SCORE) & (table.score[:, 0, k_t] > MIN_SCORE)
    px2cm = float(np.percentile(np.hypot(*(table.xy[good, 0, k_n] - table.xy[good, 0, k_t]).T), 90)) / 9.0
    arena = Arena("BehaviorDEPOT demo 3 plus maze (their zones, scale from the mouse)", zones, px_per_cm=px2cm,
                  groups={"open": ["open_1", "open_2"], "closed": ["closed_1", "closed_2"], "centre": ["centre"]},
                  kind="plus_maze")
    tf = out / "demo3.vole-tracks.nc"
    started = time.monotonic()
    if a.reuse and tf.exists():
        vole = load_tracks(tf)
    else:
        tracking_arena = arena
        if a.grow:
            grown = {}
            for name, poly in zones.items():
                c = poly.mean(axis=0)
                grown[name] = c + (poly - c) * (1 + a.grow / np.linalg.norm(poly - c, axis=1, keepdims=True))
            tracking_arena = replace(arena, zones=grown)
        vole = track(VIDEO, tracking_arena, "dark", 9.0)
        save_tracks(vole, tf)
    n = len(next(iter(their_frames.values())))
    # their zone of every frame (their frame i = video frame i)
    theirs = np.full(n, "", dtype=object)
    for name, v in their_frames.items():
        theirs[v & (theirs == "")] = name
    t_idx = vole.frame.astype(int)
    keep = t_idx < n
    th = theirs[t_idx[keep]]

    # which DeepLabCut point reproduces their zones (on their frames)
    pts = dlc_points(table, t_idx[keep])
    which = {}
    for name, xy in pts.items():
        z = zone_of(xy, zones)
        known = z != ""
        which[name] = {"same_zone_share": round(float(np.mean(z[known] == th[known])), 4) if known.any() else None,
                       "known_share": round(float(np.mean(known)), 4)}

    vc = vole.point("body_centre")[keep]
    vz = zone_of(vc, zones)
    both = (vz != "") & (th != "")
    ref = pts["ears_tail_mid"]
    d = np.hypot(*(vc - ref).T)
    d = d[np.isfinite(d)]
    # time-weighted (60 fps; Vole's own timestamps)
    dt = np.diff(np.r_[vole.time_s, vole.time_s[-1] + np.median(np.diff(vole.time_s))])[keep]
    res = {
        "video": VIDEO.name, "frames": int(keep.sum()), "px_per_cm_theirs": their_px2cm,
        "px_per_cm_used": round(px2cm, 2), "tracking_zones_grown_px": a.grow,
        "vole_found_share": round(float(np.mean(vole.found(0))), 4),
        "their_zone_known_share": round(float(np.mean(th != "")), 4),
        "dlc_point_reproducing_their_zones": which,
        "frame_zone_vole_vs_theirs": {
            "same_zone_share": round(float(np.sum(dt[both][vz[both] == th[both]]) / np.sum(dt[both])), 4),
            "same_group_share": round(float(np.sum(dt[both][group(vz[both]) == group(th[both])]) / np.sum(dt[both])), 4),
            "seconds_compared": round(float(np.sum(dt[both])), 1),
            "seconds_vole_outside_zones": round(float(np.sum(dt[(vz == "") & (th != "")])), 1),
            "seconds_theirs_outside_zones": round(float(np.sum(dt[(th == "") & (vz != "")])), 1)},
        "body_centre_vs_dlc": {"n_frames": int(d.size), "median_px": round(float(np.median(d)), 1),
                               "p95_px": round(float(np.percentile(d, 95)), 1),
                               "median_cm": round(float(np.median(d)) / px2cm, 2),
                               "p95_cm": round(float(np.percentile(d, 95)) / px2cm, 2)},
        "totals": {"behaviordepot": their_totals},
    }
    # Vole's measures over the whole video: their rule (body centre, no entry depth) and Vole's default
    base = elevated_plus_maze()
    dur = float(vole.time_s[-1] - vole.time_s[0]) + 0.02
    for label, rule in (("vole_body_centre_no_entry_rule", ZoneRule(point="body_centre", entry_depth_cm=0.0,
                                                                      min_visit_s=0.0, max_gap_s=0.5)),
                        ("vole_default_rule", base.zone_rule)):
        r = compute_assay(vole, arena, replace(base, zone_rule=rule), start_s=float(vole.time_s[0]), duration_s=dur)
        res["totals"][label] = {k: (None if v is None or not np.isfinite(v) else round(float(v), 2))
                                for k, v in r.values.items()
                                if k in ("open_time", "closed_time", "centre_time", "open_entries", "closed_entries",
                                         "open_time_pct", "open_entries_pct", "unknown_time", "centre_time_on")}
    # DeepLabCut's point that reproduces BehaviorDEPOT's zones, through Vole's body-centre rule (gaps up to
    # 0.5 s bridged): separates the tracking from the counting of entries
    from vole.tracks import FrameState, Tracks

    dt_tr = Tracks.empty(vole.time_s[keep], frame=vole.frame[keep])
    dt_tr.position[:, 0, dt_tr.keypoint_index("body_centre")] = pts["ears_tail_mid"]
    have = np.isfinite(pts["ears_tail_mid"][:, 0])
    dt_tr.state[:, 0] = np.where(have, FrameState.GOOD, FrameState.NOT_FOUND)
    r = compute_assay(dt_tr, arena, replace(base, zone_rule=ZoneRule(point="body_centre", entry_depth_cm=0.0,
                                                                     min_visit_s=0.0, max_gap_s=0.5)),
                      start_s=float(vole.time_s[0]), duration_s=dur)
    res["totals"]["dlc_point_through_vole_body_centre_rule"] = {
        k: round(float(r.values[k]), 2) for k in ("open_time", "closed_time", "centre_time", "unknown_time",
                                                  "open_entries", "closed_entries")}
    res["seconds"] = round(time.monotonic() - started, 1)
    (out / "summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
