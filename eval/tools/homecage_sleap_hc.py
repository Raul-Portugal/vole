"""Home-cage mode on a real overhead home-cage clip with a person's points on every frame (SLEAP's "mice_hc" clip).

    uv run python eval/tools/homecage_sleap_hc.py [--data DIR] [--reuse]

Data: the tracking clip of SLEAP's ``mice_hc`` set (Pereira et al. 2022; ``legacy.sleap.ai/datasets.html``; no
licence stated on the page, so internal use only, never redistributed): two white Swiss Webster mice (a male and a
female) in a clear home cage on light bedding, filmed from above in greyscale (infrared-looking), 1280 x 1024 at
25 frames/s, 2,560 frames (102 s). The clip's .slp holds people's points (user instances, none from a prediction)
for both mice on every frame, with their identities: snout, ears, tail base, tail tip. Files in ``--data``
(default D:/vole-data/homecage/real/sleap_mice_hc: ``clip.mp4``, ``clip.slp``).

Run as the "Home-cage study" window runs it (``vole.homecage.workspace``: one cage, one file named with a made-up
start time, about five tracked frames a second, cage mode, mice lighter than the floor), and, for comparison, the
several-animal tracker on every frame without cage mode. Judged against the person, on the tracked frames:
- found: a person's mouse counts as found when a tracked animal's centre is within half a body length of it
  (Hungarian pairing); the centre is compared with the middle of the person's ears and tail base;
- names: which tracked animal is the person's track 0, kept for the whole clip (as tracked, nothing reviewed);
- the home-cage measures (distance, time moving, time near) from Vole's tracks against the same from the
  person's points. Writes eval/results/homecage/sleap_mice_hc.json.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

DATA = Path(os.environ.get("VOLE_DATA", "D:/vole-data")) / "homecage" / "real" / "sleap_mice_hc"
RESULT = REPO / "eval" / "results" / "homecage" / "sleap_mice_hc.json"
LENGTH_CM = 9.0
FLOOR = [(395, 245), (915, 240), (805, 800), (540, 800)]  # the bedding (perspective: a trapezoid), looked at
START = dt.datetime(2026, 1, 5, 20, 0, 0)  # made up: the clip gives no clock


def person(slp: Path, n_frames: int, fps: float):  # noqa: ANN201
    """The person's points as Tracks (two individuals, keypoints body_centre + the five points)."""
    import h5py

    from vole.tracks import FrameState, Outlines, Tracks

    nodes = ["earR", "tb", "earL", "tt", "snout"]
    tr = Tracks.empty(np.arange(n_frames) / fps, individuals=["track_0", "track_1"],
                      keypoints=["body_centre", *nodes])
    with h5py.File(slp, "r") as f:
        frames, inst, pts = f["frames"][:], f["instances"][:], f["points"][:]
    for fr in frames:
        for i in range(fr["instance_id_start"], fr["instance_id_end"]):
            r = inst[i]
            if r["track"] < 0:
                continue
            p = pts[r["point_id_start"]:r["point_id_end"]]
            xy = np.where(p["visible"][:, None], np.c_[p["x"], p["y"]], np.nan)
            tr.position[fr["frame_idx"], r["track"], 1:] = xy
    p = tr.position
    ears = np.nanmean(p[:, :, [1, 3]], axis=2)
    centre = (ears + p[:, :, 2]) / 2.0  # between the ears' middle and the tail base
    tr.position[:, :, 0] = centre
    nose, tail = p[:, :, 5], p[:, :, 2]
    tr.length[:] = np.linalg.norm(nose - tail, axis=-1)
    tr.orientation[:] = np.arctan2(nose[..., 1] - tail[..., 1], nose[..., 0] - tail[..., 0])
    found = np.isfinite(centre).all(-1)
    tr.state[:] = np.where(found, FrameState.GOOD, FrameState.NOT_FOUND)
    tr.outlines = Outlines.from_polygons([[None, None] for _ in range(n_frames)])
    return tr


def rows_of(tr, rows: np.ndarray):  # noqa: ANN001, ANN201
    """The tracks on the given rows only (the person's on the frames Vole tracked)."""
    return dataclasses.replace(
        tr, time_s=tr.time_s[rows], frame=rows, position=tr.position[rows], confidence=tr.confidence[rows],
        state=tr.state[rows], area=tr.area[rows], orientation=tr.orientation[rows], length=tr.length[rows],
        width=tr.width[rows], frame_confidence=tr.frame_confidence[rows],
        outlines=tr.outlines.__class__.from_polygons([[None, None]] * len(rows)),
        signals={k: s[rows] for k, s in tr.signals.items()})


def judge(tr, ref, body_px: float, px_cm: float) -> dict:  # noqa: ANN001
    """Found, centre distance and names of Vole's tracks against the person's, row by row (same rows)."""
    from scipy.optimize import linear_sum_assignment

    n = min(tr.n_frames, ref.n_frames)
    v = np.stack([tr.point("body_centre", a)[:n] for a in range(tr.n_individuals)], 1)
    for a in range(tr.n_individuals):
        v[~tr.found(a)[:n], a] = np.nan
    m = np.stack([ref.point("body_centre", b)[:n] for b in range(2)], 1)
    got = np.zeros((n, 2), bool)
    who = np.full((n, 2), -1)
    err = []
    for f in range(n):
        vi, mi = np.flatnonzero(np.isfinite(v[f]).all(1)), np.flatnonzero(np.isfinite(m[f]).all(1))
        if not len(vi) or not len(mi):
            continue
        d = np.hypot(*(v[f][vi][:, None] - m[f][mi][None]).transpose(2, 0, 1))
        r, c = linear_sum_assignment(d)
        for a, b in zip(r, c, strict=True):
            if d[a, b] <= 0.5 * body_px:
                got[f, mi[b]] = True
                who[f, mi[b]] = vi[a]
                err.append(d[a, b] / px_cm)
    labelled = np.isfinite(m).all(2)
    both = got.all(1)
    # one naming for the whole clip: the one that fits more frames where both are found
    kept = both & (who[:, 0] == 0)
    swapped = both & (who[:, 0] == 1)
    right = max(kept.sum(), swapped.sum()) / max(both.sum(), 1)
    flips = int(np.sum(np.diff(np.where(both, who[:, 0], -1)[both]) != 0))
    e = np.asarray(err)
    return {"rows": int(n), "person_mice": int(labelled.sum()), "found": float(got.sum() / max(labelled.sum(), 1)),
            "found_both": float(both.mean()), "names_right": float(right), "name_changes_where_both_found": flips,
            "centre_cm": {"median": float(np.median(e)) if len(e) else None,
                          "p90": float(np.percentile(e, 90)) if len(e) else None},
            "order": 0 if kept.sum() >= swapped.sum() else 1}


def measures(tr, ref, order: int, px_cm: float) -> dict:  # noqa: ANN001
    from vole.homecage.measures import seconds

    sv, sm = seconds(tr, px_cm), seconds(ref, px_cm)
    S = min(len(sv.time_s), len(sm.time_s))
    idx = [order, 1 - order]  # Vole's animal for the person's track 0 and 1
    out = {}
    for b in range(2):
        a = idx[b]
        ok = sv.seen[:S, a] & sm.seen[:S, b]
        out[f"track_{b}"] = {
            "distance_cm": [float(np.nansum(sv.step_cm[:S, a])), float(np.nansum(sm.step_cm[:S, b]))],
            "moving_s": [float(sv.moving[:S, a].sum()), float(sm.moving[:S, b].sum())],
            "moving_seconds_agree": float(np.mean(sv.moving[:S, a][ok] == sm.moving[:S, b][ok])) if ok.any() else None}
    pair = sv.seen[:S].all(1) & sm.seen[:S].all(1)
    out["near_s"] = [float(sv.near[:S, 0, 1][pair].sum()), float(sm.near[:S, 0, 1][pair].sum())]
    out["near_seconds_agree"] = float(np.mean(sv.near[:S, 0, 1][pair] == sm.near[:S, 0, 1][pair])) if pair.any() \
        else None
    out["seconds_compared"] = int(S)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--reuse", action="store_true")
    a = ap.parse_args()
    data = Path(a.data)
    from vole.homecage.study import Cage, HomeCageStudy, Mouse
    from vole.homecage.workspace import CageArena, HomeCageWorkspace
    from vole.tracking.classical.multi import track_video_multi
    from vole.tracking.context import TrackerContext
    from vole.tracks import load_tracks, save_tracks
    from vole.video import VideoReader

    video = data / "clip.mp4"
    with VideoReader(video) as r:
        fps, n_frames, w, h = float(r.index.nominal_fps), r.n_frames, r.index.width, r.index.height
    ref = person(data / "clip.slp", n_frames, fps)
    body_px = float(np.nanmedian(ref.length))
    px_cm = body_px / LENGTH_CM
    files = data / "files"
    files.mkdir(exist_ok=True)
    link = files / f"hc_{START.strftime('%Y%m%d_%H%M%S')}.mp4"
    if not link.exists():
        os.link(video, link)
    study = data / "study"
    if (study / "vole_homecage.json").exists():
        ws = HomeCageWorkspace(study)
    else:
        ws = HomeCageWorkspace(study, HomeCageStudy(name="SLEAP mice_hc", cages=[Cage(
            name="hc", folder=str(files), mice=[Mouse("male"), Mouse("female")])]))
    ws.set_arena("hc", CageArena(floor=[list(map(float, p)) for p in FLOOR], px_per_cm=px_cm,
                                 animal_length_cm=LENGTH_CM, polarity="light"))
    result: dict = {"measured": dt.date.today().isoformat(), "body_px": body_px, "px_per_cm": px_cm,
                    "frames": n_frames, "fps": fps}
    f = ws.files("hc")[0]
    if not (a.reuse and f.tracked):
        q = ws.track_jobs([("hc", f.name)], processes=1)
        print("cage mode:", q)
    cage = load_tracks(ws.cage_dir("hc") / f"{link.stem}_tracked.h5")
    rows = np.asarray(cage.frame)
    j = judge(cage, rows_of(ref, rows), body_px, px_cm)
    result["cage_mode"] = {**j, "frame_step": int(cage.attrs.get("frame_step", 1)),
                           "seconds_to_track": float(cage.attrs.get("seconds_to_track", float("nan"))),
                           "contacts": len(cage.attrs.get("contacts", [])),
                           "contacts_listed": int(cage.attrs.get("contacts_listed", 0)),
                           "finder": cage.attrs.get("finder"),
                           "measures": measures(cage, rows_of(ref, rows), j["order"], px_cm)}
    full_path = data / "tracked_every_frame.h5"
    if a.reuse and full_path.exists():
        full = load_tracks(full_path)
    else:
        mask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(mask, [np.array(FLOOR, np.int32)], 1)
        ctx = TrackerContext(arena_mask=mask.astype(bool), px_per_cm=px_cm, polarity="light", n_animals=2,
                             animal_length_cm=LENGTH_CM)
        t = time.perf_counter()
        full = track_video_multi(video, ctx, learned_identity="off")
        full.attrs["seconds_to_track"] = time.perf_counter() - t
        save_tracks(full, full_path)
    jf = judge(full, ref, body_px, px_cm)
    result["every_frame_no_cage_mode"] = {**jf, "contacts": len(full.attrs.get("contacts", [])),
                                          "contacts_listed": int(full.attrs.get("contacts_listed", 0)),
                                          "finder": full.attrs.get("finder")}
    from vole import __version__
    result["version"] = __version__
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
