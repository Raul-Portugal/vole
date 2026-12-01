"""Where each mouse is while mice touch, against a person's outline on every frame (DAMM clips).

    uv run python eval/tools/touching_positions.py [--clip NAME|all] [--identity off|auto]

Needs the tracks written by ``eval/tools/damm_real.py`` (eval/out/damm/<clip>_<identity>/tracks.nc). Each person's
mouse on each annotated frame is put in a class by the gap between its outline and the nearest other mouse's outline,
in body lengths: **touching** (gap at most 0.05), **near** (up to 0.5), **apart**. For each class: share found (a
tracked animal within half a body length, best match per frame, names ignored), body-centre error (centroid of
Vole's outline or its body centre against the centroid of the person's outline, % of body length), overlap of
Vole's outline with the person's (intersection over union) and names right (Vole's name for that animal is the one
that the whole clip's best naming gives it). Writes eval/results/touching/positions_<clip>_<identity>.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "eval" / "tools"))

from damm_real import CLIPS, DATA, OUT  # noqa: E402

from vole.tracks import load_tracks  # noqa: E402

RESULTS = REPO / "eval" / "results" / "touching"
SCALE = 4  # masks drawn at a quarter of the picture's size
CLASSES = (("touching", 0.0, 0.05), ("near", 0.05, 0.5), ("apart", 0.5, 1e9))


def person_frames(clip: dict) -> tuple[dict[int, dict[int, np.ndarray]], list[int]]:
    meta = json.loads((DATA / clip["dir"] / "metadata.json").read_text())
    ids = sorted({a["tracking_id"] for e in meta["annotations"] for a in e["annotations"]})
    frames: dict[int, dict[int, np.ndarray]] = {}
    for e in meta["annotations"]:
        polys = {}
        for a in e["annotations"]:
            parts = [np.asarray(s, np.float64).reshape(-1, 2) for s in a["segmentation"] if len(s) >= 6]
            if parts:
                polys[ids.index(a["tracking_id"])] = parts
        frames[int(e["frame_id"])] = polys
    return frames, ids


def mask_of(parts, shape) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    for p in parts if isinstance(parts, list) else [parts]:
        if len(p) >= 3:
            cv2.fillPoly(m, [np.round(np.asarray(p) / SCALE).astype(np.int32)], 1)
    return m


def centroid(m: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(m)
    return np.array([xs.mean(), ys.mean()]) * SCALE if len(xs) else np.array([np.nan, np.nan])


def run(name: str, identity: str, tag: str = "") -> dict:
    clip = CLIPS[name]
    tracks = load_tracks(OUT / f"{name}_{identity}{tag}" / "tracks.nc")
    summ = json.loads((OUT / f"{name}_{identity}{tag}" / "summary.json").read_text())
    body_px = summ["body_length_px"]
    naming = {tracks.individuals.index(k): int(v.split("_")[1]) for k, v in summ["naming"].items()}
    frames, ids = person_frames(clip)
    h, w = (int(tracks.attrs.get("height", 0)), int(tracks.attrs.get("width", 0)))
    if not h:
        from vole.video import VideoReader
        with VideoReader(DATA / clip["dir"] / f"{clip['dir']}.mp4") as r:
            h, w = r.index.height, r.index.width
    shape = (h // SCALE + 1, w // SCALE + 1)
    n_p = tracks.n_individuals
    rows = []  # (class, found, err_bl, iou, name_right, outline_present)
    for f, polys in sorted(frames.items()):
        if f >= tracks.n_frames or len(polys) < 2:
            continue
        pm = {k: mask_of(v, shape) for k, v in polys.items()}
        pc = {k: centroid(m) for k, m in pm.items()}
        # gap to the nearest other mouse
        gaps = {}
        for k, m in pm.items():
            other = np.zeros(shape, np.uint8)
            for j, mj in pm.items():
                if j != k:
                    other |= mj
            dt = cv2.distanceTransform((1 - other).astype(np.uint8), cv2.DIST_L2, 3)
            gaps[k] = float(dt[m > 0].min()) * SCALE / body_px if m.any() else np.nan
        # Vole's animals on this frame
        vm, vc = {}, {}
        for a in range(n_p):
            poly = tracks.outlines.get(f, a)
            if len(poly) >= 3:
                vm[a] = mask_of(poly, shape)
                vc[a] = centroid(vm[a])
            else:
                p = tracks.point("body_centre", a)[f]
                if np.isfinite(p).all():
                    vc[a] = p
        keys = sorted(pc)
        va = sorted(vc)
        d = np.full((len(va), len(keys)), 1e9)
        for i, a in enumerate(va):
            for j, k in enumerate(keys):
                d[i, j] = np.hypot(*(vc[a] - pc[k]))
        match = {}
        if len(va):
            r_, c_ = linear_sum_assignment(d)
            for i, j in zip(r_, c_, strict=True):
                if d[i, j] <= 0.5 * body_px:
                    match[keys[j]] = va[i]
        for k in keys:
            cls = next(c for c, lo, hi in CLASSES if lo <= gaps[k] < hi) if np.isfinite(gaps[k]) else "apart"
            a = match.get(k)
            if a is None:
                rows.append((cls, 0, np.nan, np.nan, np.nan, 0))
                continue
            err = np.hypot(*(vc[a] - pc[k])) / body_px
            iou = np.nan
            if a in vm:
                inter = np.logical_and(vm[a], pm[k]).sum()
                uni = np.logical_or(vm[a], pm[k]).sum()
                iou = inter / uni if uni else np.nan
            rows.append((cls, 1, err, iou, float(naming.get(a) == k), int(a in vm)))
    out = {"clip": name, "identity_setting": identity, "body_length_px": body_px, "classes": {}}
    for cls, _, _ in CLASSES:
        sel = [r for r in rows if r[0] == cls]
        if not sel:
            continue
        found = np.array([r[1] for r in sel])
        err = np.array([r[2] for r in sel if r[1]])
        iou = np.array([r[3] for r in sel if r[1] and np.isfinite(r[3])])
        names = np.array([r[4] for r in sel if r[1]])
        out["classes"][cls] = {
            "mouse_frames": len(sel), "found": float(found.mean()),
            "centre_error_pct_length": {"median": float(np.median(err) * 100) if len(err) else None,
                                        "p95": float(np.percentile(err, 95) * 100) if len(err) else None},
            "outline_iou": {"median": float(np.median(iou)) if len(iou) else None,
                            "share_below_0.5": float(np.mean(iou < 0.5)) if len(iou) else None},
            "outline_present": float(np.mean([r[5] for r in sel if r[1]])) if found.any() else None,
            "names_right": float(names.mean()) if len(names) else None,
        }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"positions_{name}_{identity}{tag}.json").write_text(json.dumps(out, indent=1))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", default="all", choices=[*CLIPS, "all"])
    ap.add_argument("--identity", default="off")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    for name in (CLIPS if a.clip == "all" else [a.clip]):
        if not (OUT / f"{name}_{a.identity}{a.tag}" / "tracks.nc").exists():
            print(name, "no tracks: run damm_real.py first")
            continue
        o = run(name, a.identity, a.tag)
        for cls, v in o["classes"].items():
            ce, io = v["centre_error_pct_length"], v["outline_iou"]
            print(f"{name:9s} {cls:9s} n={v['mouse_frames']:5d} found {v['found']:.3f} centre {ce['median']}/{ce['p95']} "
                  f"%L  IoU {io['median']} (<0.5: {io['share_below_0.5']})  names {v['names_right']}", flush=True)


if __name__ == "__main__":
    main()


def run_udmt(identity: str = "off") -> dict:
    """UDMT's three look-alike mice: the person's box centres every 4.5 s, classed by the distance between box
    centres (touching: under 0.8 body lengths; near: under 1.5; apart), and the error of Vole's body centres
    against them (best match per frame, names ignored), plus names right (the clip's best naming)."""
    import udmt_real as u
    tracks = load_tracks(REPO / "eval" / "out" / "udmt" / identity / "tracks.nc")
    gt = u.ground_truth()
    body = u.BODY_PX
    rows = []
    frames = [f for f in sorted(gt) if f < tracks.n_frames]
    ids = sorted({i for f in frames for i in gt[f]})
    # best naming over the clip
    counts = np.zeros((tracks.n_individuals, len(ids)))
    per_frame = []
    for f in frames:
        pos = tracks.position[f, :, 0]
        boxes = np.array([gt[f][i] for i in ids])
        d = np.hypot(*(pos[:, None, :] - boxes[None]).transpose(2, 0, 1))
        d = np.where(np.isfinite(d), d, 1e9)
        r_, c_ = linear_sum_assignment(d)
        per_frame.append((f, boxes, d, r_, c_))
        for a, b in zip(r_, c_, strict=True):
            if d[a, b] <= 0.5 * body:
                counts[a, b] += 1
    nr, nc = linear_sum_assignment(-counts)
    naming = dict(zip(nr.tolist(), nc.tolist(), strict=True))
    for _f, boxes, d, r_, c_ in per_frame:
        bd = np.hypot(*(boxes[:, None] - boxes[None]).transpose(2, 0, 1)) / body
        np.fill_diagonal(bd, np.inf)
        for a, b in zip(r_, c_, strict=True):
            g = bd[b].min()
            cls = "touching" if g < 0.8 else "near" if g < 1.5 else "apart"
            ok = d[a, b] <= 0.5 * body
            rows.append((cls, int(ok), d[a, b] / body if ok else np.nan, float(naming.get(a) == b) if ok else np.nan))
    out = {"clip": "udmt_mice3", "identity_setting": identity, "classes": {}}
    for cls, _, _ in CLASSES:
        sel = [r for r in rows if r[0] == cls]
        if not sel:
            continue
        err = np.array([r[2] for r in sel if r[1]])
        out["classes"][cls] = {"mouse_frames": len(sel), "found": float(np.mean([r[1] for r in sel])),
                               "centre_error_pct_length": {"median": float(np.median(err) * 100),
                                                           "p95": float(np.percentile(err, 95) * 100)},
                               "names_right": float(np.nanmean([r[3] for r in sel]))}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"positions_udmt_{identity}.json").write_text(json.dumps(out, indent=1))
    return out
