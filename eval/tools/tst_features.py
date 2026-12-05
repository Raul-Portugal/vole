"""Candidate movement signals for tail-suspension immobility, computed once per video and compared offline
(plan docs/TST-PLAN.md, steps T1-T2).

    uv run python eval/tools/tst_features.py extract SESSION [--step 2]   # SESSION: TST1..TST4 (iMOSS)
    uv run python eval/tools/tst_features.py analyse [--step 2]

``extract`` finds each mouse exactly as the compartment tracker does (``animal_limit``, ``animal_mask``) and
stores, per frame and compartment: area, centre, principal-axis angle, whether the frame repeats the previous
one, and for lags of 1, 2, 3 and 6 frames the share of the outline that changed (``xor``), the same after
lining the earlier outline up on this one by a shift and a rotation from the outlines' moments (``rigid``,
the swing taken out), and the change in area (``darea``). ``--step 2`` uses every other frame (a 15 fps copy
of the 30 fps video), to see what the frame rate does. Output ``eval/out/tst_features/SESSION[_s2].npz``.

``analyse`` turns each candidate into a per-second rate (divided by the real time between the frames
compared, averaged over 1 s, frames that repeat the previous one left out), sweeps the threshold, and scores
against the person (totals, 16 mice; seconds, 4 mice) and the load cell (seconds, 16 mice), with the threshold
chosen on the other three videos.

Two later tries (session 33, after an outside review):

    uv run python eval/tools/tst_features.py flow SESSION   # optical flow inside the mouse -> SESSION_flow.npz
    uv run python eval/tools/tst_features.py rhythm         # swing rhythm and flow, scored -> rhythm.json

``flow``: dense optical flow (OpenCV DIS) from the previous frame inside the mouse, at half size; per frame the
mean flow (``flow_all``) and what is left after the best rigid move (shift and turn) of the whole mouse
(``flow_res``), both in body lengths. ``rhythm``: a passive swing obeys a pendulum's law (acceleration proportional
to the distance from the middle of the swing); over each 1 s the centre's and angle's acceleration is fitted that
way and the part left over (``kick``) is what the mouse adds itself. Rules tried: the outline signal alone (as
shipped), then "immobile below T1, or below T2 when the kick is under K" (more outline change allowed when the
movement is a swing), and the flow signals alone; settings chosen on the other three videos.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import deque
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tst_imoss as T  # noqa: E402

from vole.measures.immobility import _centred_mean, _runs, frame_durations  # noqa: E402
from vole.tracking.compartments import (  # noqa: E402
    CompartmentParams,
    _boxes,
    _brightness_u8,
    animal_limit,
    animal_mask,
    learn_background,
)
from vole.video import VideoReader  # noqa: E402

OUT = T.ROOT / "eval/out/tst_features"
LAGS = (1, 2, 3, 6)  # first pass (session 33): xor, rigid (moments only), darea; see the note
VARIANTS = ("raw", "fill", "body")  # the tracker's outline; holes filled; filled with the tail and tube taken off
VLAGS = (1, 2, 3)
GREY_STEP = 20  # brightness change (of 255) that counts as a pixel changing: pink paws over black fur
ALIGN_LAGS = (1, 2)


def _moments(mask: np.ndarray) -> tuple[float, float, float, float] | None:
    m = cv2.moments(mask.astype(np.uint8), binaryImage=True)
    if m["m00"] <= 0:
        return None
    cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
    theta = 0.5 * math.atan2(2 * m["mu11"], m["mu20"] - m["mu02"])
    return cx, cy, theta, m["m00"]


def rigid_residual(prev: np.ndarray, pm: tuple, cur: np.ndarray, cm: tuple) -> float:
    """Share of the outline still different after moving ``prev`` onto ``cur``: rotate by the change of the
    principal axis about prev's centre, then shift the centre onto cur's (nearest pixel)."""
    d = cm[2] - pm[2]
    d = (d + math.pi / 2) % math.pi - math.pi / 2  # the axis has no direction
    rot = cv2.getRotationMatrix2D((pm[0], pm[1]), -math.degrees(d), 1.0)
    rot[0, 2] += cm[0] - pm[0]
    rot[1, 2] += cm[1] - pm[1]
    h, w = cur.shape
    moved = cv2.warpAffine(prev.astype(np.uint8), rot, (w, h), flags=cv2.INTER_NEAREST) > 0
    return float(np.count_nonzero(moved ^ cur)) / max(cm[3], pm[3])


def best_residual(prev: np.ndarray, pm: tuple, cur: np.ndarray, cm: tuple,
                  extra_deg: tuple[float, ...] = (-4.0, -2.0, -1.0, 1.0, 2.0, 4.0)) -> float:
    """The smallest share still different over: no move, a shift of the centre, and a shift with the
    moments' rotation and a few degrees either side of it (the swing taken out as well as it can be)."""
    h, w = cur.shape
    larger = max(cm[3], pm[3])
    best = float(np.count_nonzero(prev ^ cur)) / larger
    d = cm[2] - pm[2]
    d = math.degrees((d + math.pi / 2) % math.pi - math.pi / 2)
    p8 = prev.astype(np.uint8)
    for a in (0.0, d) + tuple(d + e for e in extra_deg):
        rot = cv2.getRotationMatrix2D((pm[0], pm[1]), -a, 1.0)
        rot[0, 2] += cm[0] - pm[0]
        rot[1, 2] += cm[1] - pm[1]
        moved = cv2.warpAffine(p8, rot, (w, h), flags=cv2.INTER_NEAREST) > 0
        best = min(best, float(np.count_nonzero(moved ^ cur)) / larger)
    return best


def fill_holes(mask: np.ndarray) -> np.ndarray:
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros(mask.shape, np.uint8)
    cv2.drawContours(out, cs, -1, 1, -1)
    return out > 0


def body_only(filled: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """The filled outline opened by a disc about a twelfth of the body's size: the tail and its tube
    (thin) go, the trunk and the head stay; only the largest piece is kept."""
    m = cv2.morphologyEx(filled.astype(np.uint8), cv2.MORPH_OPEN, kernel)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return m > 0
    return lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))


def _check_rotation() -> None:
    """A drawn ellipse rotated by 20 degrees must line up again (guards the sign of the angle)."""
    a = np.zeros((300, 200), np.uint8)
    cv2.ellipse(a, (100, 150), (25, 70), 0, 0, 360, 1, -1)
    b = np.zeros_like(a)
    cv2.ellipse(b, (110, 140), (25, 70), 20, 0, 360, 1, -1)
    r = rigid_residual(a > 0, _moments(a > 0), b > 0, _moments(b > 0))
    plain = np.count_nonzero((a > 0) ^ (b > 0)) / max(a.sum(), b.sum())
    assert r < 0.1 < plain, (r, plain)


def video_of(session: str) -> Path:
    return T.video(session)


def extract(session: str, step: int) -> None:
    _check_rotation()
    params = CompartmentParams()
    arena = T.compartments()
    OUT.mkdir(parents=True, exist_ok=True)
    with VideoReader(video_of(session)) as reader:
        idx = reader.index
        limit = animal_limit(learn_background(reader, params), params)
        boxes = _boxes(arena, idx.width, idx.height)
        nb = len(boxes)
        min_area = [params.min_area_share * float(m.sum()) for *_, m in boxes]
        # the body disc per compartment, from the median area over 30 frames of the second half
        kernels = []
        probe = np.linspace(idx.n_frames // 2, idx.n_frames - 1, 30).astype(int)
        probe_frames = [reader.read(int(i), fmt="bgr") for i in probe]
        for x0, y0, x1, y1, region in boxes:
            areas = [animal_mask(_brightness_u8(fr[y0:y1, x0:x1], params.polarity), limit[y0:y1, x0:x1], region,
                                 params).sum() for fr in probe_frames]
            size = max(3, int(round(math.sqrt(max(float(np.median(areas)), 1.0)) / 12.0)) | 1)
            kernels.append(cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
        print(session, "body disc", [kk.shape[0] for kk in kernels], flush=True)
        frames = [i for i in range(idx.n_frames) if i % step == 0]
        n = len(frames)
        row_of = {f: r for r, f in enumerate(frames)}
        out = {k: np.full((n, nb), np.nan, np.float32) for k in ("area", "cx", "cy", "theta", "body_area", "top_y")}
        for v in VARIANTS:
            for lag in VLAGS:
                out[f"{v}_xor{lag}"] = np.full((n, nb), np.nan, np.float32)
            for lag in ALIGN_LAGS:
                out[f"{v}_al{lag}"] = np.full((n, nb), np.nan, np.float32)
        for lag in VLAGS:
            out[f"grey{lag}"] = np.full((n, nb), np.nan, np.float32)
            out[f"limb{lag}"] = np.full((n, nb), np.nan, np.float32)
        near = np.ones((5, 5), np.uint8)
        repeated = np.zeros(n, bool)
        hist: list[deque] = [deque(maxlen=max(VLAGS)) for _ in range(nb)]  # (row, masks, moments) of found frames
        last_crops = None
        for i, frame in reader.frames(fmt="bgr"):
            r = row_of.get(i)
            if r is None:
                continue
            crops = [_brightness_u8(frame[y0:y1, x0:x1], params.polarity) for x0, y0, x1, y1, _ in boxes]
            repeated[r] = last_crops is not None and all(np.array_equal(a, b) for a, b in zip(crops, last_crops, strict=True))
            last_crops = crops
            for k, (x0, y0, x1, y1, region) in enumerate(boxes):
                raw = animal_mask(crops[k], limit[y0:y1, x0:x1], region, params)
                mo = _moments(raw)
                if mo is None or mo[3] < min_area[k]:
                    hist[k].clear()
                    continue
                filled = fill_holes(raw)
                masks = {"raw": raw, "fill": filled, "body": body_only(filled, kernels[k])}
                mos = {v: _moments(mm) for v, mm in masks.items()}
                if mos["body"] is None:
                    hist[k].clear()
                    continue
                out["area"][r, k], out["cx"][r, k], out["cy"][r, k], out["theta"][r, k] = mo[3], mo[0] + x0, mo[1] + y0, mo[2]
                out["body_area"][r, k] = mos["body"][3]
                out["top_y"][r, k] = np.flatnonzero(masks["body"].any(axis=1))[0] + y0
                limbs = raw & ~masks["body"]
                for pr, pmasks, pmos, pcrop, plimbs in hist[k]:
                    lag = r - pr
                    if lag in VLAGS:
                        both = cv2.dilate((raw | pmasks["raw"]).astype(np.uint8), near) > 0
                        diff = cv2.absdiff(crops[k], pcrop)
                        larger = max(mo[3], pmos["raw"][3])
                        out[f"grey{lag}"][r, k] = np.count_nonzero((diff > GREY_STEP) & both) / larger
                        out[f"limb{lag}"][r, k] = np.count_nonzero(limbs ^ plimbs) / larger
                    for v in VARIANTS:
                        larger = max(mos[v][3], pmos[v][3])
                        if lag in VLAGS:
                            out[f"{v}_xor{lag}"][r, k] = np.count_nonzero(masks[v] ^ pmasks[v]) / larger
                        if lag in ALIGN_LAGS:
                            out[f"{v}_al{lag}"][r, k] = best_residual(pmasks[v], pmos[v], masks[v], mos[v])
                if hist[k] and hist[k][-1][0] != r - 1:
                    hist[k].clear()
                hist[k].append((r, masks, mos, crops[k], limbs))
            if r % 2000 == 0:
                print(session, r, "/", n, flush=True)
        name = f"{session}{'_s' + str(step) if step != 1 else ''}.npz"
        np.savez_compressed(OUT / name, frame=np.asarray(frames), time_s=idx.time_s[frames], repeated=repeated, **out)
        print("wrote", OUT / name, "repeated frames", int(repeated.sum()))


# ---------------------------------------------------------------- analysis

def rate(f: dict, name: str, k: int, lag: int, skip_repeated: bool = True) -> np.ndarray:
    """Per-second rate of a per-comparison share, 1 s centred average; repeated frames left out (their
    change and that of the frame after them, compared across them, are NaN)."""
    t = f["time_s"]
    v = f[name][:, k].astype(float).copy()
    gap = np.full(len(t), np.nan)
    gap[lag:] = t[lag:] - t[:-lag]
    per_s = v / gap
    if skip_repeated:
        rep = f["repeated"]
        bad = rep.copy()
        for j in range(1, lag + 1):
            bad[j:] |= rep[:-j]
        per_s[bad] = np.nan
    return _centred_mean(per_s, t, 1.0)


def flags_from(rate_: np.ndarray, t: np.ndarray, thr: float, high: float | None = None,
               min_imm: float = 1.0, min_mob: float = 0.0) -> np.ndarray:
    """Immobile where the rate is under ``thr`` (with hysteresis: stays immobile until above ``high``),
    immobile stretches under ``min_imm`` s dropped, then mobile stretches under ``min_mob`` s filled."""
    ok = np.isfinite(rate_)
    if high is None:
        imm = ok & (rate_ < thr)
    else:
        imm = np.zeros(len(rate_), bool)
        state = False
        for i, x in enumerate(rate_):
            if not math.isfinite(x):
                state = False
            elif state:
                state = x < high
            else:
                state = x < thr
            imm[i] = state
    dt = frame_durations(t)
    for a, b in _runs(imm):
        if dt[a:b + 1].sum() < min_imm:
            imm[a:b + 1] = False
    if min_mob > 0:
        for a, b in _runs(~imm & ok):
            if a > 0 and b < len(imm) - 1 and imm[a - 1] and imm[b + 1] and dt[a:b + 1].sum() < min_mob:
                imm[a:b + 1] = True
    return imm


def windows(step: int) -> dict:
    """Per mouse: session, compartment, feature rows of its window, the person's flags on those rows (or
    None), the sensor's flags, the person's total."""
    labels = json.loads((T.DATA / "labels.json").read_text())
    out = {}
    for s in T.SESSIONS:
        cam = T.camera_times(s)
        name = f"{s}{'_s' + str(step) if step != 1 else ''}.npz"
        f = dict(np.load(OUT / name))
        fr = f["frame"]
        for k, m in enumerate(T.mice(s)):
            tg, g = T.load_cell(s, m)
            t0 = T.sensor_start(tg, g)
            st, si = T.sensor_immobile(tg, g, t0)
            if m in labels["frames"]:
                lf = labels["frames"][m]
                pf = np.asarray(lf["frame"])
                pmap = dict(zip(pf.tolist(), lf["immobile"], strict=True))
                rows = np.flatnonzero(np.isin(fr, pf))
                person = np.array([pmap[int(x)] for x in fr[rows]], bool)
            else:
                inside = (cam[fr] >= t0) & (cam[fr] < t0 + T.DURATION_S)
                rows = np.flatnonzero(inside)
                person = None
            ct = cam[fr[rows]]
            j = np.clip(np.searchsorted(st, ct, side="right") - 1, 0, len(st) - 1)
            sensor = si[j] & (ct >= st[0]) & (ct <= st[-1])
            out[m] = {"session": s, "k": k, "f": f, "rows": rows, "person": person, "sensor": sensor,
                      "total": labels["manual_total_s"][m]}
    return out


def _seconds(flags: np.ndarray, t: np.ndarray) -> np.ndarray:
    sec = ((t - t[0]) // 1).astype(int)
    n = int(sec.max()) + 1
    return (np.bincount(sec, weights=flags.astype(float), minlength=n) / np.maximum(np.bincount(sec, minlength=n), 1)) >= 0.5


def _kappa(a: np.ndarray, b: np.ndarray) -> float:
    po = float((a == b).mean())
    pe = float(a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()))
    return (po - pe) / (1 - pe) if pe < 1 else math.nan


def evaluate(W: dict, rates: dict, thr: float, **kw) -> dict:
    """Per mouse: immobile seconds in the window; pooled seconds agreement / kappa vs person and sensor."""
    tot, ps, pv, ss, sv = {}, [], [], [], []
    for m, w in W.items():
        f = w["f"]
        t = f["time_s"]
        imm = flags_from(rates[m], t, thr, **kw)[w["rows"]]
        tw = t[w["rows"]]
        tot[m] = float(frame_durations(tw)[imm].sum())
        sv.append(_seconds(imm, tw))
        ss.append(_seconds(w["sensor"], tw))
        if w["person"] is not None:
            pv.append(sv[-1])
            ps.append(_seconds(w["person"], tw))
    pv_, ps_, sv_, ss_ = (np.concatenate(x) for x in (pv, ps, sv, ss))
    return {"totals": tot, "person_sec_agree": float((pv_ == ps_).mean()), "person_sec_kappa": _kappa(pv_, ps_),
            "sensor_sec_agree": float((sv_ == ss_).mean()), "sensor_sec_kappa": _kappa(sv_, ss_)}


def _stats(est: dict, W: dict) -> dict:
    ms = sorted(est)
    x = np.array([est[m] for m in ms])
    y = np.array([W[m]["total"] for m in ms])
    d = x - y
    return {"r": round(float(np.corrcoef(x, y)[0, 1]), 3), "bias": round(float(d.mean()), 1),
            "loa": [round(float(d.mean() - 1.96 * d.std(ddof=1)), 1), round(float(d.mean() + 1.96 * d.std(ddof=1)), 1)],
            "mae": round(float(np.abs(d).mean()), 1), "max": round(float(np.abs(d).max()), 1)}


def candidate(W: dict, name: str, lag: int, grid: list[float], **kw) -> dict:
    rates = {m: rate(w["f"], f"{name}{lag}", w["k"], lag) for m, w in W.items()}
    res = {thr: evaluate(W, rates, thr, **kw) for thr in grid}
    best_all = min(grid, key=lambda t: np.mean([abs(res[t]["totals"][m] - W[m]["total"]) for m in W]))
    held, chosen = {}, {}
    for s in T.SESSIONS:
        train = [m for m in W if W[m]["session"] != s]
        thr = min(grid, key=lambda t: np.mean([abs(res[t]["totals"][m] - W[m]["total"]) for m in train]))
        chosen[s] = thr
        for m in W:
            if W[m]["session"] == s:
                held[m] = res[thr]["totals"][m]
    b = res[best_all]
    return {"signal": f"{name}{lag}", "kw": kw, "best_threshold_all": best_all, "at_best": _stats(b["totals"], W),
            "held_out": _stats(held, W), "held_thresholds": chosen,
            "seconds_at_best": {k: round(v, 3) for k, v in b.items() if k != "totals"}}


def analyse(step: int) -> None:
    W = windows(step)
    rows = []
    names = [(f"{v}_xor", lag) for v in VARIANTS for lag in VLAGS] + [(f"{v}_al", lag) for v in VARIANTS for lag in ALIGN_LAGS]
    names += [(f"{g}", lag) for g in ("grey", "limb") for lag in VLAGS]
    for name, lag in names:
        vals = np.concatenate([rate(w["f"], f"{name}{lag}", w["k"], lag)[w["rows"]] for w in W.values()])
        q = np.nanpercentile(vals, np.linspace(5, 95, 37))
        grid = sorted({float(f"{x:.3g}") for x in q})
        c = candidate(W, name, lag, grid)
        rows.append(c)
        print(json.dumps({k: c[k] for k in ("signal", "best_threshold_all", "at_best", "held_out", "seconds_at_best")}), flush=True)
    (OUT / f"analysis{'_s' + str(step) if step != 1 else ''}.json").write_text(json.dumps(rows, indent=1))


def flow(session: str, step: int = 1) -> None:
    """Optical flow inside each mouse of an iMOSS video (see the module text)."""
    name = f"{session}{'_s' + str(step) if step != 1 else ''}_flow.npz"
    flow_file(video_of(session), T.compartments(), OUT / name, step)


def flow_file(video: Path, arena, out_path: Path, step: int = 1) -> None:  # noqa: ANN001
    """Optical flow inside each mouse, from one used frame to the next (every ``step``-th frame), at half size;
    rows are the video's frame numbers (unused frames NaN)."""
    import time

    started = time.time()
    params = CompartmentParams()
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    with VideoReader(video) as reader:
        idx = reader.index
        limit = animal_limit(learn_background(reader, params), params)
        boxes = _boxes(arena, idx.width, idx.height)
        nb, n = len(boxes), idx.n_frames
        out = {k: np.full((n, nb), np.nan, np.float32) for k in ("flow_all", "flow_res")}
        prev: list = [None] * nb
        last = -2
        for i, frame in reader.frames(fmt="bgr"):
            if i % step:
                continue
            grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            for k, (x0, y0, x1, y1, region) in enumerate(boxes):
                mask = animal_mask(_brightness_u8(frame[y0:y1, x0:x1], params.polarity), limit[y0:y1, x0:x1], region,
                                   params)
                area = float(mask.sum())
                if area < params.min_area_share * float(region.sum()):
                    prev[k] = None
                    continue
                small = cv2.resize(grey[y0:y1, x0:x1], None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
                msmall = cv2.resize(mask.astype(np.uint8), (small.shape[1], small.shape[0]),
                                    interpolation=cv2.INTER_NEAREST) > 0
                if prev[k] is not None and i == last + step:
                    pimg, pmask = prev[k]
                    f = dis.calc(pimg, small, None)
                    ys, xs = np.nonzero(pmask)
                    if len(xs) >= 10:
                        u, v = f[ys, xs, 0], f[ys, xs, 1]
                        xc, yc = xs - xs.mean(), ys - ys.mean()
                        # rigid move: u = tx - w * yc, v = ty + w * xc (least squares)
                        w = float((np.sum(v * xc) - np.sum(u * yc)) / max(float(np.sum(xc * xc + yc * yc)), 1e-6))
                        tx, ty = float(u.mean()), float(v.mean())
                        ru, rv = u - (tx - w * yc), v - (ty + w * xc)
                        body = math.sqrt(area) / 2.0  # the body's size at half size
                        out["flow_all"][i, k] = float(np.mean(np.hypot(u, v))) / body
                        out["flow_res"][i, k] = float(np.mean(np.hypot(ru, rv))) / body
                prev[k] = (small, msmall)
            last = i
            if i % 2000 == 0:
                print(video.name, i, "/", n, flush=True)
        np.savez_compressed(out_path, time_s=idx.time_s, **out)
        print("wrote", out_path, f"{time.time() - started:.0f} s", flush=True)


def flow_owner() -> None:
    """The owner's three tail-suspension videos (private, ``20261012/tst``): flow into a copy of their track files
    (``eval/out/tst_v3`` -> ``eval/out/tst_flow``, signal ``flow_res``), for ``blind_immobility.py score --tracks
    eval/out/tst_flow``. Frames the tracker left out as repeated (``changed_share_30`` missing where the mouse was
    found) are left out here too."""
    from tst_real import VIDEOS, owner_compartments

    from vole.tracks import load_tracks, save_tracks

    src, dst = T.ROOT / "eval/out/tst_v3", T.ROOT / "eval/out/tst_flow"
    dst.mkdir(parents=True, exist_ok=True)
    for video in VIDEOS:
        npz = OUT / f"owner_{video.stem[:14]}_flow.npz"
        if not npz.exists():
            flow_file(video, owner_compartments(video), npz)
        tracks = load_tracks(src / f"{video.stem}_tracks.h5")
        res = np.load(npz)["flow_res"].copy()
        found = tracks.state == 1  # FrameState.GOOD
        found = found.reshape(found.shape[0], -1)[:, :res.shape[1]]
        res[found & ~np.isfinite(tracks.signals["changed_share_30"])] = np.nan
        tracks.signals["flow_res"] = res.astype(np.float32)
        save_tracks(tracks, dst / f"{video.stem}_tracks.h5")
        print("wrote", dst / f"{video.stem}_tracks.h5", flush=True)


def _kick(t: np.ndarray, x: np.ndarray, window_s: float = 1.0) -> np.ndarray:
    """Per frame: the RMS acceleration left after fitting a pendulum (a = -w2 * (x - c)) over a centred window."""
    xs = _centred_mean(x, t, 0.1)  # a light smoothing against the outline's pixel noise
    a = np.full(len(t), np.nan)
    dt = np.diff(t)
    a[1:-1] = 2 * ((xs[2:] - xs[1:-1]) / dt[1:] - (xs[1:-1] - xs[:-2]) / dt[:-1]) / (dt[1:] + dt[:-1])
    out = np.full(len(t), np.nan)
    half = window_s / 2
    lo = np.searchsorted(t, t - half)
    hi = np.searchsorted(t, t + half)
    for i in range(len(t)):
        aa, xx = a[lo[i]:hi[i]], xs[lo[i]:hi[i]]
        ok = np.isfinite(aa) & np.isfinite(xx)
        if ok.sum() < 8:
            continue
        aa, xx = aa[ok], xx[ok]
        design = np.column_stack([xx - xx.mean(), np.ones(len(xx))])
        coef, *_ = np.linalg.lstsq(design, aa, rcond=None)
        if coef[0] > 0:  # acceleration away from the middle: not a pendulum, nothing explained
            coef = np.array([0.0, aa.mean()])
        out[i] = float(np.sqrt(np.mean((aa - design @ coef) ** 2)))
    return out


def candidate_rates(W: dict, rates: dict, grid: list[float]) -> dict:
    res = {thr: evaluate(W, rates, thr) for thr in grid}
    est, chosen = {}, {}
    for s in T.SESSIONS:
        train = [m for m in W if W[m]["session"] != s]
        thr = min(grid, key=lambda t: np.mean([abs(res[t]["totals"][m] - W[m]["total"]) for m in train]))
        chosen[s] = thr
        est.update({m: res[thr]["totals"][m] for m in W if W[m]["session"] == s})
    return {"held_out": _stats(est, W), "chosen": chosen}


def rhythm() -> None:
    W = windows(1)
    base = {m: rate(w["f"], "raw_xor1", w["k"], 1) for m, w in W.items()}
    kick = {}
    for m, w in W.items():
        f, k = w["f"], w["k"]
        body = math.sqrt(float(np.nanmedian(f["area"][:, k])))
        ang = np.unwrap(2 * f["theta"][:, k].astype(float)) / 2  # an axis: modulo pi
        kick[m] = {"centre": _kick(f["time_s"], f["cx"][:, k].astype(float) / body),
                   "angle": _kick(f["time_s"], ang)}
    print("kicks done", flush=True)
    t1s = [3.0, 3.25, 3.5, 3.75, 4.0]
    res = {(thr, None, None, None): evaluate(W, base, thr) for thr in t1s}
    for which in ("centre", "angle"):
        allk = np.concatenate([kick[m][which][w["rows"]] for m, w in W.items()])
        ks = [float(f"{x:.3g}") for x in np.nanpercentile(allk, [10, 20, 30, 40, 50, 60])]
        for t1 in t1s:
            for t2 in (4.5, 5.0, 6.0, 7.0, 8.0):
                for kk in ks:
                    eff = {m: np.where((kick[m][which] < kk) & (base[m] < t2), 0.0, base[m]) for m in W}
                    res[(t1, which, t2, kk)] = evaluate(W, eff, t1)
        print(which, "done", flush=True)

    def mae(key, ms):
        return float(np.mean([abs(res[key]["totals"][m] - W[m]["total"]) for m in ms]))

    def held(keys_):
        est, chosen = {}, {}
        for s in T.SESSIONS:
            train = [m for m in W if W[m]["session"] != s]
            best = min(keys_, key=lambda kk: mae(kk, train))
            chosen[s] = list(best)
            est.update({m: res[best]["totals"][m] for m in W if W[m]["session"] == s})
        return {"held_out": _stats(est, W), "chosen": chosen}

    keys = list(res)
    results = {"outline (as shipped)": held([kk for kk in keys if kk[1] is None])}
    for which in ("centre", "angle"):
        results[f"outline, more allowed when the {which} swings like a pendulum"] = held(
            [kk for kk in keys if kk[1] in (None, which)])
    for name in ("flow_all", "flow_res"):
        rates = {}
        for m, w in W.items():
            fl = OUT / f"{w['session']}_flow.npz"
            if not fl.exists():
                break
            g = np.load(fl)[name][:, w["k"]][w["f"]["frame"]]
            rates[m] = rate({"time_s": w["f"]["time_s"], "repeated": w["f"]["repeated"], name: g[:, None]}, name, 0, 1)
        else:
            vals = np.concatenate([rates[m][w["rows"]] for m, w in W.items()])
            grid = sorted({float(f"{x:.3g}") for x in np.nanpercentile(vals, np.linspace(5, 95, 37))})
            results[name] = candidate_rates(W, rates, grid)
    (OUT / "rhythm.json").write_text(json.dumps(results, indent=1))
    print(json.dumps(results, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["extract", "analyse", "flow", "rhythm", "flow-owner"])
    ap.add_argument("session", nargs="?")
    ap.add_argument("--step", type=int, default=1)
    a = ap.parse_args()
    if a.command == "extract":
        extract(a.session, a.step)
    elif a.command == "flow":
        flow(a.session, a.step)
    elif a.command == "flow-owner":
        flow_owner()
    elif a.command == "rhythm":
        rhythm()
    else:
        analyse(a.step)


if __name__ == "__main__":
    main()
