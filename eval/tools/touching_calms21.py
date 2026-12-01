"""What touching does to social measures: Vole's own tracking and pose on CalMS21 videos against the expert.

    uv run --extra train python eval/tools/touching_calms21.py track [--reuse]
    uv run --extra train python eval/tools/touching_calms21.py judge

Data (CC BY 4.0, Sun et al. 2021, CaltechDATA s0vdx-0k302): 10 of the 19 task-1 test videos (the owner's disk has
little room; fetched one by one from the 28 GB zip with ``eval/tools/remote_zip.py``) in eval/data/calms21/videos/,
and the expert's frame-by-frame labels with the dataset's own pose (MARS, a network: not a person) in
eval/data/calms21/npz/. A black resident with a head cable and a white intruder in a home cage, 30 frames/s, 48 min.

``track``: the several-animal tracker (two mice, "both" polarity: one darker and one lighter than the floor, so the
coat decides contacts; each video's floor found from its median frame (``floor_of``); a 9 cm mouse assumed from MARS' nose to tail
base) and the general pose model, as the application runs them. Writes eval/out/touching_calms21/<video>/.

``judge`` compares two sources on the same videos and the same expert:
* **MARS**: the dataset's points (what the published classifiers use);
* **Vole**: Vole's tracking and pose from the video (what a user of Vole gets).
For each: (1) the resident's investigation from one fixed rule (nose within 2 cm of the intruder's nose, tail base or
body axis), seconds per video against the expert's; (2) classifiers for investigation and mount trained and judged
by video (5 folds of 2 videos, the same folds for both sources), frame F1 against the expert. For Vole also: names
(which tracked mouse is the resident, against MARS), body centre and nose against MARS by how close the mice are
(MARS is a network, so this is agreement, not error), and the share of touching moments with the nose inside the
other mouse's outline. Writes eval/results/touching/calms21.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "eval" / "tools"))

VIDEOS = REPO / "eval" / "data" / "calms21" / "videos"
NPZ = REPO / "eval" / "data" / "calms21" / "npz"
OUT = REPO / "eval" / "out" / "touching_calms21"
RESULTS = REPO / "eval" / "results" / "touching"
LENGTH_CM = 9.0
NOSE_CM = 2.0
FOLDS = 5


def names() -> list[str]:
    return sorted(p.stem for p in VIDEOS.glob("*.mp4"))


def mars(name: str):  # noqa: ANN201
    from calms21 import tracks_from
    return tracks_from(NPZ / f"test__{name}.npz")


def floor_of(video: Path) -> list[tuple[int, int]]:
    """The bedding of this video's cage: the largest bright, textured region of the median of 25 frames, as a
    rectangle (1st to 99th percentile of its pixels). The cage sits a little differently in each video."""
    from vole.video import VideoReader

    with VideoReader(video) as r:
        n = r.index.n_frames
        pics = [r.read(int(k)) for k in np.linspace(0, n - 1, 25)]
    f = np.median(np.stack(pics), 0).astype(np.float32)
    m = cv2.blur(f, (15, 15))
    sd = np.sqrt(np.maximum(cv2.blur(f * f, (15, 15)) - m * m, 0))
    b = ((sd > np.percentile(sd, 40)) & (m > np.percentile(m, 30))).astype(np.uint8)
    b = cv2.morphologyEx(b, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
    _, lab, st, _ = cv2.connectedComponentsWithStats(b)
    ys, xs = np.nonzero(lab == 1 + int(np.argmax(st[1:, 4])))
    x0, x1 = (int(v) for v in np.percentile(xs, [1, 99]))
    y0, y1 = (int(v) for v in np.percentile(ys, [1, 99]))
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def body_px(tr) -> float:  # noqa: ANN001
    return float(np.nanmedian(tr.length))


FINDER = "brightness"  # how the mice are found (--finder); results before P6 are by brightness
TAG = ""  # --tag: outputs in eval/out/touching_calms21<tag>/ and eval/results/touching/calms21<tag>.json


def track(reuse: bool) -> None:
    from vole.pose.general import general_model_path
    from vole.pose.run import PoseModel, run_pose
    from vole.tracking.classical.multi import track_video_multi
    from vole.tracking.classical.tracker import ClassicalParams
    from vole.tracking.context import TrackerContext
    from vole.tracks import load_tracks, save_tracks
    from vole.video import VideoReader

    model = PoseModel.load(general_model_path())
    for name in names():
        out = OUT / name
        out.mkdir(parents=True, exist_ok=True)
        if reuse and (out / "posed.nc").exists():
            continue
        video = VIDEOS / f"{name}.mp4"
        ref, _ = mars(name)
        px = body_px(ref)
        with VideoReader(video) as r:
            h, w = r.index.height, r.index.width
        mask = np.zeros((h, w), np.uint8)
        floor = floor_of(video)
        (out / "floor.json").write_text(json.dumps(floor))
        cv2.fillPoly(mask, [np.array(floor, np.int32)], 1)
        t0 = time.monotonic()
        if reuse and (out / "tracks.nc").exists():
            tracks = load_tracks(out / "tracks.nc")
        else:
            ctx = TrackerContext(arena_mask=mask.astype(bool), px_per_cm=px / LENGTH_CM, polarity="both",
                                 n_animals=2, animal_length_cm=LENGTH_CM)
            tracks = track_video_multi(video, ctx, ClassicalParams(finder=FINDER), learned_identity="off")
            save_tracks(tracks, out / "tracks.nc")
        t1 = time.monotonic()
        posed = run_pose(model, video, tracks)
        save_tracks(posed, out / "posed.nc")
        print(f"{name}: {tracks.n_frames} frames, tracked {t1 - t0:.0f} s, pose {time.monotonic() - t1:.0f} s, "
              f"contacts {len(tracks.attrs['contacts'])} listed {tracks.attrs['contacts_listed']}", flush=True)


# ---------------------------------------------------------------- judging

def naming_per_frame(posed, ref, tracks, reviewed: bool) -> tuple[np.ndarray, float]:  # noqa: ANN001
    """Which of Vole's two animals is the resident (MARS mouse 0) on each frame, and the share of frames (both
    found) where Vole's names match MARS'. As tracked: one naming for the whole video (the one that fits more
    frames). Reviewed: the user is assumed to answer every listed contact rightly, so the naming is chosen afresh
    after each listed contact (the majority of MARS' frames between two listed contacts)."""
    n = min(posed.n_frames, ref.n_frames)
    v = np.stack([posed.point("body_centre", a)[:n] for a in range(2)], 1)
    m = np.stack([ref.point("body_centre", a)[:n] for a in range(2)], 1)
    same = np.hypot(*(v[:, 0] - m[:, 0]).T) + np.hypot(*(v[:, 1] - m[:, 1]).T)
    swap = np.hypot(*(v[:, 0] - m[:, 1]).T) + np.hypot(*(v[:, 1] - m[:, 0]).T)
    ok = np.isfinite(same) & np.isfinite(swap)
    kept = ok & (same < swap)
    cuts = [0, n]
    if reviewed:
        t = posed.time_s[:n]
        cuts += [int(np.searchsorted(t, c["stop_s"], side="right")) for c in tracks.attrs["contacts"] if c["listed"]]
    cuts = sorted(set(min(max(c, 0), n) for c in cuts))
    res = np.zeros(n, int)
    for a, b in zip(cuts[:-1], cuts[1:], strict=True):
        k, o = kept[a:b].sum(), ok[a:b].sum()
        res[a:b] = 0 if k >= o - k else 1
    right = float(np.mean((res[ok] == 0) == kept[ok])) if ok.any() else float("nan")
    return res, right


def ordered(posed, res: np.ndarray):  # noqa: ANN001
    """The tracks with the resident first on every frame (``res[f]``: Vole's index of the resident)."""
    import dataclasses

    from vole.tracks.model import Outlines
    n = len(res)
    idx = np.stack([res, 1 - res], 1)  # (n, 2)
    rows = np.arange(n)[:, None]
    fields = {}
    for k in ("position", "confidence", "state", "area", "orientation", "length", "width", "frame_confidence"):
        arr = getattr(posed, k)[:n]
        fields[k] = arr[rows, idx]
    polys = [[posed.outlines.get(t, int(i)) for i in idx[t]] for t in range(n)]
    cut = {"time_s": posed.time_s[:n], "frame": posed.frame[:n]}
    return dataclasses.replace(posed, **fields, **cut, individuals=["resident", "intruder"],
                               outlines=Outlines.from_polygons(polys),
                               signals={k: v[:n] for k, v in posed.signals.items()})


def point(tr, name: str, i: int) -> np.ndarray:  # noqa: ANN001
    for k in (name, f"pose_{name}"):
        if tr.has_keypoint(k):
            return tr.point(k, i)
    return np.full((tr.n_frames, 2), np.nan)


def seg_dist(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    t = np.clip(np.sum((p - a) * ab, 1) / np.maximum(np.sum(ab * ab, 1), 1e-9), 0, 1)
    return np.hypot(*(p - (a + t[:, None] * ab)).T)


def rule_investigation(tr, px_per_cm: float) -> np.ndarray:  # noqa: ANN001
    """Resident (animal 0) nose within 2 cm of the intruder's nose or tail base, or within 2 cm plus half a body
    width of its nose-to-tail-base axis. The same rule for both sources (points only, no outline)."""
    nose0 = point(tr, "nose", 0)
    nose1, tail1 = point(tr, "nose", 1), point(tr, "tail_base", 1)
    lim = NOSE_CM * px_per_cm
    half_w = 0.5 * float(np.nanmedian(tr.width[:, 1])) if np.isfinite(tr.width[:, 1]).any() else 0.0
    with np.errstate(invalid="ignore"):
        near = (np.hypot(*(nose0 - nose1).T) <= lim) | (np.hypot(*(nose0 - tail1).T) <= lim)
        near |= seg_dist(nose0, nose1, tail1) <= lim + half_w
    return near


def f1(truth: np.ndarray, det: np.ndarray) -> dict:
    tp, fp, fn = int((truth & det).sum()), int((~truth & det).sum()), int((truth & ~det).sum())
    return {"f1": 2 * tp / max(2 * tp + fp + fn, 1), "tp": tp, "fp": fp, "fn": fn}


def classifiers(sets: dict[str, list], behaviours: dict[str, int]) -> dict:
    """5-fold by video, the same folds for every source; frame F1 pooled over the held-out videos."""
    from vole.behaviour.classify import Example, smooth_flags, train
    from vole.behaviour.features import frame_features, windowed

    out = {}
    vids = names()
    fold = {v: i % FOLDS for i, v in enumerate(vids)}
    for src, items in sets.items():
        feats = {v: windowed(frame_features(tr, 0)) for v, tr, _ann in items}
        anns = {v: ann for v, _tr, ann in items}
        out[src] = {}
        for b, code in behaviours.items():
            tp = fp = fn = 0
            per_video = {}
            for k in range(FOLDS):
                exs = []
                for v in vids:
                    if fold[v] == k:
                        continue
                    ft = feats[v]
                    lab = np.zeros(len(ft.time_s), bool)
                    n = min(len(lab), len(anns[v]))
                    lab[:n] = anns[v][:n] == code
                    exs.append(Example(ft, lab, np.ones(len(lab), bool), v))
                clf = train(exs, b, None)
                for v in vids:
                    if fold[v] != k:
                        continue
                    ft = feats[v]
                    truth = np.zeros(len(ft.time_s), bool)
                    n = min(len(truth), len(anns[v]))
                    truth[:n] = anns[v][:n] == code
                    det = smooth_flags(ft.time_s, clf.probability(ft), ft.known, clf.smoothing)
                    r = f1(truth, det)
                    tp, fp, fn = tp + r["tp"], fp + r["fp"], fn + r["fn"]
                    per_video[v] = {"expert_s": float(truth.sum() / 30.0), "detected_s": float(det.sum() / 30.0)}
            out[src][b] = {"frame_f1": round(2 * tp / max(2 * tp + fp + fn, 1), 3),
                           "precision": round(tp / max(tp + fp, 1), 3), "recall": round(tp / max(tp + fn, 1), 3),
                           "per_video": per_video}
            print(f"  classifier {src} {b}: F1 {out[src][b]['frame_f1']}", flush=True)
    return out


def agreement_by_closeness(posed, ref, px: float) -> dict:  # noqa: ANN001
    """Body centre and nose of Vole against MARS (resident first in both), by MARS centre distance in body
    lengths: close (< 0.75), near (< 1.5), apart."""
    n = min(posed.n_frames, ref.n_frames)
    mc = np.stack([ref.point("body_centre", a)[:n] for a in range(2)], 1)
    gap = np.hypot(*(mc[:, 0] - mc[:, 1]).T) / px
    out = {}
    for cls, lo, hi in (("close", 0, 0.75), ("near", 0.75, 1.5), ("apart", 1.5, 1e9)):
        sel = (gap >= lo) & (gap < hi)
        row = {"frames": int(sel.sum())}
        for kp in ("body_centre", "nose"):
            e = []
            for a in range(2):
                d = np.hypot(*(point(posed, kp, a)[:n] - point(ref, kp, a)[:n]).T) / px
                e.append(d[sel])
            e = np.concatenate(e)
            fin = np.isfinite(e)
            row[kp] = {"found": float(fin.mean()) if len(e) else None,
                       "median_pct_length": float(np.median(e[fin]) * 100) if fin.any() else None,
                       "over_half_length": float(np.mean(e[fin] > 0.5)) if fin.any() else None}
        out[cls] = row
    return out


def judge() -> None:
    from parity.touching_video import score as nose_on_neighbour

    from vole.tracks import load_tracks

    behaviours = {"investigation": 1, "mount": 2}
    result = {"videos": names(), "per_video": {}, "rule": {}, "classifiers": None}
    sets = {"MARS": [], "Vole": []}
    rule_rows = []
    agree = []
    for name in names():
        ref, ann = mars(name)
        px = body_px(ref)
        posed = load_tracks(OUT / name / "posed.nc")
        tracks = load_tracks(OUT / name / "tracks.nc")
        res_raw, kept_raw = naming_per_frame(posed, ref, tracks, reviewed=False)
        res, kept = naming_per_frame(posed, ref, tracks, reviewed=True)
        vole = ordered(posed, res)
        vole_raw = ordered(posed, res_raw)
        n = min(vole.n_frames, ref.n_frames, len(ann))
        inv = ann[:n] == 1
        rm = rule_investigation(ref, px / LENGTH_CM)[:n]
        rv = rule_investigation(vole, px / LENGTH_CM)[:n]
        rv_raw = rule_investigation(vole_raw, px / LENGTH_CM)[:n]
        row = {"frames": n, "names_match_MARS_as_tracked": round(kept_raw, 4),
               "names_match_MARS_after_review": round(kept, 4),
               "rule_Vole_as_tracked_f1": f1(inv, rv_raw)["f1"],
               "contacts": len(tracks.attrs["contacts"]), "contacts_listed": tracks.attrs["contacts_listed"],
               "expert_investigation_s": float(inv.sum() / 30), "rule_MARS_s": float(rm.sum() / 30),
               "rule_Vole_s": float(rv.sum() / 30), "rule_MARS_f1": f1(inv, rm)["f1"], "rule_Vole_f1": f1(inv, rv)["f1"],
               "agreement_with_MARS": agreement_by_closeness(vole, ref, px),
               "nose_on_neighbour": nose_on_neighbour(posed, posed)}
        result["per_video"][name] = row
        rule_rows.append((inv, rm, rv))
        agree.append(row["agreement_with_MARS"])
        sets["MARS"].append((name, ref, ann))
        sets["Vole"].append((name, vole, ann))
        print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()
                     if not isinstance(v, dict)}, flush=True)
    inv = np.concatenate([r[0] for r in rule_rows])
    for i, src in ((1, "MARS"), (2, "Vole")):
        det = np.concatenate([r[i] for r in rule_rows])
        secs_e = [result["per_video"][v]["expert_investigation_s"] for v in names()]
        secs_s = [result["per_video"][v][f"rule_{src}_s"] for v in names()]
        result["rule"][src] = {**f1(inv, det), "r_seconds_per_video": float(np.corrcoef(secs_e, secs_s)[0, 1])}
    result["classifiers"] = classifiers(sets, behaviours)
    for src in ("MARS", "Vole"):
        e = [v["expert_s"] for v in result["classifiers"][src]["investigation"]["per_video"].values()]
        d = [v["detected_s"] for v in result["classifiers"][src]["investigation"]["per_video"].values()]
        result["classifiers"][src]["investigation"]["r_seconds_per_video"] = float(np.corrcoef(e, d)[0, 1])
        result["classifiers"][src]["investigation"]["mean_abs_diff_s"] = float(np.mean(np.abs(np.subtract(e, d))))
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"calms21{TAG}.json").write_text(json.dumps(result, indent=1, default=float))
    print(json.dumps({"rule": result["rule"],
                      "classifiers": {s: {b: {k: v for k, v in r.items() if k != "per_video"} for b, r in c.items()}
                                      for s, c in result["classifiers"].items()}}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("track", "judge"))
    ap.add_argument("--reuse", action="store_true")
    ap.add_argument("--finder", default="brightness", choices=("brightness", "learned", "auto"))
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    global OUT, FINDER, TAG
    FINDER, TAG = a.finder, a.tag
    OUT = OUT.with_name(OUT.name + a.tag)
    track(a.reuse) if a.command == "track" else judge()


if __name__ == "__main__":
    main()
