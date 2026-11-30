"""D5: posture and gait from top-view points (docs/PARITY.md section 12), checked three ways.

    uv run python eval/tools/parity/posture_gait.py [--parts sturman,yohimbine,diazepam]

1. **Two sources of points agree** (Sturman et al.'s 20 open-field videos): the measures from the lab's own
   DeepLabCut points against those from Vole's general model (``pose_on_sturman_tracks.py --out
   eval/out/sturman_oft_pose_c``), per video, intraclass correlation (absolute agreement).
2. **Stride frequency behaves like a stride**: in the published range for mice and rising with walking speed
   (stride frequency in bands of walking speed, pooled over animals).
3. **Drug sets** (exploratory: no published gait effect at these doses is assumed): yohimbine with the lab's
   DeepLabCut points, diazepam with Vole's model B points; groups compared animal by animal (permutation test on
   the difference of means).

Writes ``eval/results/parity/posture_gait.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "eval" / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from vole.agreement import icc  # noqa: E402
from vole.behaviour.posture import GaitSettings, posture_measures  # noqa: E402
from vole.tracks import FrameState, Tracks  # noqa: E402

# the Bohacek lab's point names -> the general model's
DLC_NAMES = {"nose": "nose", "neck": "neck", "bodycentre": "mouse_center", "tailbase": "tail_base",
             "hipl": "left_hip", "hipr": "right_hip", "bcl": "left_midside", "bcr": "right_midside",
             "earl": "left_ear", "earr": "right_ear", "headcentre": "head_midpoint"}
MEASURES = ("spine_bend_deg_median", "spine_bend_deg_walking", "body_stretch_still", "stretched_share",
            "bunched_share", "body_width_bl_median")
GAIT = ("stride_hz", "stride_length_bl", "walking_speed_bl_s")
SPEED_BANDS = ((1.5, 2.25), (2.25, 3.0), (3.0, 4.0), (4.0, 8.0))


def tracks_from_points(time_s: np.ndarray, pts: dict[str, np.ndarray]) -> Tracks:
    """A one-animal Tracks from ``{our name: (frames, 3) x, y, likelihood}``; the body centre is the points'."""
    names = ["body_centre", *pts]
    tr = Tracks.empty(time_s, keypoints=names)
    for n, v in pts.items():
        k = tr.keypoint_index(n)
        tr.position[:, 0, k] = v[:, :2]
        tr.confidence[:, 0, k] = v[:, 2]
    tr.position[:, 0, 0] = pts["mouse_center"][:, :2]
    tr.confidence[:, 0, 0] = 1.0
    ok = np.isfinite(pts["mouse_center"][:, :2]).all(1) & (pts["mouse_center"][:, 2] > 0.5)
    tr.state[:, 0] = np.where(ok, FrameState.GOOD, FrameState.NOT_FOUND)
    tr.position[~ok, 0, 0] = np.nan
    return tr


def sturman_dlc(vid: str) -> Tracks:
    from pseudo import read_dlc_output
    from syllables_sturman import frame_rows

    csv = REPO / "eval" / "data" / "sturman_dlc" / "OFT" / f"{vid}.csv"
    pts, n = read_dlc_output(csv.read_text(encoding="utf-8", errors="replace"))
    tr, rows = frame_rows(vid)
    rows = np.clip(rows, 0, n - 1)
    return tracks_from_points(tr.time_s, {ours: pts[theirs][rows] for theirs, ours in DLC_NAMES.items()})


def flat(m: dict) -> dict:
    out = {k: m.get(k) for k in MEASURES}
    out.update({k: m["gait"].get(k) for k in (*GAIT, "straight_walking_s", "walk_windows", "peak_contrast")})
    return out


def by_speed(tracks: list[Tracks]) -> dict:
    """Stride frequency per band of walking speed: every straight-walking window of every animal, by its mean
    speed, pooled; against all animals' resting windows."""
    from vole.behaviour.posture import gait, stride_peak

    ws = [gait(tr, 0, GaitSettings(min_walk_windows=10**9))["_windows"] for tr in tracks]
    ws = [w for w in ws if len(w["walk"]) or len(w["rest"])]
    by_fps: dict[int, list[dict]] = {}
    for w in ws:  # pool only spectra on the same frequency grid
        by_fps.setdefault(len(w["freqs"]), []).append(w)
    w0 = max(by_fps.values(), key=len)
    freqs = w0[0]["freqs"]
    walk = np.concatenate([w["walk"] for w in w0 if len(w["walk"])])
    speeds = np.concatenate([w["speeds"] for w in w0 if len(w["walk"])])
    rest = np.concatenate([w["rest"] for w in w0 if len(w["rest"])]).mean(0)
    out = {}
    for lo, hi in SPEED_BANDS:
        sel = (speeds >= lo) & (speeds < hi)
        if sel.sum() >= 10:
            f, c = stride_peak(freqs, walk[sel].mean(0), rest)
            out[f"{lo}-{hi}"] = {"windows": int(sel.sum()), "stride_hz": round(f, 2), "contrast": round(c, 2)}
        else:
            out[f"{lo}-{hi}"] = {"windows": int(sel.sum()), "stride_hz": None}
    return out


def permutation(a: list[float], b: list[float], n: int = 5000, seed: int = 0) -> float:
    a, b = np.asarray([x for x in a if x is not None], float), np.asarray([x for x in b if x is not None], float)
    if len(a) < 3 or len(b) < 3:
        return float("nan")
    obs = abs(a.mean() - b.mean())
    pool = np.r_[a, b]
    rng = np.random.default_rng(seed)
    hits = sum(abs(p[:len(a)].mean() - p[len(a):].mean()) >= obs for p in (rng.permutation(pool) for _ in range(n)))
    return (hits + 1) / (n + 1)


def groups_test(per: dict[str, dict], groups: dict[str, str], control: str, others: list[str]) -> dict:
    out = {}
    for key in (*MEASURES, *GAIT):
        row = {}
        for g in [control, *others]:
            v = [per[a][key] for a in per if groups.get(a) == g and per[a][key] is not None]
            row[g] = round(float(np.mean(v)), 3) if v else None
        for g in others:
            row[f"p_{control}_vs_{g}"] = round(permutation([per[a][key] for a in per if groups.get(a) == control],
                                                           [per[a][key] for a in per if groups.get(a) == g]), 4)
        out[key] = row
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="sturman,yohimbine,diazepam")
    a = ap.parse_args()
    dest = REPO / "eval" / "results" / "parity" / "posture_gait.json"
    result = json.loads(dest.read_text(encoding="utf-8")) if dest.exists() else {}
    parts = a.parts.split(",")
    if "sturman" in parts:
        from vole.tracks import load_tracks

        vids = sorted(p.stem for p in (REPO / "eval" / "data" / "sturman_dlc" / "OFT").glob("*.csv"))
        dlc_tr = {v: sturman_dlc(v) for v in vids}
        vole_dir = REPO / "eval" / "out" / "sturman_oft_pose_c"
        vole_tr = {v: load_tracks(vole_dir / f"{v}.vole-tracks.nc") for v in vids
                   if (vole_dir / f"{v}.vole-tracks.nc").exists()}
        per = {"dlc": {v: flat(posture_measures(t)) for v, t in dlc_tr.items()},
               "vole": {v: flat(posture_measures(t)) for v, t in vole_tr.items()}}
        both = sorted(set(per["dlc"]) & set(per["vole"]))
        agree = {}
        for key in (*MEASURES, *GAIT):
            rows = [[per["dlc"][v][key], per["vole"][v][key]] for v in both]
            rows = [r for r in rows if None not in r]
            if len(rows) >= 3:
                m = np.array(rows, float)
                ic = icc(m)
                agree[key] = {"videos": len(rows), "icc_a1": round(ic["icc_a1"], 3),
                              "mean_dlc": round(float(m[:, 0].mean()), 3), "mean_vole": round(float(m[:, 1].mean()), 3)}
        result["sturman"] = {"per_video": per, "agreement": agree,
                             "stride_by_speed_dlc": by_speed(list(dlc_tr.values())),
                             "stride_by_speed_vole": by_speed(list(vole_tr.values())) if vole_tr else None}
        print(json.dumps({"agreement": agree, "by_speed_dlc": result["sturman"]["stride_by_speed_dlc"],
                          "by_speed_vole": result["sturman"]["stride_by_speed_vole"]}, indent=1), flush=True)
    if "yohimbine" in parts:
        from syllables_yohimbine import DATA, NAMES, animals, points

        per, groups, trs = {}, {}, []
        with zipfile.ZipFile(DATA / "data.zip") as z:
            for an, f, g in animals():
                t, p, c = points(z, f)
                pts = {ours: np.c_[p[:, k], c[:, k]] for k, ours in enumerate(NAMES.values())}
                tr = tracks_from_points(t, pts)
                per[an], groups[an] = flat(posture_measures(tr)), g
                trs.append(tr)
        result["yohimbine"] = {"per_animal": per, "groups": groups,
                               "tests": groups_test(per, groups, "vehicle", ["3 mg/kg", "6 mg/kg"]),
                               "stride_by_speed": by_speed(trs)}
        print(json.dumps(result["yohimbine"]["tests"], indent=1), flush=True)
    if "diazepam" in parts:
        from syllables_diazepam import POSE, _videos

        from vole.tracks import load_tracks

        per, groups = {}, {}
        for v, g in _videos():
            tr = load_tracks(POSE / f"{v}.vole-tracks.nc")
            per[v], groups[v] = flat(posture_measures(tr)), g
        result["diazepam"] = {"per_animal": per, "groups": groups, "points": "Vole model B",
                              "tests": groups_test(per, groups, "0 mg/kg", ["1 mg/kg", "2 mg/kg", "3 mg/kg"])}
        print(json.dumps(result["diazepam"]["tests"], indent=1), flush=True)
    dest.write_text(json.dumps(result, indent=1, default=float), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
