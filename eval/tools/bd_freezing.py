"""Freezing on BehaviorDEPOT's two demo videos against a person's frame-by-frame scoring.

    uv run python eval/tools/bd_freezing.py [--out eval/out/bd_freezing] [--reuse]

Data (eval/data/behaviordepot, not in git): Gabriel et al. (2022) eLife 11:e74314, BehaviorDEPOT,
GPL-3.0 (the repository and its wiki state the whole work is GPL-3.0). Videos from the demo-data
folder the authors link from their GitHub README; the person's freezing scoring
(`hB_demo*_manual_annotations.mat`, one 0/1 value per frame) from the repository's `demo` folder.
* demo 1: fear-conditioning chamber, grid floor, 50 fps, 1000 x 750, 2 minutes, 20 bouts scored.
* demo 2: platform-mediated avoidance, a mouse with a head-mounted implant and cable, 30 fps webcam,
  640 x 480, 2 minutes, 27 bouts scored.
Vole's freezing rule (the freezing assay: compartment tracker, the share of the body outline
changing per second, averaged over 1 s, stretches of at least 1 s) at each threshold, for two
signals: frames 0.2 s apart (``changed_share_lagged``, the freezing assay's since session 14) and
consecutive frames (``changed_share``, before). The threshold is chosen on one video and tested on
the other; the shipped rule is reported too.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.io as sio

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from vole.measures import ImmobilityRule, immobility  # noqa: E402
from vole.measures.definitions import freezing  # noqa: E402
from vole.tracking.compartments import CompartmentParams, even_compartments, track_compartments  # noqa: E402
from vole.tracks import load_tracks, save_tracks  # noqa: E402

DATA = Path("eval/data/behaviordepot")
FREEZING_RULE = freezing().immobility_rule
VIDEOS = {  # name: (video, scoring file, chamber floor box x0, y0, x1, y1 in pixels)
    "demo1": ("videos/demo1_video.avi", "demo1/hB_demo1_manual_annotations.mat.mat", (150, 70, 850, 650)),
    "demo2": ("videos/demo2_video.avi", "demo2/hB_demo2_manual_annotations.mat", (135, 90, 490, 385)),
}
SIGNALS = {  # signal: thresholds tried
    "changed_share_lagged": [round(x, 2) for x in np.arange(0.3, 1.51, 0.05)],  # the freezing assay's
    "changed_share": [round(x, 2) for x in np.arange(0.1, 8.01, 0.1)],  # consecutive frames (until session 14)
}


def read_scoring(path: Path) -> np.ndarray:
    try:
        m = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
        return np.asarray(m["hBehavior"].Freezing.Vector, float).ravel() > 0.5
    except NotImplementedError:  # MATLAB 7.3 file
        import h5py
        with h5py.File(path) as h:
            return np.asarray(h["hBehavior/Freezing/Vector"][()], float).ravel() > 0.5


def kappa(a: np.ndarray, b: np.ndarray) -> float:
    po = float(np.mean(a == b))
    pa, pb = float(np.mean(a)), float(np.mean(b))
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def bouts(flag: np.ndarray) -> list[tuple[int, int]]:
    d = np.diff(np.concatenate([[0], flag.astype(int), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1), strict=True))


def compare(soft: np.ndarray, person: np.ndarray, fps: float) -> dict:
    n = min(len(soft), len(person))
    s, p = soft[:n], person[:n]
    k = int(round(fps))
    m = n // k
    ss = s[: m * k].reshape(m, k).mean(axis=1) >= 0.5
    ps = p[: m * k].reshape(m, k).mean(axis=1) >= 0.5
    return {
        "freezing_s_person": round(float(p.sum() / fps), 1),
        "freezing_s_software": round(float(s.sum() / fps), 1),
        "error_s": round(float((s.sum() - p.sum()) / fps), 1),
        "frames_agree": round(float(np.mean(s == p)), 3),
        "kappa_frames": round(kappa(s, p), 3),
        "seconds_agree": round(float(np.mean(ss == ps)), 3),
        "bouts_person": len(bouts(p)), "bouts_software": len(bouts(s)),
        "person_freezing_frames_found": round(float(s[p].mean()), 3) if p.any() else None,
        "software_freezing_frames_confirmed": round(float(p[s].mean()), 3) if s.any() else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="eval/out/bd_freezing")
    ap.add_argument("--reuse", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    per = {}
    for name, (video, scoring, box) in VIDEOS.items():
        person = read_scoring(DATA / scoring)
        track_file = out / f"{name}.vole-tracks.nc"
        if args.reuse and track_file.exists():
            tracks = load_tracks(track_file)
        else:
            t = time.monotonic()
            tracks = track_compartments(DATA / video, even_compartments(*box, 1), CompartmentParams(polarity="dark"))
            save_tracks(tracks, track_file)
            print(f"{name}: tracked in {time.monotonic() - t:.0f} s", flush=True)
        fps = (tracks.n_frames - 1) / float(tracks.time_s[-1] - tracks.time_s[0])
        found = float(np.mean(tracks.found(0)))
        res = {}
        for sig, ths in SIGNALS.items():
            res[sig] = {}
            for th in ths:
                imm = immobility(tracks, ImmobilityRule(threshold=th, signal=sig, min_bout_s=1.0))
                res[sig][th] = compare(np.asarray(imm.immobile, bool), person, fps)
        shipped = immobility(tracks, FREEZING_RULE)
        per[name] = {"fps": round(fps, 2), "frames_scored": int(len(person)), "frames_video": int(tracks.n_frames),
                     "found_share": round(found, 4), "by_threshold": res,
                     "shipped": compare(np.asarray(shipped.immobile, bool), person, fps)}

    def best(name: str, sig: str) -> float:  # smallest freezing-time error, ties to higher kappa
        r = per[name]["by_threshold"][sig]
        return min(r, key=lambda th: (abs(r[th]["error_s"]), -r[th]["kappa_frames"]))

    held_out = {}
    names = list(per)
    for sig in SIGNALS:
        held_out[sig] = {}
        for name in names:
            other = [n for n in names if n != name][0]
            th = best(other, sig)
            held_out[sig][name] = {"threshold_chosen_on": other, "threshold": th,
                                   **per[name]["by_threshold"][sig][th]}
    summary = {
        "source": "BehaviorDEPOT demo data, Gabriel et al. 2022 eLife 11:e74314, GPL-3.0; one person's scoring per video",
        "shipped_rule": FREEZING_RULE.to_dict(),
        "at_shipped_rule": {n: per[n]["shipped"] for n in names},
        "held_out": held_out,
        "best_on_own_video": {sig: {n: best(n, sig) for n in names} for sig in SIGNALS},
        "videos": {n: {k: v for k, v in per[n].items() if k not in ("by_threshold", "shipped")} for n in names},
        "by_threshold": {sig: {n: {str(th): r for th, r in per[n]["by_threshold"][sig].items()} for n in names}
                         for sig in SIGNALS},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("at_shipped_rule", "held_out", "best_on_own_video", "videos")},
                     indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
