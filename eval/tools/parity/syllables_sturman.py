"""D2: Vole's movement syllables on Sturman's open field, on the same points and grid as keypoint-MoSeq (PARITY.md).

    uv run python eval/tools/parity/syllables_sturman.py [--fits 5] [--states 50] [--out DIR]

Input: the Bohacek lab's DeepLabCut points of the 20 open-field videos (the 11 body points keypoint-MoSeq got in
``kpms_sturman.py``, likelihood as confidence), each video frame given its DeepLabCut row, times from Vole's tracks
of the same videos. Writes per-video ``<vid>.csv`` (one row per video frame, syllable) and ``summary.json`` in the layout ``kpms_sturman.py score --dir`` reads, then
scores them the same way (``eval/results/parity/syllables_sturman.json``).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "eval" / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from kpms_sturman import BODY  # noqa: E402
from pseudo import read_dlc_output  # noqa: E402

from vole.behaviour.syllables import SyllableInput, SyllableSettings, find_syllables  # noqa: E402
from vole.tracks import load_tracks  # noqa: E402


def frame_rows(vid: str):  # noqa: ANN201
    """Vole's tracks of a Sturman open-field video and, per frame, the DeepLabCut row (their files have 6 rows more
    than the videos have frames; matched by the shift that brings the body centres together, ``sturman_dlc.py``)."""
    from sturman_dlc import DLC, best_shift, read_dlc

    tr = load_tracks(REPO / "eval" / "out" / "sturman_oft_pose" / f"{vid}.vole-tracks.nc")
    shift, _ = best_shift(tr, read_dlc(DLC / "OFT" / f"{vid}.csv"))
    return tr, tr.frame - shift


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fits", type=int, default=5)
    ap.add_argument("--states", type=int, default=50)
    ap.add_argument("--out", default=str(REPO / "eval" / "out" / "parity" / "syllables_sturman"))
    a = ap.parse_args()
    names = BODY.split(",")
    inputs = {}
    for csv in sorted((REPO / "eval" / "data" / "sturman_dlc" / "OFT").glob("*.csv")):
        pts, n = read_dlc_output(csv.read_text(encoding="utf-8", errors="replace"))
        tr, rows = frame_rows(csv.stem)
        rows = np.clip(rows, 0, n - 1)
        p = np.stack([pts[q][rows, :2] for q in names], 1)
        c = np.stack([pts[q][rows, 2] for q in names], 1)
        inputs[csv.stem] = SyllableInput(p, c, tr.time_s, names, ["nose", "headcentre"], ["tailbase"])
    s = SyllableSettings(rate_hz=25.0, n_fits=a.fits, n_states=a.states)
    t0 = time.perf_counter()
    res = find_syllables(inputs, s, progress=lambda i, n: print(f"fit {i}/{n}", flush=True))
    secs = time.perf_counter() - t0
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for vid, inp in inputs.items():
        g = res.times[vid]
        idx = np.clip(np.searchsorted(g, inp.time_s - 0.5 / s.rate_hz), 0, len(g) - 1)
        lab = res.labels[vid][idx]
        np.savetxt(out / f"{vid}.csv", np.c_[np.arange(len(lab)), lab], fmt="%d", delimiter=",",
                   header="frame,syllable", comments="")
    summary = {"tool": "vole.behaviour.syllables", "version": "parity-D2", "kappa": res.stickiness,
               "latent_dim": res.dims, "variance_kept": res.variance_kept, "seeds": a.fits, "best_model": "best",
               "median_duration_s": res.median_duration_s, "n_syllables_above_0.5pct": res.n_syllables,
               "fitting_time_s": round(secs, 1), "jax_backend": "none (NumPy, processor)",
               "agreement_between_fits_ari": res.agreement_between_fits_ari,
               "loglik_per_moment": res.loglik_per_moment, "ar_iters": None, "full_iters": s.max_iter,
               "stickiness_scan": res.__dict__.get("stickiness_scan")}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "stickiness_scan"}, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
