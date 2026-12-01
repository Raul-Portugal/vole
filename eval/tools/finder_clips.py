"""One mouse on other labs' real video, against a person's outline on every frame (DAMM), found by brightness, by
the learned finder, or as chosen automatically (docs/PARITY.md, P6).

    uv run python eval/tools/finder_clips.py [--clip NAME|all] [--finder brightness|learned|auto|each] [--reuse]

Data: DAMM's single-animal tracking clips (Kaul et al. 2024, Sci Rep; Hugging Face ``gauravkaul/DAMM_mouse_detection``,
``tracking_datasets.zip``, CC BY 4.0), unzipped to eval/data/damm/. The rat clip is left out. Floors placed by eye
on the median of 15 frames; scale unknown (a 9 cm mouse is assumed from the person's outlines; the mouse's colour
against the floor is set per clip). Which of DAMM's outlined pictures share a set-up with these clips is not
known, except the Golden lab's (held out of the finder's check model).

Reports per clip and way of finding: share of the person's frames where Vole found the mouse, body centre's
distance from the outline's centroid (median and 95th percentile, in body lengths), and, for "auto", which way
was chosen and why. Writes eval/out/finder/clips/<clip>_<finder>/ and eval/results/finder/clips_<finder>.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from vole.tracking.classical.tracker import ClassicalParams, track_video  # noqa: E402
from vole.tracking.context import TrackerContext  # noqa: E402
from vole.tracks import FrameState, load_tracks, save_tracks  # noqa: E402
from vole.video import VideoReader  # noqa: E402

DATA = REPO / "eval" / "data" / "damm" / "tracking_datasets" / "single_animal_tracking"
OUT = REPO / "eval" / "out" / "finder" / "clips"
RESULTS = REPO / "eval" / "results" / "finder"
LENGTH_CM = 9.0

CLIPS = {
    "epm": {"dir": "epm_1", "polarity": "dark",
            "floor": [(535, 60), (600, 60), (600, 430), (970, 430), (970, 500), (600, 500), (600, 880), (535, 880),
                      (535, 500), (215, 500), (215, 430), (535, 430)]},
    "golden_of": {"dir": "golden_mouse_open_field_social_familiarity_cd1_absent_01", "polarity": "dark",
                  "floor": [(10, 10), (1490, 10), (1490, 1340), (10, 1340)]},
    "oft": {"dir": "oft_12", "polarity": "dark", "floor": [(120, 70), (700, 70), (700, 520), (120, 520)]},
    "pennington": {"dir": "pennington_mouse_operant_chamber_exploration_02", "polarity": "dark",
                   "floor": [(45, 30), (300, 30), (300, 235), (45, 235)]},
    "spinach": {"dir": "single_spinach", "polarity": "dark", "floor": [(500, 0), (1450, 0), (1450, 1065), (500, 1065)]},
    "smear": {"dir": "smear_mouse_operant_chamber_olfactory_search_raw_01", "polarity": "dark",
              "floor": [(95, 35), (970, 35), (970, 585), (95, 585)]},
}


def reference(d: Path, n_frames: int) -> tuple[np.ndarray, float]:
    """Outline centroid per frame (NaN where the person outlined nothing) and the mouse's typical length (px)."""
    meta = json.loads((d / "metadata.json").read_text())
    ref = np.full((n_frames, 2), np.nan)
    lengths = []
    for e in meta["annotations"]:
        f = int(e["frame_id"])
        if f >= n_frames or not e["annotations"]:
            continue
        a = max(e["annotations"], key=lambda a: sum(len(s) for s in a["segmentation"]))
        pts = np.concatenate([np.asarray(s, np.float64).reshape(-1, 2) for s in a["segmentation"] if len(s) >= 6])
        m = cv2.moments(pts.astype(np.float32))
        if m["m00"] > 0:
            ref[f] = (m["m10"] / m["m00"], m["m01"] / m["m00"])
            lengths.append(max(cv2.minAreaRect(pts.astype(np.float32))[1]))
    return ref, float(np.median(lengths))


def run(name: str, finder: str, reuse: bool) -> dict:
    clip = CLIPS[name]
    d = DATA / clip["dir"]
    video = d / f"{clip['dir']}.mp4"
    with VideoReader(video) as r:
        n, h, w = r.n_frames, r.index.height, r.index.width
    ref, body_px = reference(d, n)
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [np.array(clip["floor"], np.int32)], 1)
    out = OUT / f"{name}_{finder}"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "tracks.nc"
    if reuse and path.exists():
        tracks = load_tracks(path)
    else:
        ctx = TrackerContext(arena_mask=mask.astype(bool), px_per_cm=body_px / LENGTH_CM, polarity=clip["polarity"],
                             animal_length_cm=LENGTH_CM)
        tracks = track_video(video, ctx, ClassicalParams(finder=finder))
        save_tracks(tracks, path)
    judged = np.isfinite(ref).all(1)
    found = (tracks.state[:, 0] != FrameState.NOT_FOUND) & np.isfinite(tracks.position[:, 0, 0]).all(1)
    both = judged & found
    err = np.hypot(*(tracks.position[both, 0, 0] - ref[both]).T) / body_px
    summary = {"clip": name, "finder_setting": finder, "finder": tracks.attrs.get("finder"),
               "body_length_px": round(body_px, 1), "judged_frames": int(judged.sum()),
               "found": round(float(both.sum() / max(1, judged.sum())), 4),
               "centre_error_lengths_median": round(float(np.median(err)), 4) if len(err) else None,
               "centre_error_lengths_p95": round(float(np.percentile(err, 95)), 4) if len(err) else None,
               "far_off_share": round(float((err > 0.5).mean()), 4) if len(err) else None}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary), flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", default="all")
    ap.add_argument("--finder", default="each", choices=["brightness", "learned", "auto", "each"])
    ap.add_argument("--reuse", action="store_true")
    a = ap.parse_args()
    names = list(CLIPS) if a.clip == "all" else [a.clip]
    finders = ["brightness", "learned", "auto"] if a.finder == "each" else [a.finder]
    RESULTS.mkdir(parents=True, exist_ok=True)
    for f in finders:
        res = [run(n, f, a.reuse) for n in names]
        if a.clip == "all":
            (RESULTS / f"clips_{f}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
