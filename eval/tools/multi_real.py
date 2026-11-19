"""Several mice in one arena on real video, against another lab's tracking.

    uv run python eval/tools/multi_real.py [--clip aeon|octagon|all] [--reuse]

Data: the ``movement`` project's test data (gin.g-node.org/neuroinformatics/movement-test-data, CC BY 4.0),
downloaded to eval/data/movement_multi/:

* ``aeon``: three mice in Project Aeon's large round arena (shared by Chang Huan Lo, Sainsbury Wellcome Centre),
  12 s at 50 fps, 1440 x 1080, with SLEAP centroids that a person **proofread** ("can be considered ground
  truth"): a reference for which mouse is which. The mice are small (about 40 px long) and walk the band
  between the floor's edge and the outer wall, often touching. Scale from the arena (2 m across, assumed).
* ``octagon``: two mice competing for rewards in an octagon (Rastogi, Duan et al., bioRxiv
  10.1101/2025.02.14.638359), 3 min at 50 fps, with SLEAP's tracking (a model, **not proofread**): a
  reference for where the mice are, and for identity only where SLEAP and Vole agree or are looked at.

Writes eval/out/multi_real/<clip>/ (tracks, summary.json) and copies the summaries to
eval/results/multi_real/.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import h5py
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from vole.evaluation.identity import identity_metrics, position_metrics  # noqa: E402
from vole.tracking.classical.multi import track_video_multi  # noqa: E402
from vole.tracking.context import TrackerContext  # noqa: E402
from vole.tracks import CLASSICAL_KEYPOINTS, FrameState, Tracks, load_tracks, save_tracks  # noqa: E402
from vole.video import VideoReader  # noqa: E402

DATA = REPO / "eval" / "data" / "movement_multi"
OUT = REPO / "eval" / "out" / "multi_real"
RESULTS = REPO / "eval" / "results" / "multi_real"


def _reference(h5: Path, time_s: np.ndarray, centre_nodes: list[str] | None) -> tuple[Tracks, list[str]]:
    """SLEAP's tracks as Vole tracks (body centre: the mean of ``centre_nodes``, or the only node)."""
    with h5py.File(h5) as f:
        t = f["tracks"][:]  # (tracks, 2, nodes, frames)
        nodes = [n.decode() for n in f["node_names"][:]]
        names = [n.decode() for n in f["track_names"][:]]
    idx = [nodes.index(n) for n in centre_nodes] if centre_nodes else [0]
    centre = np.nanmean(t[:, :, idx, :], axis=2) if len(idx) > 1 else t[:, :, idx[0], :]
    n_frames = min(centre.shape[-1], len(time_s))
    ref = Tracks.empty(time_s[:n_frames], individuals=[f"ref_{n}" for n in names], keypoints=CLASSICAL_KEYPOINTS)
    for k in range(len(names)):
        xy = centre[k, :, :n_frames].T
        ok = np.isfinite(xy).all(1)
        ref.position[ok, k, 0] = xy[ok]
        ref.state[:, k] = np.where(ok, FrameState.GOOD, FrameState.NOT_FOUND)
    return ref, names


def _disk(shape: tuple[int, int], centre: tuple[float, float], radius: float) -> np.ndarray:
    mask = np.zeros(shape, np.uint8)
    cv2.circle(mask, (int(round(centre[0])), int(round(centre[1]))), int(round(radius)), 1, -1)
    return mask.astype(bool)


CLIPS = {
    # the floor circle is found from the bright floor of the first frame; the mice walk just outside it
    "aeon": {"video": "three-mice_Aeon_video.avi", "h5": "SLEAP_three-mice_Aeon_proofread.analysis.h5",
             "n": 3, "centre_nodes": None, "proofread": True, "arena_diameter_cm": 200.0, "floor": "bright",
             "ring_extra": 1.11},
    "octagon": {"video": "two-mice_octagon_video.mp4", "h5": "SLEAP_two-mice_octagon.analysis.h5",
                "n": 2, "centre_nodes": ["BodyUpper", "BodyLower"], "proofread": False, "floor": "octagon"},
}


def _arena(clip: dict, frame: np.ndarray) -> tuple[np.ndarray, float]:
    h, w = frame.shape[:2]
    if clip["floor"] == "bright":
        _, b = cv2.threshold(frame, 170, 255, cv2.THRESH_BINARY)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(b)
        k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        ys, xs = np.nonzero(lab == k)
        radius = float(np.sqrt(stats[k, cv2.CC_STAT_AREA] / np.pi))
        centre = (float(xs.mean()), float(ys.mean()))
        return _disk((h, w), centre, radius * clip["ring_extra"]), 2 * radius / clip["arena_diameter_cm"]
    # the octagon's floor up to the foot of each wall, placed by eye on the median of 25 frames
    pts = np.array([(497, 82), (885, 75), (1150, 330), (1160, 705), (905, 990), (515, 1000), (235, 720),
                    (235, 315)], np.int32)
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [pts], 1)
    return mask.astype(bool), None


def run_clip(name: str, reuse: bool) -> dict:
    clip = CLIPS[name]
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    video = DATA / clip["video"]
    with VideoReader(video) as r:
        time_s = r.index.time_s.copy()
        first = r.read(0)
    mask, px_per_cm = _arena(clip, first)
    ref, ref_names = _reference(DATA / clip["h5"], time_s, clip["centre_nodes"])
    # the mouse's length in pixels, for the matching distance: from SLEAP's nose to tail base where there
    if clip["centre_nodes"]:
        with h5py.File(DATA / clip["h5"]) as f:
            t = f["tracks"][:]
            nodes = [n.decode() for n in f["node_names"][:]]
        body_px = float(np.nanmedian(np.hypot(*(t[:, :, nodes.index("Nose"), :] - t[:, :, nodes.index("TailBase"), :])
                                               .transpose(1, 0, 2))))
    else:
        body_px = 9.0 * px_per_cm
    length_cm = 9.0
    if px_per_cm is None:
        px_per_cm = body_px / length_cm  # unknown scale: a 9 cm mouse, from SLEAP's length
    path = out / "tracks.nc"
    if reuse and path.exists():
        tracks = load_tracks(path)
    else:
        ctx = TrackerContext(arena_mask=mask, px_per_cm=px_per_cm, polarity="dark", n_animals=clip["n"],
                             animal_length_cm=length_cm)
        tracks = track_video_multi(video, ctx)
        save_tracks(tracks, path)
    ident = identity_metrics(tracks, ref, body_px)
    naming = {tracks.individuals[a]: ref.individuals[b] for a, b in ident.pop("naming").items()}
    pos = position_metrics(tracks, ref, body_px, px_per_cm)
    duration = float(time_s[-1] - time_s[0])
    summary = {
        "clip": name, "video": clip["video"], "reference": clip["h5"],
        "reference_proofread_by_a_person": clip["proofread"], "n_animals": clip["n"],
        "duration_s": duration, "body_length_px": body_px, "px_per_cm": px_per_cm,
        "position_against_reference": pos, "identity_against_reference": ident, "naming": naming,
        "contacts": tracks.attrs["contacts"],
        "contacts_listed": tracks.attrs["contacts_listed"],
        "found_per_animal": [float(tracks.found(a).mean()) for a in range(tracks.n_individuals)],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    RESULTS.mkdir(parents=True, exist_ok=True)
    shutil.copy(out / "summary.json", RESULTS / f"{name}.json")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", default="all", choices=["aeon", "octagon", "all"])
    ap.add_argument("--reuse", action="store_true")
    args = ap.parse_args()
    for name in (CLIPS if args.clip == "all" else [args.clip]):
        s = run_clip(name, args.reuse)
        p, i = s["position_against_reference"], s["identity_against_reference"]
        print(f"{name}: found {p['found']['rate_when_present']:.3f}, centre {p['centre_error']['mm']['median']:.1f} mm "
              f"median, p95 {p['centre_error']['percent_body_length']['p95']:.0f}% of length; identity "
              f"{i['identity_accuracy']:.3f}, name changes {i['name_changes']} (unlisted {i['unlisted_name_changes']}),"
              f" contacts {i['contacts']} (listed {i['contacts_listed']})")
        for c in i["changes"]:
            print("   change", c)


if __name__ == "__main__":
    main()
