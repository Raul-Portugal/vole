"""Several mice on other labs' real video, against a person's outline and name on every frame (DAMM).

    uv run --extra train python eval/tools/damm_real.py [--clip NAME|all] [--identity auto|off] [--reuse]

Data: the DAMM tracking sets (Kaul et al. 2024, Sci Rep; Hugging Face ``gauravkaul/DAMM_mouse_detection``,
``tracking_datasets.zip``, CC BY 4.0), unzipped to eval/data/damm/. Five short clips, each with a person's outline
and identity of every mouse on every annotated frame:

* ``homecage``: two mice in a home cage on brown bedding, one darker and one lighter than it, 49 s, 1000 x 1544.
* ``operant``: a black and a white mouse in an operant chamber seen through bars, 14.5 s annotated of 52 s.
* ``calms21``: CalMS21 resident-intruder, a black resident with a head cable and a white intruder, 65 s.
* ``infrared``: a black and a white mouse on white bedding under infrared, with a wheel and a tube, 308 x 174, 37 s.
* ``white3``: three white mice on white bedding, a phone camera from above, 5.8 s annotated of 75 s.

The floor of each arena was placed by eye on the median of 15 frames. The scale is unknown: a 9 cm mouse is
assumed from the person's outlines. The mouse's colour against the floor is set per clip ("both" where one is
darker and one lighter). Writes eval/out/damm/<clip>_<identity>/ and copies summaries to eval/results/damm/.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from vole.evaluation.identity import identity_metrics, position_metrics  # noqa: E402
from vole.tracking.classical import multi  # noqa: E402
from vole.tracking.classical.multi import track_video_multi  # noqa: E402
from vole.tracking.classical.tracker import ClassicalParams  # noqa: E402
from vole.tracking.context import TrackerContext  # noqa: E402
from vole.tracks import CLASSICAL_KEYPOINTS, FrameState, Tracks, load_tracks, save_tracks  # noqa: E402
from vole.tracks.model import IntervalLayer, Outlines  # noqa: E402
from vole.video import VideoReader  # noqa: E402

DATA = REPO / "eval" / "data" / "damm" / "tracking_datasets" / "multi_animal_tracking"
OUT = REPO / "eval" / "out" / "damm"
RESULTS = REPO / "eval" / "results" / "damm"
LENGTH_CM = 9.0

CLIPS = {
    "homecage": {"dir": "golden_mouse_home_cage_social_72", "polarity": "both",
                 "floor": [(40, 60), (960, 60), (960, 1520), (40, 1520)]},
    "operant": {"dir": "golden_mouse_operant_chamber_social_self_admin_09", "polarity": "both",
                "floor": [(95, 75), (690, 75), (690, 590), (95, 590)]},
    "calms21": {"dir": "mouse024_task1_annotator1", "polarity": "both",
                "floor": [(100, 105), (905, 105), (905, 530), (100, 530)]},
    "infrared": {"dir": "multi_ir_lighting", "polarity": "both",
                 "floor": [(4, 4), (304, 4), (304, 170), (4, 170)]},
    "white3": {"dir": "top_white_iphone_3", "polarity": "light",
               "floor": [(300, 500), (1240, 500), (1240, 985), (300, 985)]},
}


def reference(clip: dict, time_s: np.ndarray) -> tuple[Tracks, float, int]:
    """The person's outlines as Vole tracks (body centre: the outline's centroid), the mouse's typical
    length in pixels (long side of the outline's smallest box, median), and the number of mice."""
    meta = json.loads((DATA / clip["dir"] / "metadata.json").read_text())
    ids = sorted({a["tracking_id"] for e in meta["annotations"] for a in e["annotations"]})
    ref = Tracks.empty(time_s, individuals=[f"person_{i}" for i in ids], keypoints=CLASSICAL_KEYPOINTS)
    ref.state[:] = FrameState.NOT_FOUND
    lengths = []
    for e in meta["annotations"]:
        f = int(e["frame_id"])
        if f >= len(time_s):
            continue
        for a in e["annotations"]:
            pts = np.concatenate([np.asarray(s, np.float64).reshape(-1, 2) for s in a["segmentation"] if len(s) >= 6])
            m = cv2.moments(pts.astype(np.float32))
            if m["m00"] <= 0:
                continue
            k = ids.index(a["tracking_id"])
            ref.position[f, k, 0] = (m["m10"] / m["m00"], m["m01"] / m["m00"])
            ref.state[f, k] = FrameState.GOOD
            lengths.append(max(cv2.minAreaRect(pts.astype(np.float32))[1]))
    return ref, float(np.median(lengths)), len(ids)


def first_frames(tr: Tracks, last: int) -> Tracks:
    """The first ``last`` frames of ``tr``, with the contacts that begin within them."""
    cut = {k: getattr(tr, k)[:last] for k in ("time_s", "frame", "position", "confidence", "state",
                                             "frame_confidence", "area", "orientation", "length", "width")}
    layers = {}
    for k, lay in tr.layers.items():
        keep = lay.start_s <= tr.time_s[last - 1]
        layers[k] = IntervalLayer(lay.name, lay.source, lay.start_s[keep], np.minimum(lay.stop_s[keep], tr.time_s[last - 1]),
                                  [x for x, y in zip(lay.label, keep, strict=True) if y],
                                  [x for x, y in zip(lay.individual, keep, strict=True) if y])
    return dataclasses.replace(tr, **cut, outlines=Outlines.empty(last, tr.n_individuals), layers=layers,
                               signals={k: v[:last] for k, v in tr.signals.items()})


def run(name: str, identity: str, reuse: bool, tag: str = "", finder: str = "brightness", cage: bool = False) -> dict:
    clip = CLIPS[name]
    video = DATA / clip["dir"] / f"{clip['dir']}.mp4"
    with VideoReader(video) as r:
        time_s = r.index.time_s.copy()
        h, w = r.index.height, r.index.width
    ref, body_px, n = reference(clip, time_s)
    px_per_cm = body_px / LENGTH_CM
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [np.array(clip["floor"], np.int32)], 1)
    tag = tag + ("_cage" if cage else "")
    out = OUT / f"{name}_{identity}{tag}"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "tracks.nc"
    if reuse and path.exists():
        tracks = load_tracks(path)
    else:
        if n > multi.MAX_ANIMALS:
            multi.MAX_ANIMALS = n
        ctx = TrackerContext(arena_mask=mask.astype(bool), px_per_cm=px_per_cm, polarity=clip["polarity"],
                             n_animals=n, animal_length_cm=LENGTH_CM)
        options = None
        if cage:  # home-cage mode (docs/HOMECAGE.md H2): heaps, start before all are apart, cage changes
            from vole.homecage.scenes import scene_changes
            from vole.tracking.classical.multi import CageOptions

            options = CageOptions(scene_changes=tuple(c["frame"] for c in scene_changes(video, ctx)))
        tracks = track_video_multi(video, ctx, ClassicalParams(finder=finder), learned_identity=identity,
                                   cage=options)
        save_tracks(tracks, path)
    # judge only where the person named the mice
    judged = np.flatnonzero((ref.state != FrameState.NOT_FOUND).any(1))
    last = int(judged.max()) + 1
    t_cut, r_cut = first_frames(tracks, last), first_frames(ref, last)
    ident = identity_metrics(t_cut, r_cut, body_px)
    naming = {t_cut.individuals[a]: r_cut.individuals[b] for a, b in ident.pop("naming").items()}
    pos = position_metrics(t_cut, r_cut, body_px, px_per_cm)
    summary = {
        "clip": name, "video": video.name, "polarity": clip["polarity"], "identity_setting": identity,
        "n_animals": n, "judged_s": float(time_s[last - 1] - time_s[0]),
        "tracked_s": float(time_s[-1] - time_s[0]), "body_length_px": body_px,
        "position_against_person": pos, "identity_against_person": ident, "naming": naming,
        "contacts_whole_video": len(tracks.attrs["contacts"]),
        "contacts_listed_whole_video": tracks.attrs["contacts_listed"],
        "learned_identity": tracks.attrs.get("learned_identity"),
        "finder": tracks.attrs.get("finder"),
        "home_cage": tracks.attrs.get("home_cage"),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    RESULTS.mkdir(parents=True, exist_ok=True)
    shutil.copy(out / "summary.json", RESULTS / f"{name}_{identity}{tag}.json")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", default="all", choices=[*CLIPS, "all"])
    ap.add_argument("--identity", default="off")
    ap.add_argument("--reuse", action="store_true")
    ap.add_argument("--finder", default="brightness", choices=["brightness", "learned", "auto"],
                    help="how the mice are found (results without a tag are by brightness, as before P6)")
    ap.add_argument("--tag", default="", help="written to eval/out/damm/<clip>_<identity><tag>/ (experiments)")
    ap.add_argument("--cage", action="store_true", help="home-cage mode (CageOptions), written with \"_cage\"")
    args = ap.parse_args()
    for name in (CLIPS if args.clip == "all" else [args.clip]):
        s = run(name, args.identity, args.reuse, args.tag, args.finder, args.cage)
        p, i = s["position_against_person"], s["identity_against_person"]
        li = s["learned_identity"] or {}
        print(f"{name} ({s['polarity']}, {s['n_animals']} mice, {s['judged_s']:.0f} s judged): found "
              f"{p['found']['rate_when_present']:.3f}, centre p95 {p['centre_error']['percent_body_length']['p95']:.0f}% "
              f"of length, ghosts {p.get('ghosts')}; names right {i['identity_accuracy']:.3f}, name changes "
              f"{i['name_changes']} (unlisted {i['unlisted_name_changes']}), contacts {i['contacts']} "
              f"(listed {i['contacts_listed']}) | look used {li.get('used')} {li.get('mode', '')}", flush=True)
        for c in i["changes"]:
            print("   change", c)


if __name__ == "__main__":
    main()
