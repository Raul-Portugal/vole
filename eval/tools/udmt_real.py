"""Three look-alike black mice in one arena for 7 minutes (UDMT data), names checked against a person's.

    uv run --extra train python eval/tools/udmt_real.py [--clip mice3|mice5] [--identity auto|off] [--reuse]

Data (CC BY 4.0, credit the authors): the UDMT videos (Zenodo 14580256) and their manual annotations
(Zenodo 20355567), from the paper on unsupervised multi-animal tracking (UDMT). ``mice_3_652x636_67Hz_6min57s.mp4``
has three unmarked black mice on bedding in a round arena, 67 frames a second; a person drew a box round
each mouse, with its identity, on one frame in 300 (every 4.5 s; 94 frames). Files in eval/data/udmt/.

The person's boxes say which mouse is which every 4.5 s, so a change of name that lasts across one of those
frames shows; one that is undone within 4.5 s does not. For each mouse Vole names, the person's identity at
each annotated frame is the box nearest its body centre (within 0.6 body lengths), except on frames within
0.3 s of a contact of that mouse (the boxes overlap there and the nearest box is a guess). Reported: the share of
annotated frames where every name is on the mouse it had at the start of the most-agreeing naming, the name
changes between annotated frames, and whether a contact listed for review lies between them.

``--clip mice5`` is the same set-up with five mice (``mice_5_652x636_66Hz_8min4s.mp4``, 8 min, 107 annotated frames):
nothing in the tracker was set looking at it, so it is the held-out check of rules set on the three mice. Vole
follows at most four animals; for this check only the limit is raised to five here (the application keeps four).
The mice are the same size on the same rig (84 px; the Check step's estimate, 108 px, takes touching mice as one).

Writes eval/out/udmt/<identity>/ (mice5: <mice5_identity>/; tracks, summary.json); copies the summary to
eval/results/udmt/.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from vole.tracking.classical import multi  # noqa: E402
from vole.tracking.classical.multi import track_video_multi  # noqa: E402
from vole.tracking.context import TrackerContext  # noqa: E402
from vole.tracks import load_tracks, save_tracks  # noqa: E402
from vole.video import VideoReader  # noqa: E402

DATA = REPO / "eval" / "data" / "udmt"
VIDEO = DATA / "mice_3_652x636_67Hz_6min57s.mp4"
GT = DATA / "ann" / "Annotation" / "3-bbnc-mice-gt-7min" / "gt" / "gt.txt"
CLIPS = {  # name: (video, annotations, animals)
    "mice3": (VIDEO, GT, 3),
    "mice5": (DATA / "mice_5_652x636_66Hz_8min4s.mp4", DATA / "ann" / "Annotation" / "5-bbnc-mice-gt-7min" / "gt" / "gt.txt", 5),
}
EVERY = 300  # annotated frame k (1-based) is video frame (k - 1) * EVERY
BOX = 65
BODY_PX = 84.0  # nose to tail base: the length the Check step estimates from the outline area (median of 18 frames)
LENGTH_CM = 9.0  # assumed: no scale is given
NEAR_S = 0.3  # an annotated frame this close to a contact of a mouse is not used for it (boxes overlap)


def ground_truth(gt_path: Path = GT) -> dict[int, dict[int, tuple[float, float]]]:
    out: dict[int, dict[int, tuple[float, float]]] = {}
    for line in gt_path.read_text().splitlines():
        a = line.split(",")
        f = (int(a[0]) - 1) * EVERY
        out.setdefault(f, {})[int(a[1])] = (float(a[2]) + float(a[4]) / 2, float(a[3]) + float(a[5]) / 2)
    return out


def arena_mask(reader: VideoReader) -> np.ndarray:
    """The bright round floor: the largest bright region of the median of 30 frames, filled."""
    n = reader.index.n_frames
    pics = [reader.read(int(k)) for k in np.linspace(0, n - 1, 30)]
    med = np.median(np.stack(pics), axis=0).astype(np.uint8)
    blur = cv2.GaussianBlur(med, (0, 0), 5)
    _, b = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k, lab, stats, _ = cv2.connectedComponentsWithStats(b)
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    ys, xs = np.nonzero(lab == big)
    (cx, cy), r = cv2.minEnclosingCircle(np.c_[xs, ys].astype(np.float32))
    mask = np.zeros(med.shape, np.uint8)
    cv2.circle(mask, (int(cx), int(cy)), int(r + 0.3 * BODY_PX), 1, -1)
    return mask.astype(bool)


def judge(tracks, gt: dict[int, dict[int, tuple[float, float]]]) -> dict:  # noqa: ANN001
    n = tracks.n_individuals
    frames = sorted(gt)
    ids = sorted({i for f in frames for i in gt[f]})
    who = np.full((len(frames), n), -1)  # person's identity of each named mouse at each annotated frame
    for r, f in enumerate(frames):
        if f >= tracks.n_frames:
            continue
        pos = tracks.position[f, :, 0]
        boxes = np.array([gt[f][i] for i in ids])
        d = np.hypot(*(pos[:, None, :] - boxes[None]).transpose(2, 0, 1))
        d = np.where(np.isfinite(d), d, 1e9)
        rows, cols = linear_sum_assignment(d)
        t = tracks.time_s[f]
        touching = {k for c in tracks.attrs["contacts"] if c["start_s"] - NEAR_S <= t <= c["stop_s"] + NEAR_S
                    for k in c["animals"]}
        for a, b in zip(rows, cols, strict=True):
            if d[a, b] <= 0.6 * BODY_PX and a not in touching:
                who[r, a] = ids[b]
    counts = np.array([[np.sum(who[:, a] == i) for i in ids] for a in range(n)])
    rows, cols = linear_sum_assignment(-counts)
    naming = {int(a): ids[b] for a, b in zip(rows, cols, strict=True)}
    seen = who >= 0
    right = np.stack([who[:, a] == naming[a] for a in range(n)], 1)
    contacts = tracks.attrs["contacts"]
    changes = []
    for a in range(n):
        idx = np.flatnonzero(seen[:, a])
        for r0, r1 in zip(idx[:-1], idx[1:], strict=True):
            if who[r0, a] != who[r1, a]:
                t0, t1 = tracks.time_s[frames[r0]], tracks.time_s[frames[r1]]
                between = [c for c in contacts if a in c["animals"] and c["stop_s"] >= t0 and c["start_s"] <= t1]
                changes.append({"name": tracks.individuals[a], "from_s": float(t0), "to_s": float(t1),
                                "contacts_between": len(between),
                                "listed": any(c["listed"] for c in between),
                                "decided_by": [c["decided_by"] for c in between]})
    # each contact that is the only one of its mice between two annotated frames where they were all seen:
    # did the names stay on the same mice across it?
    per_contact = []
    for c in contacts:
        who_c = list(c["animals"])
        r0 = [r for r in range(len(frames)) if tracks.time_s[frames[r]] < c["start_s"] and all(seen[r, k] for k in who_c)]
        r1 = [r for r in range(len(frames)) if tracks.time_s[frames[r]] > c["stop_s"] and all(seen[r, k] for k in who_c)]
        if not r0 or not r1:
            continue
        t0, t1 = tracks.time_s[frames[r0[-1]]], tracks.time_s[frames[r1[0]]]
        others = [d for d in contacts if d is not c and set(d["animals"]) & set(who_c)
                  and d["stop_s"] >= t0 and d["start_s"] <= t1]
        if others:
            continue
        kept = all(who[r0[-1], k] == who[r1[0], k] for k in who_c)
        per_contact.append({"start_s": c["start_s"], "decided_by": c["decided_by"] or "listed",
                            "listed": c["listed"], "right": bool(kept), "kind": c["kind"]})
    by = {}
    for p in per_contact:
        b = by.setdefault(p["decided_by"], {"right": 0, "wrong": 0})
        b["right" if p["right"] else "wrong"] += 1
    # what the learned look gave each stretch (whether or not it was allowed to decide), against the person
    look = None
    rows_l = (tracks.attrs.get("learned_identity") or {}).get("fragment_groups")
    if rows_l:
        pairs = []
        for a, s0, s1, g, sure, _size in rows_l:
            for r, f in enumerate(frames):
                if s0 <= tracks.time_s[f] <= s1 and seen[r, int(a)] and g >= 0:
                    pairs.append((int(g), int(who[r, int(a)]), float(sure)))
        if pairs:
            gs = sorted({p[0] for p in pairs})
            cnt = np.array([[sum(1 for p in pairs if p[0] == g and p[1] == i) for i in ids] for g in gs])
            gr, ic = linear_sum_assignment(-cnt)
            m = {gs[x]: ids[y] for x, y in zip(gr, ic, strict=True)}
            ok = [m.get(g) == i for g, i, _ in pairs]
            sure_ok = [m.get(g) == i for g, i, s in pairs if s >= 0.99]
            look = {"frames_judged": len(pairs), "share_right": float(np.mean(ok)),
                    "sure_frames": len(sure_ok), "sure_share_right": float(np.mean(sure_ok)) if sure_ok else None}
    return {
        "learned_look_against_person": look,
        "per_contact_judged": by,
        "annotated_frames": len(frames),
        "share_right": float(right[seen].mean()),
        "frames_all_right": int(np.sum(np.all(right | ~seen, 1))),
        "name_changes": len(changes),
        "unlisted_name_changes": sum(not c["listed"] for c in changes),
        "changes": changes,
        "naming": {tracks.individuals[a]: i for a, i in naming.items()},
        "found_at_annotated": float(seen.mean()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", default="mice3", choices=sorted(CLIPS))
    ap.add_argument("--identity", default="auto")
    ap.add_argument("--reuse", action="store_true")
    ap.add_argument("--tag", default="", help="written to eval/out/udmt/<identity><tag>/ (experiments)")
    args = ap.parse_args()
    video, gt_path, n_animals = CLIPS[args.clip]
    prefix = "" if args.clip == "mice3" else f"{args.clip}_"
    out = REPO / "eval" / "out" / "udmt" / f"{prefix}{args.identity}{args.tag}"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "tracks.nc"
    if args.reuse and path.exists():
        tracks = load_tracks(path)
    else:
        if n_animals > multi.MAX_ANIMALS:  # this check only; see the module text
            multi.MAX_ANIMALS = n_animals
        with VideoReader(video) as r:
            mask = arena_mask(r)
        ctx = TrackerContext(arena_mask=mask, px_per_cm=BODY_PX / LENGTH_CM, polarity="dark", n_animals=n_animals,
                             animal_length_cm=LENGTH_CM)
        tracks = track_video_multi(video, ctx, learned_identity=args.identity)
        save_tracks(tracks, path)
    res = judge(tracks, ground_truth(gt_path))
    contacts = tracks.attrs["contacts"]
    summary = {
        "video": video.name, "identity_setting": args.identity,
        "duration_s": float(tracks.time_s[-1] - tracks.time_s[0]),
        "found_per_animal": [float(tracks.found(a).mean()) for a in range(tracks.n_individuals)],
        "contacts": len(contacts), "contacts_listed": int(sum(c["listed"] for c in contacts)),
        "decided_by": {k: sum(c["decided_by"] == k for c in contacts)
                       for k in sorted({c["decided_by"] for c in contacts})},
        "learned_identity": tracks.attrs.get("learned_identity"),
        "against_person": res,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    dest = REPO / "eval" / "results" / "udmt"
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copy(out / "summary.json", dest / f"mice_{n_animals}_{args.identity}{args.tag}.json")
    p = res
    print(f"identity={args.identity}: contacts {summary['contacts']}, listed {summary['contacts_listed']} "
          f"{summary['decided_by']}; found {summary['found_per_animal']}; against the person: right "
          f"{p['share_right']:.3f} of names, all right on {p['frames_all_right']}/{p['annotated_frames']} frames, "
          f"name changes {p['name_changes']} (unlisted {p['unlisted_name_changes']}); per contact {p['per_contact_judged']}")
    print(json.dumps(summary["learned_identity"], default=float))


if __name__ == "__main__":
    main()
