"""Blind check of tail-suspension immobility on the owner's videos.

    uv run python eval/tools/blind_immobility.py make   # strips for the labellers + a hidden key
    uv run python eval/tools/blind_immobility.py score  # agreement, and the threshold chosen fairly

``make`` picks, for each mouse, ``--per-mouse`` moments at random within its 6-minute window and
shows each as a strip of 8 pictures of its compartment, half a second apart (4 s), without any
tracking drawn. Strips of one video are shuffled together over sheets, numbered at random. The
key (which video, mouse and moment) goes to a separate folder the labeller must not see.

A labeller writes ``labels_<video stem>.json``: ``{"strip number": "I" | "M" | "?"}`` into the
output folder: I = immobile for most of the 4 s (hanging still, or swinging without moving its
body), M = moving for at least about half of it (struggling, twisting, curling up, paws or
limbs moving), ? = cannot tell.

``score`` compares each label with the share of the same 4 s the software calls immobile (a
strip is immobile when that share is at least one half) under a range of thresholds. The
threshold is chosen on two videos and tested on the third, in turn, so the agreement reported
is never measured on the strips it was chosen on.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from tst_real import VIDEOS, animals, owner_compartments  # noqa: E402

from vole.measures import immobility, tail_suspension  # noqa: E402
from vole.tracking.compartments import compartment_names  # noqa: E402
from vole.tracks import load_tracks  # noqa: E402
from vole.video import VideoReader  # noqa: E402

CLIP_S = 4.0
STEP_S = 0.5
PER_SHEET = 4
SCALE = 0.5
THRESHOLDS = [0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0]


def _window(tracks, i: int) -> tuple[float, float] | None:  # noqa: ANN001
    start = tracks.attrs["trial_starts_s"][i]
    if start is None:
        return None
    return start, min(start + 360.0, float(tracks.time_s[-1]))


def make(tracks_dir: Path, out: Path, per_mouse: int, seed: int) -> None:
    rng = random.Random(seed)
    (out / "sheets").mkdir(parents=True, exist_ok=True)
    (out / "key").mkdir(parents=True, exist_ok=True)
    key: dict[str, dict] = {}
    number = rng.sample(range(100, 1000), 900)
    n_used = 0
    for video in VIDEOS:
        tracks = load_tracks(tracks_dir / f"{video.stem}_tracks.h5")
        arena = owner_compartments(video)
        names = animals(video)
        clips = []
        for i, comp in enumerate(compartment_names(arena)):
            w = _window(tracks, i)
            if w is None:
                continue
            for t0 in sorted(rng.uniform(w[0], w[1] - CLIP_S) for _ in range(per_mouse)):
                clips.append((i, comp, t0))
        rng.shuffle(clips)
        strips = []
        with VideoReader(video) as reader:
            for i, comp, t0 in clips:
                poly = arena.zones[comp]
                x0, y0 = poly.min(axis=0).astype(int)
                x1, y1 = poly.max(axis=0).astype(int)
                tiles = []
                for k in range(int(CLIP_S / STEP_S)):
                    _, img = reader.read_at_time(t0 + k * STEP_S, fmt="bgr")
                    tile = cv2.resize(img[y0:y1, x0:x1], None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
                    tiles.append(cv2.copyMakeBorder(tile, 0, 0, 0, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
                strip = np.hstack(tiles)
                sid = str(number[n_used])
                n_used += 1
                head = np.full((28, strip.shape[1], 3), 255, np.uint8)
                cv2.putText(head, f"Strip {sid}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
                strips.append(np.vstack([head, strip]))
                key[sid] = {"video": video.stem, "mouse": names[i], "individual": i, "t0": round(t0, 3)}
        tag = video.stem.split("_")[1]
        for s in range(0, len(strips), PER_SHEET):
            sheet = np.vstack([np.vstack([st, np.full((10, st.shape[1], 3), 255, np.uint8)])
                               for st in strips[s:s + PER_SHEET]])
            cv2.imwrite(str(out / "sheets" / f"{tag}_sheet_{s // PER_SHEET + 1:02d}.jpg"), sheet,
                        [cv2.IMWRITE_JPEG_QUALITY, 88])
    (out / "key" / "key.json").write_text(json.dumps(key, indent=1))
    print(f"{len(key)} strips written to {out / 'sheets'}")


SIGNALS = ("changed_share", "shape_change", "changed_share_30", "flow_res", "flow_residual")  # flow_res: tst_features.py flow-owner
SIGNAL_THRESHOLDS = {"flow_res": [0.06, 0.08, 0.09, 0.1, 0.11, 0.12, 0.13, 0.14, 0.16, 0.18, 0.2, 0.25],
                     "flow_residual": [0.16, 0.2, 0.22, 0.24, 0.26, 0.28, 0.3, 0.32, 0.35, 0.4, 0.45, 0.5]}


def _immobile_share(imm, time_s: np.ndarray, t0: float) -> float:  # noqa: ANN001
    inside = (time_s >= t0) & (time_s < t0 + CLIP_S)
    return float(imm.immobile[inside].mean()) if inside.any() else float("nan")


def _kappa(a: list[bool], b: list[bool]) -> float:
    a, b = np.array(a), np.array(b)
    po = float((a == b).mean())
    pe = float(a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()))
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def score(tracks_dir: Path, out: Path) -> None:
    key = json.loads((out / "key" / "key.json").read_text())
    base = tail_suspension().immobility_rule
    tracks = {v.stem: load_tracks(tracks_dir / f"{v.stem}_tracks.h5") for v in VIDEOS}
    labelled: dict[str, list[tuple[str, bool]]] = {}  # video -> (strip, person says immobile)
    for v in VIDEOS:
        path = out / f"labels_{v.stem}.json"
        if not path.exists():
            continue
        labels = {k: str(x).upper() for k, x in json.loads(path.read_text()).items()}
        labelled[v.stem] = [(sid, labels[sid] == "I") for sid in key
                            if key[sid]["video"] == v.stem and labels.get(sid) in ("I", "M")]
    software: dict[tuple[str, float], dict[str, bool]] = {}
    for sig in [s for s in SIGNALS if all(s in t.signals for t in tracks.values())]:
        for th in SIGNAL_THRESHOLDS.get(sig, THRESHOLDS):
            rule = replace(base, threshold=th, signal=sig)
            imm = {(v, i): immobility(tracks[v], rule, i) for v in labelled for i in range(4)}
            software[(sig, th)] = {
                sid: _immobile_share(imm[(v, key[sid]["individual"])], tracks[v].time_s, key[sid]["t0"]) >= 0.5
                for v in labelled for sid, _ in labelled[v]}

    def agreement(videos: list[str], choice: tuple[str, float]) -> tuple[float, float, int]:
        pairs = [(lab, software[choice][sid]) for v in videos for sid, lab in labelled[v]]
        if not pairs:
            return float("nan"), float("nan"), 0
        hand, soft = zip(*pairs, strict=True)
        return float(np.mean(np.array(hand) == np.array(soft))), _kappa(list(hand), list(soft)), len(pairs)

    videos = list(labelled)
    report: dict = {"labelled": {v: len(labelled[v]) for v in videos},
                    "immobile_by_hand": {v: sum(x for _, x in labelled[v]) for v in videos},
                    "by_rule": {f"{sig} {th}": dict(zip(("agreement", "kappa", "n"), agreement(videos, (sig, th)),
                                                        strict=True)) for sig, th in software},
                    "held_out": {}}
    for sig in (*sorted({c[0] for c in software}, key=SIGNALS.index), None):  # each signal alone, then the better of the two chosen on the others
        name = sig or "signal and threshold chosen on the others"
        report["held_out"][name] = {}
        for test in videos:
            train = [v for v in videos if v != test]
            if not train:
                continue
            options = [c for c in software if sig is None or c[0] == sig]
            best = max(options, key=lambda c: (agreement(train, c)[0], -abs(c[1] - base.threshold)))
            acc, kappa, n = agreement([test], best)
            report["held_out"][name][test] = {"chosen": f"{best[0]} {best[1]}", "agreement": acc, "kappa": kappa, "n": n}
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["make", "score"])
    ap.add_argument("--tracks", default="eval/out/tst")
    ap.add_argument("--out", default="eval/out/tst_blind")
    ap.add_argument("--per-mouse", type=int, default=15)
    ap.add_argument("--seed", type=int, default=20261115)
    args = ap.parse_args()
    if args.step == "make":
        make(Path(args.tracks), Path(args.out), args.per_mouse, args.seed)
    else:
        score(Path(args.tracks), Path(args.out))


if __name__ == "__main__":
    main()
