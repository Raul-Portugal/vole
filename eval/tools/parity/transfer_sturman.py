"""D-bar 5 (docs/PARITY.md sections 3 and 12): does a learned movement description let a classifier move from the
open field to the plus maze with few labels there?

    uv run python eval/tools/parity/transfer_sturman.py --model eval/out/parity/models/NAME.onnx [--parts lovo,transfer]

Sturman et al. (2020): 20 open-field and 5 plus-maze videos, three raters (labels GPL-3.0, evaluation only). Points:
the lab's own DeepLabCut points (the skeleton the movement model learned on; Sturman's recordings were left out of
its training). Features, each set trained the same way (``vole.behaviour.classify``):

* ``hand``: Vole's hand-made features from those points (pose tier, windowed), without the apparatus features
  (wall distance, nose beyond the floor), which cannot carry over, and the outline's (area,
  elongation), which points do not give;
* ``hand+learned``: the same plus the learned description at each moment;
* ``learned``: the learned description and the body's speed only.

``lovo``: open field, each video left out (no worse with the description?). ``transfer``: rearing and grooming
trained on all 20 open-field videos plus k = 0, 5, 10, 20 bouts labelled on the other plus-maze videos (each bout
with 3 s around it as its labelled stretch), judged on each plus-maze video in turn against the raters' majority,
beside the raters' own agreement. Writes ``eval/results/parity/transfer_sturman.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from dataclasses import replace
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "eval" / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import behaviour_classify_sturman as bcs  # noqa: E402
from behaviour_rules_eval import _with_stretch  # noqa: E402
from behaviour_sturman import agreement_table, load_labels  # noqa: E402
from sturman_dlc import DLC, arena_for, best_shift, read_dlc  # noqa: E402

from vole.behaviour.bouts import bouts_from_flags, flags_from_bouts, moment_kappa  # noqa: E402
from vole.behaviour.classify import (  # noqa: E402
    RATE_HZ,
    Example,
    TrainSettings,
    choose_smoothing,
    fit_trees,
    smooth_flags,
)
from vole.behaviour.embedding import MotionModel, learned_features  # noqa: E402
from vole.behaviour.features import FeatureTable, frame_features, windowed  # noqa: E402
from vole.tracks import FrameState, Tracks, load_tracks  # noqa: E402

NAMES = {"nose": "nose", "headcentre": "head_midpoint", "neck": "neck", "earl": "left_ear", "earr": "right_ear",
         "bodycentre": "mouse_center", "bcl": "left_midside", "bcr": "right_midside", "hipl": "left_hip",
         "hipr": "right_hip", "tailbase": "tail_base"}
SETUP = ("wall_distance", "nose_beyond_floor")
NO_OUTLINE = ("area", "area_change", "eccentricity")  # tracks from points have no outline


def dlc_tracks(test: str, vid: str) -> tuple[Tracks, object]:
    """The lab's DeepLabCut points as Vole tracks on Vole's frame times; and the arena from their corner points."""
    dlc = read_dlc(DLC / test.upper() / f"{vid}.csv")
    vt = load_tracks(REPO / "eval" / "out" / f"sturman_{test}_b1" / f"{vid}.vole-tracks.nc")
    shift, _ = best_shift(vt, dlc)
    rows = np.clip(vt.frame - shift, 0, len(dlc["bodycentre"]) - 1)
    tr = Tracks.empty(vt.time_s, frame=vt.frame, keypoints=["body_centre", *NAMES.values()])
    for theirs, ours in NAMES.items():
        a = dlc[theirs][rows]
        k = tr.keypoint_index(ours)
        tr.position[:, 0, k] = np.where((a[:, 2] >= 0.5)[:, None], a[:, :2], np.nan)
        tr.confidence[:, 0, k] = a[:, 2]
    c = tr.point("mouse_center")
    tr.position[:, 0, 0] = c
    nose, tail = tr.point("nose"), tr.point("tail_base")
    tr.orientation[:, 0] = np.arctan2(nose[:, 1] - tail[:, 1], nose[:, 0] - tail[:, 0])
    tr.length[:, 0] = np.linalg.norm(nose - tail, axis=1)
    tr.width[:, 0] = np.linalg.norm(tr.point("left_midside") - tr.point("right_midside"), axis=1)
    found = np.isfinite(c).all(1)
    tr.state[:, 0] = np.where(found, FrameState.GOOD, FrameState.NOT_FOUND)
    tr.attrs = dict(vt.attrs)
    return tr, arena_for(test, dlc)


def with_learned(ft: FeatureTable, emb: np.ndarray | None, keep: list[str] | None = None) -> FeatureTable:
    names = list(ft.names) if keep is None else [n for n in ft.names if n in keep]
    vals = ft.values[:, [ft.names.index(n) for n in names]]
    if emb is not None:
        names += [f"learned_{j}" for j in range(emb.shape[1])]
        vals = np.concatenate([vals, emb.astype(np.float32)], 1)
    return replace(ft, names=names, values=vals, units={n: ft.units.get(n, "") for n in names})


def load(test: str, model: MotionModel) -> tuple[dict, dict[str, dict[str, FeatureTable]]]:
    labels = bcs._with_rearing(_with_stretch(load_labels(test)))
    out: dict[str, dict[str, FeatureTable]] = {"hand": {}, "hand+learned": {}, "learned": {}}
    for vid in sorted(labels, key=lambda v: int(v.split("_")[1])):
        tr, arena = dlc_tracks(test, vid)
        ft = windowed(frame_features(tr, 0, arena))
        hand = [n for n in ft.names if n.split("@")[0].split(":")[0] not in SETUP + NO_OUTLINE]
        emb = learned_features(model, tr, 0, ft.time_s)
        out["hand"][vid] = with_learned(ft, None, hand)
        out["hand+learned"][vid] = with_learned(ft, emb, hand)
        out["learned"][vid] = with_learned(ft, emb, [n for n in hand if n.startswith("speed@")])
        print(f"  {test} {vid}", flush=True)
    return labels, out


def _probs(model, ft: FeatureTable, cols: list[str]) -> np.ndarray:  # noqa: ANN001
    from vole.behaviour.classify import _matrix

    p = np.full(len(ft.time_s), np.nan)
    p[ft.known] = model.proba(_matrix(ft, cols)[ft.known])
    return p


def lovo(labels: dict, feats: dict[str, FeatureTable], settings: TrainSettings) -> dict:
    out = {}
    vids = list(feats)
    cols = list(next(iter(feats.values())).names)
    for b in ("Supported", "Unsupported", "Grooming"):
        exs = [bcs.example(feats[v], labels[v], b, v) for v in vids]
        probs = [_probs(fit_trees([e for j, e in enumerate(exs) if j != k], cols, settings), exs[k].features, cols)
                 for k in range(len(vids))]
        detected = {}
        for k, v in enumerate(vids):
            s, _ = choose_smoothing([p for j, p in enumerate(probs) if j != k], [e for j, e in enumerate(exs) if j != k])
            flags = smooth_flags(exs[k].features.time_s, probs[k], exs[k].features.known, s)
            detected[v] = {b: bouts_from_flags(exs[k].features.time_s, flags, 0, 0, 1 / RATE_HZ)}
        t = agreement_table("oft", detected, labels)[b]
        out[b] = {"kappa_software": t["kappa_software"]["mean"], "kappa_people": t["kappa_people"]["mean"]}
        print(f"    lovo {b}: {out[b]}", flush=True)
    return out


def bout_examples(ft: FeatureTable, lab: dict, b: str, n: int, rng: np.random.Generator, name: str) -> Example | None:
    """An example labelled only around ``n`` of the raters' majority bouts (3 s either side)."""
    votes = sum(flags_from_bouts(ft.time_s, r.get(b, [])).astype(int) for r in lab["raters"].values()) >= 2
    bouts = bouts_from_flags(ft.time_s, votes, 0, 0, 1 / RATE_HZ)
    if not bouts or n <= 0:
        return None
    pick = [bouts[i] for i in rng.permutation(len(bouts))[:n]]
    labelled = np.zeros(len(ft.time_s), bool)
    for a, c in pick:
        labelled |= (ft.time_s >= a - 3.0) & (ft.time_s < c + 3.0)
    return Example(ft, votes, labelled, name)


def transfer(data: dict, way: str, settings: TrainSettings, ks: tuple[int, ...] = (0, 5, 10, 20)) -> dict:
    labels_o, feats_o = data["oft"][0], data["oft"][1][way]
    labels_e, feats_e = data["epm"][0], data["epm"][1][way]
    cols = list(next(iter(feats_o.values())).names)
    out = {}
    for b in ("Rearing", "Grooming"):
        base = [bcs.example(feats_o[v], labels_o[v], b, v) for v in feats_o]
        # smoothing chosen on the open field's own held-out probabilities (5 folds)
        probs = []
        for f in range(5):
            m = fit_trees([e for j, e in enumerate(base) if j % 5 != f], cols, settings)
            probs += [(j, _probs(m, e.features, cols)) for j, e in enumerate(base) if j % 5 == f]
        s, _ = choose_smoothing([p for _, p in sorted(probs, key=lambda x: x[0])], base)
        res = {}
        for k in ks:
            kappas = []
            for test_vid in feats_e:
                rng = np.random.default_rng(zlib.crc32(f"{b} {k} {test_vid}".encode()))
                others = [v for v in feats_e if v != test_vid]
                extra, left = [], k
                for i, v in enumerate(others):  # k bouts spread over the other plus-maze videos
                    take = left // (len(others) - i)
                    e = bout_examples(feats_e[v], labels_e[v], b, take, rng, v)
                    if e is not None:
                        extra.append(e)
                        left -= take
                m = fit_trees(base + extra, cols, settings)
                ft = feats_e[test_vid]
                flags = smooth_flags(ft.time_s, _probs(m, ft, cols), ft.known, s)
                t0, t1 = labels_e[test_vid]["span"]
                grid = np.arange(t0, t1, 1 / 30)
                det = flags_from_bouts(grid, bouts_from_flags(ft.time_s, flags, 0, 0, 1 / RATE_HZ))
                maj = sum(flags_from_bouts(grid, r.get(b, [])).astype(int)
                          for r in labels_e[test_vid]["raters"].values()) >= 2
                kappas.append(moment_kappa(det, maj))
            res[k] = round(float(np.mean(kappas)), 3)
        people = agreement_table("epm", {v: {b: []} for v in feats_e}, labels_e)[b]["kappa_people"]["mean"]
        out[b] = {"kappa_vs_majority_by_bouts": res, "people_kappa_pairwise": people}
        print(f"    transfer {way} {b}: {res} (people {people})", flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--parts", default="lovo,transfer")
    ap.add_argument("--ways", default="hand,hand+learned,learned")
    a = ap.parse_args()
    model = MotionModel.load(a.model)
    t0 = time.monotonic()
    data = {t: load(t, model) for t in ("oft", "epm")}
    settings = TrainSettings()
    result: dict = {"model": a.model, "card": {k: model.card.get(k) for k in ("dim", "trained")}}
    for way in a.ways.split(","):
        r = {}
        if "lovo" in a.parts:
            r["lovo_oft"] = lovo(data["oft"][0], data["oft"][1][way], settings)
        if "transfer" in a.parts:
            r["transfer_oft_to_epm"] = transfer(data, way, settings)
        result[way] = r
        dest = REPO / "eval" / "results" / "parity" / "transfer_sturman.json"
        dest.write_text(json.dumps(result, indent=1, default=float), encoding="utf-8")
    print(f"done in {(time.monotonic() - t0) / 60:.0f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
