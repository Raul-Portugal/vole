"""CalMS21 (Sun et al. 2021; CaltechDATA s0vdx-0k302, CC BY 4.0): pairs of mice, a person's labels.

    uv run python eval/tools/calms21.py convert      # task-1 JSON -> one .npz per video (once)
    uv run python eval/tools/calms21.py check        # pair classifiers: train on the train set, judge on the test set

Data: eval/data/calms21/task1_classic_classification.zip (pose of a black resident and a white intruder from
the authors' pose network, 7 points each, 30 frames/s; one expert's frame-by-frame labels of the resident's
attack, investigation, mount, other). Train and test are split by animal, as the dataset asks.

The tracks are built from the dataset's own points (no video): the body centre is the mean of the neck and the
two hips, the heading runs from the tail base to the nose, the length is nose to tail base and the width hip to
hip; there is no outline, so outline-only features are missing (the classifiers allow that).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

DATA = Path("eval/data/calms21")
NPZ = DATA / "npz"
POINTS = ["nose", "left_ear", "right_ear", "neck", "left_hip", "right_hip", "tail_base"]
BEHAVIOURS = {"attack": 0, "investigation": 1, "mount": 2}
FPS = 30.0
MIN_SCORE = 0.2


def convert() -> None:
    NPZ.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(DATA / "task1_classic_classification.zip") as z:
        for split in ("test", "train"):
            name = f"task1_classic_classification/calms21_task1_{split}.json"
            started = time.monotonic()
            with z.open(name) as f:
                d = json.load(f)
            for _annotator, seqs in d.items():
                for seq, v in seqs.items():
                    out = NPZ / f"{split}__{Path(seq).name}.npz"
                    np.savez_compressed(out, keypoints=np.asarray(v["keypoints"], np.float32),
                                        scores=np.asarray(v["scores"], np.float32),
                                        annotations=np.asarray(v["annotations"], np.int8),
                                        vocab=json.dumps(v["metadata"].get("vocab", {})))
            n = len(list(NPZ.glob(f"{split}__*.npz")))
            print(f"{split}: {n} videos in {time.monotonic() - started:.0f} s", flush=True)
            del d


def tracks_from(npz: Path):  # noqa: ANN201 - vole.tracks.Tracks
    from vole.tracks import FrameState, Outlines, Tracks

    z = np.load(npz)
    kp = z["keypoints"]  # (T, mouse, xy, part)
    sc = z["scores"]  # (T, mouse, part)
    n = kp.shape[0]
    tr = Tracks.empty(np.arange(n) / FPS, individuals=["resident", "intruder"],
                      keypoints=["body_centre", *POINTS])
    pos = np.transpose(kp, (0, 1, 3, 2))  # (T, mouse, part, xy)
    pos = np.where((sc >= MIN_SCORE)[..., None], pos, np.nan)
    tr.position[:, :, 1:] = pos
    tr.confidence[:, :, 1:] = sc
    centre = np.nanmean(pos[:, :, [3, 4, 5]], axis=2)
    tr.position[:, :, 0] = centre
    tr.confidence[:, :, 0] = sc[:, :, [3, 4, 5]].mean(axis=2)
    nose, tail = pos[:, :, 0], pos[:, :, 6]
    tr.orientation[:] = np.arctan2(nose[..., 1] - tail[..., 1], nose[..., 0] - tail[..., 0])
    tr.length[:] = np.linalg.norm(nose - tail, axis=-1)
    tr.width[:] = np.linalg.norm(pos[:, :, 4] - pos[:, :, 5], axis=-1)
    found = np.isfinite(centre).all(axis=-1)
    tr.state[:] = np.where(found, FrameState.GOOD, FrameState.NOT_FOUND)
    tr.outlines = Outlines.from_polygons([[None, None] for _ in range(n)])
    tr.attrs["video"] = {"width": 1024, "height": 570, "n_frames": n}
    return tr, z["annotations"]


def check() -> None:
    from vole.behaviour.bouts import bouts_from_flags, flags_from_bouts, match_bouts, moment_kappa
    from vole.behaviour.classify import (
        RATE_HZ,
        Example,
        TrainSettings,
        columns_for,
        smooth_flags,
        train,
    )
    from vole.behaviour.features import frame_features, windowed

    def load(split: str) -> list[tuple[str, object, np.ndarray]]:
        out = []
        for p in sorted(NPZ.glob(f"{split}__*.npz")):
            tr, ann = tracks_from(p)
            out.append((p.stem, windowed(frame_features(tr, 0)), ann))
        print(f"  {split}: {len(out)} videos, {sum(len(a) for *_, a in out)} frames", flush=True)
        return out

    train_set, test_set = load("train"), load("test")
    result: dict = {"columns": None, "behaviours": {}}
    settings = TrainSettings()
    for b, code in BEHAVIOURS.items():
        started = time.monotonic()
        exs = []
        for name, ft, ann in train_set:
            lab = np.zeros(len(ft.time_s), bool)
            lab[: len(ann)] = ann[: len(ft.time_s)] == code
            exs.append(Example(ft, lab, np.ones(len(lab), bool), name))
        clf = train(exs, b, settings)
        result["columns"] = len(columns_for(exs[0].features, True))
        tp = fp = fn = 0
        kappas, bouts = [], {"reference": 0, "detected": 0, "matched": 0}
        for _name, ft, ann in test_set:
            truth = np.zeros(len(ft.time_s), bool)
            truth[: len(ann)] = ann[: len(ft.time_s)] == code
            det = smooth_flags(ft.time_s, clf.probability(ft), ft.known, clf.smoothing)
            tp += int((det & truth).sum())
            fp += int((det & ~truth).sum())
            fn += int((~det & truth).sum())
            kappas.append(moment_kappa(truth, det))
            m = match_bouts(bouts_from_flags(ft.time_s, truth, 0, 0, 1 / RATE_HZ),
                            bouts_from_flags(ft.time_s, det, 0, 0, 1 / RATE_HZ))
            for k in bouts:
                bouts[k] += m[k]
        precision = tp / (tp + fp) if tp + fp else float("nan")
        recall = tp / (tp + fn) if tp + fn else float("nan")
        f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else float("nan")
        result["behaviours"][b] = {
            "frame_f1": round(f1, 3), "precision": round(precision, 3), "recall": round(recall, 3),
            "mean_kappa_per_video": round(float(np.nanmean(kappas)), 3),
            "bouts": bouts, "bout_f1": round(2 * bouts["matched"] / max(bouts["reference"] + bouts["detected"], 1), 3),
            "held_out_train_kappa": round(clf.card["held_out"]["mean_kappa"], 3),
            "smoothing": clf.smoothing.__dict__, "minutes": round((time.monotonic() - started) / 60, 1)}
        print(f"  {b}: {result['behaviours'][b]}", flush=True)
        _ = flags_from_bouts
    result["macro_frame_f1"] = round(float(np.mean([v["frame_f1"] for v in result["behaviours"].values()])), 3)
    out = Path("eval/results/calms21")
    out.mkdir(parents=True, exist_ok=True)
    (out / "task1_pairs.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print("macro F1", result["macro_frame_f1"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("convert", "check"))
    args = ap.parse_args()
    convert() if args.command == "convert" else check()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
