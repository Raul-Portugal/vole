"""Fine-tune SuperAnimal-TopViewMouse on a DeepLabCut project's labels, then predict held-out images.

Evaluation only; run with the DeepLabCut environment, not Vole's:

    eval/envs/dlc/Scripts/python.exe eval/tools/parity/sa_finetune.py \
        --project eval/data/dlc-openfield/openfield-Pranav-2018-08-20 \
        --train-groups m1s1,m1s2 --test-groups m4s1,m8s1 [--max-train-frames 50 --seed 0] \
        --epochs 50 --work eval/out/parity/ft_run --out eval/out/parity/ft_run.json \
        [--init superanimal|superanimal-backbone|imagenet] [--model hrnet_w32] \
        [--map snout:nose,tailbase:tail_base,...] [--memory-replay] [--boxes BOXES.json]

--init superanimal   DeepLabCut's documented SuperAnimal fine-tuning: a conversion table from
                     the project's bodyparts to SuperAnimal's, weights of backbone and head
                     (``build_weight_init(with_decoder=True)``); with --memory-replay the model
                     keeps predicting all 27 SuperAnimal points (pseudo-labels on the frames).
                     If a project bodypart has no SuperAnimal match, falls back to
                     superanimal-backbone (said in the output).
--init superanimal-backbone   SuperAnimal backbone, new head (``with_decoder=False``).
--init imagenet      the same top-down architecture from ImageNet weights (the paper's baseline).

Only the pose model is trained. Held-out images are cropped with SuperAnimal's own detector
(zero-shot, the same for every --init) or with the boxes given by --boxes
({abs_image_path: [[x1, y1, x2, y2], ...]}). The source project is never modified: it is
copied into --work. OUT.json has sa_images.py's format with the project's bodypart names.
SuperAnimal models are used here for academic, non-commercial comparison only.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sa_images import SUPER_ANIMAL, run_superanimal  # noqa: E402

# Common project bodypart names -> SuperAnimal-TopViewMouse names (compared lower-case,
# without "_", "-" and spaces).
SYNONYMS = {
    "snout": "nose", "nose": "nose",
    "leftear": "left_ear", "earleft": "left_ear", "lear": "left_ear",
    "rightear": "right_ear", "earright": "right_ear", "rear": "right_ear",
    "lefteye": "left_eye", "righteye": "right_eye",
    "neck": "neck", "head": "head_midpoint", "headcenter": "head_midpoint",
    "headcentre": "head_midpoint", "headmidpoint": "head_midpoint",
    "tailbase": "tail_base", "tailstart": "tail_base", "tail0": "tail_base",
    "tailend": "tail_end", "tailtip": "tail_end",
    "center": "mouse_center", "centre": "mouse_center", "bodycenter": "mouse_center",
    "bodycentre": "mouse_center", "mousecenter": "mouse_center", "centroid": "mouse_center",
    "midback": "mid_back", "back": "mid_back",
    "leftshoulder": "left_shoulder", "rightshoulder": "right_shoulder",
    "lefthip": "left_hip", "righthip": "right_hip",
    "leftside": "left_midside", "rightside": "right_midside",
    "leftmidside": "left_midside", "rightmidside": "right_midside",
}


def _key(name: str) -> str:
    return re.sub(r"[\s_\-]", "", name.lower())


def auto_map(project_bpts: list[str], sa_bpts: list[str], given: str | None) -> dict[str, str]:
    table: dict[str, str] = {}
    sa_keys = {_key(b): b for b in sa_bpts}
    for bp in project_bpts:
        k = _key(bp)
        if k in sa_keys:
            table[bp] = sa_keys[k]
        elif k in SYNONYMS:
            table[bp] = SYNONYMS[k]
    if given:
        for pair in given.split(","):
            p, s = pair.split(":")
            table[p.strip()] = s.strip()
    return table


def prepare_project(src: Path, work: Path, train_groups, test_groups, max_train, seed):
    """Copy config and the groups' labels into work/project; keep only chosen train frames."""
    import pandas as pd
    from deeplabcut.utils import auxiliaryfunctions, conversioncode

    proj = work / "project"
    if proj.exists():
        shutil.rmtree(proj)
    (proj / "labeled-data").mkdir(parents=True)
    (proj / "videos").mkdir()
    shutil.copy2(src / "config.yaml", proj / "config.yaml")
    cfg = auxiliaryfunctions.read_config(str(proj / "config.yaml"))
    scorer = cfg["scorer"]
    old_sets = {Path(str(k)).stem: v for k, v in (cfg.get("video_sets") or {}).items()}

    frames = {}
    for g in list(train_groups) + list(test_groups):
        d = src / "labeled-data" / g
        h5 = d / f"CollectedData_{scorer}.h5"
        if h5.exists():
            df = pd.read_hdf(h5)
        else:
            df = pd.read_csv(d / f"CollectedData_{scorer}.csv", header=[0, 1, 2], index_col=0)
        conversioncode.guarantee_multiindex_rows(df)
        frames[g] = df

    rng = random.Random(seed)
    train_rows = [(g, ix) for g in train_groups for ix in frames[g].index]
    if max_train and max_train < len(train_rows):
        train_rows = rng.sample(train_rows, max_train)
    keep = {g: set() for g in frames}
    for g, ix in train_rows:
        keep[g].add(ix)
    for g in test_groups:
        keep[g].update(frames[g].index)

    video_sets = {}
    for g, df in frames.items():
        sub = df.loc[[ix for ix in df.index if ix in keep[g]]]
        if len(sub) == 0:
            continue
        d = proj / "labeled-data" / g
        d.mkdir()
        for ix in sub.index:
            shutil.copy2(src / "labeled-data" / g / ix[-1], d / ix[-1])
        sub.to_hdf(d / f"CollectedData_{scorer}.h5", key="df_with_missing", mode="w")
        sub.to_csv(d / f"CollectedData_{scorer}.csv")
        video_sets[str(proj / "videos" / f"{g}.mp4")] = old_sets.get(g, {"crop": "0, 640, 0, 480"})
    cfg["project_path"] = str(proj)
    cfg["video_sets"] = video_sets
    auxiliaryfunctions.write_config(str(proj / "config.yaml"), cfg)

    # Indices into DeepLabCut's merged table (concatenated, then sorted by index).
    merged = pd.concat([pd.read_hdf(proj / "labeled-data" / Path(v).stem / f"CollectedData_{scorer}.h5")
                        for v in video_sets]).sort_index()
    test_set = set(test_groups)
    train_idx = [i for i, ix in enumerate(merged.index) if ix[1] not in test_set]
    test_idx = [i for i, ix in enumerate(merged.index) if ix[1] in test_set]
    test_images = [str((src / "labeled-data" / ix[1] / ix[2]).resolve()) for ix in merged.index if ix[1] in test_set]
    # train_network finds the shuffle by the config's training fraction: give it the split's.
    cfg["TrainingFraction"] = [round(len(train_idx) / len(merged), 2)]
    auxiliaryfunctions.write_config(str(proj / "config.yaml"), cfg)
    return proj, cfg, train_idx, test_idx, test_images


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--project", required=True)
    ap.add_argument("--train-groups", required=True)
    ap.add_argument("--test-groups", required=True)
    ap.add_argument("--max-train-frames", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--init", default="superanimal", choices=["superanimal", "superanimal-backbone", "imagenet"])
    ap.add_argument("--model", default="hrnet_w32", help="hrnet_w32 or resnet_50 (SuperAnimal-TopViewMouse has no rtmpose)")
    ap.add_argument("--detector", default="fasterrcnn_resnet50_fpn_v2")
    ap.add_argument("--map", help="extra/override conversion pairs project:superanimal, comma separated")
    ap.add_argument("--memory-replay", action="store_true")
    ap.add_argument("--boxes", help="JSON {abs_image_path: [[x1,y1,x2,y2], ...]} for the held-out images")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    import deeplabcut
    import deeplabcut.pose_estimation_pytorch.modelzoo as modelzoo
    from deeplabcut.core.engine import Engine
    from deeplabcut.modelzoo import build_weight_init
    from deeplabcut.modelzoo.utils import create_conversion_table, get_super_animal_project_cfg

    src = Path(a.project).resolve()
    work = Path(a.work).resolve()
    if src == work or src in work.parents:
        sys.exit("--work must be outside the source project")
    work.mkdir(parents=True, exist_ok=True)
    train_groups = [g for g in a.train_groups.split(",") if g]
    test_groups = [g for g in a.test_groups.split(",") if g]
    t0 = time.perf_counter()
    proj, cfg, train_idx, test_idx, test_images = prepare_project(
        src, work, train_groups, test_groups, a.max_train_frames, a.seed)
    config = str(proj / "config.yaml")
    project_bpts = list(cfg["bodyparts"]) if not cfg.get("multianimalproject") else \
        list(cfg["multianimalbodyparts"]) + list(cfg.get("uniquebodyparts") or [])
    print(f"train frames {len(train_idx)}, test frames {len(test_idx)}")

    init = a.init
    table = {}
    note = ""
    if init == "superanimal":
        sa_bpts = get_super_animal_project_cfg(SUPER_ANIMAL)["bodyparts"]
        table = auto_map(project_bpts, sa_bpts, a.map)
        missing = [b for b in project_bpts if b not in table]
        if missing:
            note = f"no SuperAnimal match for {missing}: fell back to superanimal-backbone"
            print(note)
            init = "superanimal-backbone"
        else:
            create_conversion_table(config, SUPER_ANIMAL, table)

    if init == "superanimal":
        weight_init = build_weight_init(cfg=config, super_animal=SUPER_ANIMAL, model_name=a.model,
                                        detector_name=a.detector, with_decoder=True,
                                        memory_replay=a.memory_replay)
        net_type = a.model
    elif init == "superanimal-backbone":
        weight_init = build_weight_init(cfg=config, super_animal=SUPER_ANIMAL, model_name=a.model,
                                        detector_name=a.detector, with_decoder=False)
        net_type = f"top_down_{a.model}"
    else:
        weight_init = None
        net_type = f"top_down_{a.model}"

    deeplabcut.create_training_dataset(
        config, Shuffles=[1], trainIndices=[train_idx], testIndices=[test_idx],
        net_type=net_type, detector_type=a.detector, weight_init=weight_init,
        engine=Engine.PYTORCH, userfeedback=False,
    )
    t1 = time.perf_counter()
    deeplabcut.train_network(config, shuffle=1, epochs=a.epochs, save_epochs=a.epochs,
                             detector_epochs=0, batch_size=a.batch_size, device=a.device,
                             max_snapshots_to_keep=2)
    t2 = time.perf_counter()

    train_dir = next((proj / "dlc-models-pytorch").rglob("train"))
    snaps = sorted(train_dir.glob("snapshot-*.pt"), key=lambda p: p.stat().st_mtime)
    snaps = [s for s in snaps if "detector" not in s.name]
    best = [s for s in snaps if "best" in s.name]
    snapshot = (best or snaps)[-1]
    given = None
    if a.boxes:
        raw = json.loads(Path(a.boxes).read_text(encoding="utf-8"))
        given = {str(Path(k).resolve()): v for k, v in raw.items()}
    timing: dict = {}
    names, res = run_superanimal(
        test_images, a.model, a.detector, max_individuals=1 if not cfg.get("multianimalproject") else 3,
        device=a.device, snapshot_path=str(snapshot),
        detector_path=str(modelzoo.get_super_animal_snapshot_path(dataset=SUPER_ANIMAL, model_name=a.detector)),
        model_config=str(train_dir / "pytorch_config.yaml"), given_boxes=given, timing=timing,
    )
    # Memory replay predicts all SuperAnimal points: report the project's, by the table.
    if set(project_bpts) - set(names) and table:
        idx = [names.index(table[b]) for b in project_bpts]
        res = {p: [{"score": an["score"], "points": [an["points"][i] for i in idx]} for an in v]
               for p, v in res.items()}
        names = project_bpts
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({
        "model": a.model, "detector": "given boxes" if given else f"{a.detector} (SuperAnimal, zero-shot)",
        "init": init, "requested_init": a.init, "note": note, "conversion_table": table,
        "memory_replay": a.memory_replay, "epochs": a.epochs, "train_groups": train_groups,
        "test_groups": test_groups, "train_frames": len(train_idx), "seed": a.seed,
        "snapshot": str(snapshot), "keypoints": names,
        "seconds": {"prepare": round(t1 - t0, 1), "train": round(t2 - t1, 1),
                    "predict": round(timing.get("infer_s", 0), 1)},
        "images": res,
    }), encoding="utf-8")
    print(f"trained {t2 - t1:.0f} s, predicted {len(test_images)} images in {timing.get('infer_s', 0):.1f} s")


if __name__ == "__main__":
    main()
