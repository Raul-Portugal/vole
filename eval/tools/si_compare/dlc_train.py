"""DeepLabCut multi-animal, trained on the owner-validated frames, then run over the three social videos.

    eval/envs/dlc/Scripts/python.exe eval/tools/si_compare/dlc_train.py FOLDER

A multi-animal project (two individuals, nose, ears, tail base; PyTorch engine) with DeepLabCut's defaults for a new
multi-animal project: bottom-up ResNet-50, its default number of epochs, box tracker (the ellipse default linked nothing), two tracks stitched.
The held-out frames are in the project as DeepLabCut's test set (its own evaluation reports them); the model used
is the last snapshot, never one chosen on the test set. Everything goes in eval/out/si_compare/dlc_ma/.
"""

import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
DATA = REPO / "eval" / "out" / "si_compare" / "data"
WORK = REPO / "eval" / "out" / "si_compare" / "dlc_ma"
SCORER = "owner"
IND = ["mouse1", "mouse2"]


def write_project(proj: Path, pts: list[str], rows: list[dict]) -> None:
    cols = pd.MultiIndex.from_tuples([(SCORER, i, p, c) for i in IND for p in pts for c in ("x", "y")],
                                     names=["scorer", "individuals", "bodyparts", "coords"])
    by: dict = {}
    for r in rows:
        by.setdefault(r["stem"], []).append(r)
    for stem, rs in by.items():
        d = proj / "labeled-data" / stem
        d.mkdir(parents=True, exist_ok=True)
        index, data = [], []
        for r in rs:
            name = Path(r["image"]).name
            shutil.copy(r["image"], d / name)
            index.append(("labeled-data", stem, name))
            vals = []
            for a in r["animals"]:
                for p in pts:
                    vals += [np.nan, np.nan] if a[p] is None else list(a[p])
            data.append(vals)
        df = pd.DataFrame(np.array(data, float), index=pd.MultiIndex.from_tuples(index), columns=cols)
        df.to_hdf(d / f"CollectedData_{SCORER}.h5", key="df_with_missing", mode="w")
        df.to_csv(d / f"CollectedData_{SCORER}.csv")


def main() -> int:
    import deeplabcut
    from deeplabcut.core.engine import Engine

    folder = Path(sys.argv[1])
    videos = [str(v) for v in sorted(folder.glob("SI_Test_*.mp4"))]
    train = json.loads((DATA / "train.json").read_text())
    test = json.loads((DATA / "test.json").read_text())
    pts = train["points"]
    WORK.mkdir(parents=True, exist_ok=True)
    timing_f = WORK / "timing.json"
    timing = json.loads(timing_f.read_text()) if timing_f.exists() else {}
    cfg_path = next(WORK.glob("*/config.yaml"), None)
    if cfg_path is None:
        cfg_path = Path(deeplabcut.create_new_project("si", SCORER, videos, working_directory=str(WORK),
                                                      copy_videos=False, multianimal=True))
        proj = cfg_path.parent
        from deeplabcut.utils.auxiliaryfunctions import edit_config
        edit_config(str(cfg_path), {
            "individuals": IND, "multianimalbodyparts": pts, "uniquebodyparts": [], "identity": False,
            "skeleton": [["nose", "left_ear"], ["nose", "right_ear"], ["left_ear", "right_ear"],
                         ["left_ear", "tail_base"], ["right_ear", "tail_base"], ["nose", "tail_base"]],
        })
        # labeled-data folders made by create_new_project for the videos stay; fill them with the labels
        write_project(proj, pts, train["frames"] + test["frames"])
    proj = cfg_path.parent
    import deeplabcut.utils.auxiliaryfunctions as af
    cfg = af.read_config(str(cfg_path))
    print("net type", cfg.get("default_net_type"), "tracker", cfg.get("default_track_method"), flush=True)

    shuffle_dir = list((proj / "dlc-models-pytorch").rglob("train")) if (proj / "dlc-models-pytorch").exists() else []
    if not shuffle_dir:
        # the dataset's row order: DeepLabCut merges the labeled-data folders; find our rows by image name
        from deeplabcut.generate_training_dataset.trainingsetmanipulation import (
            merge_annotateddatasets,
        )
        (proj / "training-datasets" / "tmp").mkdir(parents=True, exist_ok=True)
        merged = merge_annotateddatasets(cfg, Path(proj / "training-datasets" / "tmp"))
        names = ["/".join(map(str, ix)) if isinstance(ix, tuple) else str(ix) for ix in merged.index]
        test_names = {f"labeled-data/{r['stem']}/{Path(r['image']).name}" for r in test["frames"]}
        test_idx = [i for i, n in enumerate(names) if n.replace("\\", "/") in test_names]
        train_idx = [i for i in range(len(names)) if i not in set(test_idx)]
        shutil.rmtree(proj / "training-datasets" / "tmp", ignore_errors=True)
        print("dataset rows", len(names), "train", len(train_idx), "test", len(test_idx), flush=True)
        deeplabcut.create_training_dataset(str(cfg_path), Shuffles=[1], trainIndices=[train_idx],
                                           testIndices=[test_idx], engine=Engine.PYTORCH, userfeedback=False)
        # the shuffle is filed under its own training share; make it the project's (trainingsetindex 0)
        from deeplabcut.utils.auxiliaryfunctions import edit_config
        edit_config(str(cfg_path), {"TrainingFraction": [round(len(train_idx) / len(names), 2)]})
        # no "best" snapshot: DeepLabCut would pick it on its test frames, which are the held-out frames here; it
        # needs a name, so give one it never computes (it then saves only the regular snapshots)
        from deeplabcut.utils.auxiliaryfunctions import read_plainconfig, write_plainconfig
        for pc in (proj / "dlc-models-pytorch").rglob("pytorch_config.yaml"):
            c = read_plainconfig(str(pc))
            c["runner"]["key_metric"] = "not_computed"
            write_plainconfig(str(pc), c)
    for pc in (proj / "dlc-models-pytorch").rglob("pytorch_config.yaml"):
        from deeplabcut.utils.auxiliaryfunctions import read_plainconfig
        assert read_plainconfig(str(pc))["runner"].get("key_metric") == "not_computed", "best snapshot still on"
    if not list((proj / "dlc-models-pytorch").rglob("snapshot-*.pt")):
        t0 = time.time()
        deeplabcut.train_network(str(cfg_path), shuffle=1, device="cuda")
        timing["train_s"] = time.time() - t0
        timing_f.write_text(json.dumps(timing, indent=1))
        print("trained", round(timing["train_s"]), "s", flush=True)
    try:
        deeplabcut.evaluate_network(str(cfg_path), Shuffles=[1], snapshots_to_evaluate=None)
    except Exception as e:  # noqa: BLE001 - its own evaluation is extra; the comparison scores the videos
        print("evaluate_network failed:", e, flush=True)
    # DeepLabCut's default ellipse tracker linked nothing here (four points per mouse make a sliver of an ellipse that
    # a few pixels of movement no longer overlaps: 9,029 one-frame tracklets on the first video); its box tracker
    from deeplabcut.utils.auxiliaryfunctions import edit_config
    edit_config(str(cfg_path), {"default_track_method": "box"})
    for v in videos:
        if list(WORK.glob(Path(v).stem + "DLC*_bx.h5")):
            continue
        t0 = time.time()
        deeplabcut.analyze_videos(str(cfg_path), [v], shuffle=1, destfolder=str(WORK), auto_track=True,
                                  n_tracks=2, device="cuda")
        timing[Path(v).name] = time.time() - t0
        timing_f.write_text(json.dumps(timing, indent=1))
        print(Path(v).name, round(timing[Path(v).name]), "s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
