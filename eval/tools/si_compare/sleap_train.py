"""SLEAP (its PyTorch engine, sleap-nn) trained on the owner-validated frames, then run over the social videos.

    eval/envs/sleap/Scripts/python.exe eval/tools/si_compare/sleap_train.py FOLDER

Top-down, as SLEAP suggests for a few animals: a centroid model (input at half size) and a centred-instance model,
both UNet "medium receptive field", rotation augmentation. The centroid model: up to 200 epochs with early
stopping (patience 10), 10% of the frames to validate (SLEAP's way). The centred-instance model: a fixed 60 epochs,
the last kept (early stopping on 2 frames kept an untrained model, see the code). Tracking for a known number of animals: local queues, two tracks at most, single
breaks reconnected. Everything goes in eval/out/si_compare/sleap/.
"""

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
DATA = REPO / "eval" / "out" / "si_compare" / "data"
WORK = REPO / "eval" / "out" / "si_compare" / "sleap"


def main() -> int:
    import sleap_io as sio
    from sleap_nn.train import train

    folder = Path(sys.argv[1])
    WORK.mkdir(parents=True, exist_ok=True)
    tf = WORK / "timing.json"
    timing = json.loads(tf.read_text()) if tf.exists() else {}
    tr = json.loads((DATA / "train.json").read_text())
    pts = tr["points"]
    sk = sio.Skeleton(list(pts), edges=[("nose", "left_ear"), ("nose", "right_ear"), ("left_ear", "tail_base"),
                                  ("right_ear", "tail_base")], name="mouse_4")
    vids: dict = {}
    lfs = []
    for r in tr["frames"]:
        if r["video"] not in vids:
            vids[r["video"]] = sio.Video.from_filename(r["video"])
        insts = [sio.Instance.from_numpy(np.array([[np.nan, np.nan] if a[p] is None else a[p] for p in pts], float),
                                         skeleton=sk) for a in r["animals"]]
        lfs.append(sio.LabeledFrame(video=vids[r["video"]], frame_idx=r["frame"], instances=insts))
    slp = WORK / "train.slp"
    sio.save_slp(sio.Labels(labeled_frames=lfs, videos=list(vids.values()), skeletons=[sk]), str(slp))
    print("train frames", len(lfs), flush=True)

    base = dict(train_labels_path=[str(slp)], validation_fraction=0.1, batch_size=4, max_epochs=200, seed=0,
                trainer_accelerator="gpu", save_ckpt=True, ckpt_dir=str(WORK / "models"), enable_progress_bar=False,
                early_stopping=True, early_stopping_patience=10, ensure_rgb=True, num_workers=0,
                # its own in-memory image cache: decoding the video for every sample made an epoch take 73 s
                data_pipeline_fw="torch_dataset_cache_img_memory",
                backbone_config="unet_medium_rf")
    models = []
    for name, head, scale in (("centroid", "centroid", 0.5), ("instance", "centered_instance", 1.0)):
        d = WORK / "models" / name
        if not (d / "best.ckpt").exists():
            t0 = time.time()
            kw = dict(base)
            if name == "instance":
                # With 24 frames SLEAP's 10% check is 2 frames: early stopping kept the epoch-2 model (nose and
                # tail base on one spot). Train a fixed 60 epochs (as many samples as Vole's 2,000 steps of 16)
                # and keep the last model: checked against the training frames, so "best" is the latest.
                kw.update(max_epochs=60, early_stopping=False, use_same_data_for_val=True)
            train(run_name=name, head_configs=head, scale=scale, **kw)
            timing[f"train_{name}_s"] = time.time() - t0
            tf.write_text(json.dumps(timing, indent=1))
            print("trained", name, round(timing[f"train_{name}_s"]), "s", flush=True)
        models.append(d)

    for v in sorted(folder.glob("SI_Test_*.mp4")):
        out = WORK / f"{v.stem}.predictions.slp"
        if out.exists():
            continue
        cmd = [sys.executable, "-m", "sleap_nn.cli", "track", "--data_path", str(v), "--output_path", str(out),
               "--batch_size", "8", "--device", "cuda", "--max_instances", "2", "--tracking",
               "--candidates_method", "local_queues", "--max_tracks", "2", "--post_connect_single_breaks"]
        for m in models:
            cmd += ["--model_paths", str(m)]
        t0 = time.time()
        r = subprocess.run(cmd, capture_output=True, text=True)
        (WORK / f"{v.stem}.track.log").write_text(r.stdout[-20000:] + "\n" + r.stderr[-20000:])
        if r.returncode:
            raise SystemExit(f"sleap-nn track failed on {v.name}; see the log")
        timing[v.name] = time.time() - t0
        tf.write_text(json.dumps(timing, indent=1))
        print(v.name, round(timing[v.name]), "s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
