"""Vole on the owner's social videos: the general pose model, and a model taught on the owner-validated frames.

    uv run --extra train python eval/tools/si_compare/vole_run.py FOLDER

Teaching is the application's (``train_job``: 2000 steps, from scratch, 10% of the frames kept to check it).
Tracking uses each video's arena and tracker settings from session 30's run records (the application's run),
then each pose model runs over the fast tracker's crops, as in the application. Writes to eval/out/si_compare/vole/:
``taught/`` (model and card), ``<video>_tracker.h5``, ``<video>_general.h5``, ``<video>_taught.h5``, ``timing.json``.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
OUT = REPO / "eval" / "out" / "si_compare" / "vole"
DATA = REPO / "eval" / "out" / "si_compare" / "data"
RUNS = REPO / "eval" / "out" / "si_app_gpu3" / "results" / "videos"
GENERAL = REPO / "src" / "vole" / "pose" / "models" / "general_mouse_topview.onnx"


def main() -> int:
    from vole.arena.model import Arena
    from vole.pipeline import params_from_dict, run_pose_model, track
    from vole.pose.labels import LabelStore
    from vole.pose.train import TrainSettings, train_model
    from vole.tracks.io import load_tracks, save_tracks

    folder = Path(sys.argv[1])
    OUT.mkdir(parents=True, exist_ok=True)
    tf = OUT / "timing.json"
    timing = json.loads(tf.read_text()) if tf.exists() else {}

    taught = OUT / "taught" / "taught_on_validated.onnx"
    if not taught.exists():
        t0 = time.time()
        r = train_model(LabelStore.load(DATA / "vole_labels.json"), OUT / "taught", "taught_on_validated",
                        TrainSettings(steps=2000))
        timing["train_s"] = time.time() - t0
        timing["train_card"] = json.loads(json.dumps(r.card, default=str))
        print("taught model", r.onnx_path, round(timing["train_s"]), "s", flush=True)
        tf.write_text(json.dumps(timing, indent=1))

    for v in sorted(folder.glob("SI_Test_*.mp4")):
        rec = json.loads(next(RUNS.glob(f"{v.stem}/*_run.json")).read_text())
        arena = Arena.from_dict(rec["arena"])
        tr = rec["tracker"]
        params = params_from_dict(tr["params"])
        t_path = OUT / f"{v.stem}_tracker.h5"
        tt = timing.setdefault(v.name, {})
        if t_path.exists():
            tracks = load_tracks(t_path)
        else:
            t0 = time.time()
            tracks = track(v, arena, tr.get("polarity", "dark"), float(tr.get("animal_length_cm", 9.0)), params,
                           n_animals=2)
            tt["tracker_s"] = time.time() - t0
            save_tracks(tracks, t_path)
            print(v.name, "tracked", round(tt["tracker_s"]), "s", flush=True)
        for name, model in (("general", GENERAL), ("taught", taught)):
            p = OUT / f"{v.stem}_{name}.h5"
            if p.exists():
                continue
            t0 = time.time()
            out = run_pose_model(v, tracks, model)
            tt[f"{name}_s"] = time.time() - t0
            tt[f"{name}_device"] = out.attrs["pose_model"].get("device")
            save_tracks(out, p)
            print(v.name, name, round(tt[f"{name}_s"]), "s", flush=True)
        tf.write_text(json.dumps(timing, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
