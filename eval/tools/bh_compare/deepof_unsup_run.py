"""DeepOF 0.9.0's default unsupervised model (VaDE) on the Sturman open field and the diazepam open field.

Run with DeepOF's own Python (question 3 of docs/BH-COMPARE.md, "patterns found without labels"):

    eval/envs/deepof/Scripts/python.exe eval/tools/bh_compare/deepof_unsup_run.py prepare --data sturman|diazepam [--videos N] [--tag smoke]
    eval/envs/deepof/Scripts/python.exe eval/tools/bh_compare/deepof_unsup_run.py fit --data sturman|diazepam --seed K [--epochs E] [--tag smoke]
    eval/envs/deepof/Scripts/python.exe eval/tools/bh_compare/deepof_unsup_run.py summary --data sturman|diazepam

prepare: DeepLabCut-style tables with the points renamed onto DeepOF's names (custom graph, below), the
videos beside them (hard links; the diazepam videos cut to the first 10 minutes by stream copy so DeepOF
sees the same length as the points), and DeepOF's arena-data file (arena_data.pkl, DeepOF's own format,
written with Project.save_arena_data) from the known floor corners. The DeepOF project is created once
per data set (Project.create with arena_path).

fit: one seed: get_graph_dataset (tutorial's settings), deep_unsupervised_embedding (function defaults,
VaDE), embedding_per_video (tutorial), hard cluster = argmax of the soft counts (DeepOF's own convention),
window i put on frame i + window_size // 2 (DeepOF's own "center" alignment, utils.align_embeddings_at_key).
Writes eval/out/bh_compare/deepof_unsup/<set>/<video>__seed<k>.csv (frame,syllable; -1 where no window).

No downloads: DeepOF's arena segmentation model loader is replaced by one that raises.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")
os.environ.setdefault("NUMBA_NUM_THREADS", "6")

ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / "eval/out/bh_compare/deepof_unsup_work"
OUT = ROOT / "eval/out/bh_compare/deepof_unsup"

# Custom graph (DeepOF accepts a dict for bodypart_graph): deepof_11 without Spine_2 (no such point in either
# data set), the hips joined to Center instead, and the head centre ("Head") between Nose and Spine_1.
GRAPH = {
    "Nose": ["Left_ear", "Right_ear", "Head"],
    "Head": ["Spine_1"],
    "Spine_1": ["Center", "Left_ear", "Right_ear"],
    "Center": ["Left_fhip", "Right_fhip", "Left_bhip", "Right_bhip", "Tail_base"],
}

SETS = {
    "sturman": {
        "fps": 25.0,
        "side_mm": 450.0,
        "map": {"nose": "Nose", "headcentre": "Head", "neck": "Spine_1", "earl": "Left_ear", "earr": "Right_ear",
                "bodycentre": "Center", "bcl": "Left_fhip", "bcr": "Right_fhip", "hipl": "Left_bhip",
                "hipr": "Right_bhip", "tailbase": "Tail_base"},
    },
    "diazepam": {
        "fps": 30.0,
        "side_mm": 400.0,  # assumed, as in eval/tools/diazepam.py
        "map": {"nose": "Nose", "head_midpoint": "Head", "neck": "Spine_1", "left_ear": "Left_ear",
                "right_ear": "Right_ear", "mouse_center": "Center", "left_midside": "Left_fhip",
                "right_midside": "Right_fhip", "left_hip": "Left_bhip", "right_hip": "Right_bhip",
                "tail_base": "Tail_base"},
    },
}
DIAZEPAM_CORNERS = [(342, 232), (918, 230), (918, 800), (340, 800)]  # eval/tools/diazepam.py (by eye, fixed rig)

# Settings: get_graph_dataset as in DeepOF's unsupervised tutorial; window_size left at its default (None =
# the frame rate, "so each sliding window includes a second of data"; the tutorial's 24 is its own videos' rate).
GRAPH_SETTINGS = dict(center="Center", align="Spine_1", window_size=None, window_step=1, test_videos=1,
                      preprocess=True, scale="standard", dist_standardize="groupwise",
                      speed_standardize="groupwise", coord_standardize="groupwise")
# deep_unsupervised_embedding: every model setting at the function's default (listed for the record).
MODEL_DEFAULTS = dict(embedding_model="VaDE", encoder_type="recurrent", batch_size=64, latent_dim=4, epochs=150,
                      n_clusters=10, kmeans_loss=0.0, kl_annealing_mode="linear", kl_warmup=15,
                      reg_cat_clusters=0.0, recluster=False, interaction_regularization=0.0,
                      save_checkpoints=False)
# What DeepOF's unsupervised tutorial shows in its model call (docs, "deepof_unsupervised_tutorial"): the function
# defaults make one fit about two days on this machine's graphics card (8 GB laptop RTX 4060), so the comparison uses
# the documented tutorial settings (session 37).
TUTORIAL = dict(epochs=10, batch_size=1024, latent_dim=6)


def _set_dir(data: str, tag: str) -> Path:
    return WORK / (data + (f"_{tag}" if tag else ""))


def _sources(data: str) -> list[tuple[str, Path, Path]]:
    """(name, points csv, video) for the data set's videos."""
    if data == "sturman":
        names = json.loads((ROOT / "eval/out/bh_compare/inputs/manifest.json").read_text())["tests"]["oft"]
        return [(n, ROOT / f"eval/data/sturman_dlc/OFT/{n}.csv", ROOT / f"eval/data/sturman/{n}.mp4") for n in names]
    out = []
    for p in sorted((ROOT / "eval/out/parity/diazepam_points").glob("*.csv")):
        hits = list((ROOT / "eval/data/diazepam/videos").rglob(p.stem + ".mp4"))
        out.append((p.stem, p, hits[0]))
    return out


def _corners(data: str, name: str) -> np.ndarray:
    if data == "sturman":
        return np.load(ROOT / f"eval/out/bh_compare/inputs/arena_oft_{name}.npy").astype(float)
    return np.array(DIAZEPAM_CORNERS, float)


def _write_table(src: Path, dst: Path, mapping: dict) -> int:
    """Copy a DeepLabCut CSV keeping only the mapped points, renamed; returns the number of rows."""
    with src.open(newline="") as f:
        rows = list(csv.reader(f))
    bodyparts, coords = rows[1], rows[2]
    keep = [0] + [i for i in range(1, len(bodyparts)) if bodyparts[i] in mapping]
    with dst.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scorer"] + ["deepof_input"] * (len(keep) - 1))
        w.writerow(["bodyparts"] + [mapping[bodyparts[i]] for i in keep[1:]])
        w.writerow(["coords"] + [coords[i] for i in keep[1:]])
        for r in rows[3:]:
            w.writerow([r[i] for i in keep])
    return len(rows) - 3


def prepare(data: str, videos: int | None, tag: str) -> None:
    import cv2

    d = _set_dir(data, tag)
    if d.exists():
        shutil.rmtree(d)
    (d / "tables").mkdir(parents=True)
    (d / "videos").mkdir()
    cfg = SETS[data]
    src = _sources(data)[: videos or None]
    rows = {}
    for name, table, video in src:
        rows[name] = _write_table(table, d / "tables" / f"{name}.csv", cfg["map"])
        vdst = d / "videos" / f"{name}.mp4"
        if data == "diazepam":
            secs = rows[name] / cfg["fps"]
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(video), "-t", f"{secs:.3f}", "-c", "copy",
                            "-an", str(vdst)], check=True)
        else:
            try:
                os.link(video, vdst)
            except OSError:
                shutil.copy2(video, vdst)
    # DeepOF's arena-data file (format of Project.save_arena_data): arenas in mm, scales
    # [centre x mm, centre y mm, first side in pixels, first side in mm], resolution (h, w).
    arena_params, scales, res, rois = {}, {}, {}, {}
    for name, _, _ in src:
        c = _corners(data, name)
        first_px = float(np.hypot(*(c[1] - c[0])))
        ratio = cfg["side_mm"] / first_px
        arena_params[name] = c * ratio
        scales[name] = [*(c.mean(axis=0) * ratio), first_px, cfg["side_mm"]]
        cap = cv2.VideoCapture(str(d / "videos" / f"{name}.mp4"))
        res[name] = (int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
        cap.release()
        rois[name] = {}
    import pickle

    with (d / "arena_data.pkl").open("wb") as f:
        pickle.dump({"roi_dicts": rois, "arena_params": arena_params, "scales": scales, "video_resolution": res}, f)
    (d / "rows.json").write_text(json.dumps(rows, indent=1))
    print(f"prepared {len(src)} videos in {d}")


def _guard_deepof():
    import deepof.arena_utils
    import deepof.data
    import deepof.utils

    def no_download(*a, **k):
        raise RuntimeError("DeepOF tried to load (and possibly download) a model: stopped")

    deepof.utils.load_precompiled_model = no_download
    deepof.data.DISPLAY_AVAILABLE = False  # no confirmation windows
    deepof.arena_utils.DISPLAY_AVAILABLE = False if hasattr(deepof.arena_utils, "DISPLAY_AVAILABLE") else None
    # DeepOF's own "load a saved arena" path (get_arena with arena_path) skips detection only when ROI
    # dictionaries are loaded too; otherwise it reopens the drawing window / the SAM model. The file holds
    # empty ROI dictionaries and number_of_rois is 0, so loading them changes nothing else.
    orig = deepof.data.Project.get_arena

    def get_arena(self, tables, arena_path=None, debug=False, test=False, load_also_rois=False):
        return orig(self, tables, arena_path, debug, test, load_also_rois=True)

    deepof.data.Project.get_arena = get_arena
    return deepof


def _project(data: str, tag: str):
    deepof = _guard_deepof()
    d = _set_dir(data, tag)
    proj = d / "project" / "deepof_project"
    if (proj / "Coordinates" / "deepof_coordinates.pkl").exists():
        return deepof.data.load_project(str(proj) + os.sep)
    (d / "project").mkdir(exist_ok=True)
    cfg = SETS[data]
    p = deepof.data.Project(
        project_path=str(d / "project"),
        video_path=str(d / "videos"),
        table_path=str(d / "tables"),
        project_name="deepof_project",
        arena="polygonal-manual",
        bodypart_graph=GRAPH,
        video_scale=f"{cfg['side_mm']:g} mm",
        video_format=".mp4",
        table_format="csv",
    )
    t = time.monotonic()
    coords = p.create(arena_path=str(d / "arena_data.pkl"), verbose=True, debug=False)
    (d / "create_time_s.txt").write_text(f"{time.monotonic() - t:.1f}")
    return coords


def fit(data: str, seed: int, epochs: int | None, tag: str, preset: str = "defaults") -> None:
    import torch

    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    coords = _project(data, tag)
    import deepof.clustering.model_utils_new as mun

    t0 = time.monotonic()
    graph, meta, adj, to_pre, scaler = coords.get_graph_dataset(**GRAPH_SETTINGS)
    t_pre = time.monotonic() - t0
    kw = {k: v for k, v in MODEL_DEFAULTS.items()}
    if preset == "tutorial":
        kw.update(TUTORIAL)
    if epochs is not None:
        kw["epochs"] = epochs
    kw.pop("save_checkpoints")
    t1 = time.monotonic()
    model, _, _, log = coords.deep_unsupervised_embedding(
        preprocessed_object=graph, adjacency_matrix=adj, meta_info=meta, random_seed=seed, run=seed, **kw)
    t_fit = time.monotonic() - t1
    t2 = time.monotonic()
    emb, soft = mun.embedding_per_video(coordinates=coords, to_preprocess=to_pre, model=model, meta_info=meta,
                                        global_scaler=scaler)
    t_emb = time.monotonic() - t2
    w = int(model.window_size)
    d = _set_dir(data, tag)
    rows = json.loads((d / "rows.json").read_text())
    out = OUT / (data + (f"_{tag}" if tag else ""))
    out.mkdir(parents=True, exist_ok=True)
    from deepof.utils import get_dt

    report = {}
    for name, n in rows.items():
        sc = np.asarray(get_dt(soft, name), float)
        lab = np.full(n, -1, int)
        ok = ~np.isnan(sc).any(axis=1)
        hard = np.where(ok, np.nanargmax(np.nan_to_num(sc, nan=-1.0), axis=1), -1)
        start = w // 2
        m = min(len(hard), n - start)
        lab[start:start + m] = hard[:m]
        with (out / f"{name}__seed{seed}.csv").open("w", newline="") as f:
            f.write("frame,syllable\n")
            f.writelines(f"{i},{v}\n" for i, v in enumerate(lab))
        report[name] = {"rows": n, "windows": int(len(hard)), "expected_windows": n - w + 1,
                        "nan_windows": int((~ok).sum()), "assigned_rows": int((lab >= 0).sum())}
    rec = {"seed": seed, "window_size": w, "preprocess_s": round(t_pre, 1), "fitting_time_s": round(t_fit, 1),
           "embedding_s": round(t_emb, 1), "device": "cuda:" + torch.cuda.get_device_name(0)
           if torch.cuda.is_available() else "cpu", "epochs": kw["epochs"], "videos": report,
           "train_shape": [list(s) for s in meta.get("shape_train", [])],
           "test_shape": [list(s) for s in meta.get("shape_test", [])] if meta.get("shape_test") != (0,) else None,
           "settings": {"graph": GRAPH_SETTINGS, "model": kw}}
    (out / f"fit_seed{seed}.json").write_text(json.dumps(rec, indent=1, default=str))
    print(json.dumps({k: v for k, v in rec.items() if k != "videos"}, default=str))
    bad = {k: v for k, v in report.items() if v["windows"] != v["expected_windows"]}
    print("videos whose window count differs from rows - w + 1:", bad or "none")


def summary(data: str, tag: str) -> None:
    from importlib.metadata import version

    out = OUT / (data + (f"_{tag}" if tag else ""))
    fits = sorted(out.glob("fit_seed*.json"))
    recs = [json.loads(p.read_text()) for p in fits]
    fps = SETS[data]["fps"]
    runs = []
    for p in sorted(out.glob("*__seed*.csv")):
        lab = np.loadtxt(p, delimiter=",", skiprows=1, dtype=int)[:, 1]
        lab = lab[lab >= 0]
        if len(lab) == 0:
            continue
        cut = np.flatnonzero(np.diff(lab) != 0) + 1
        runs.extend(np.diff(np.r_[0, cut, len(lab)]).tolist())
    s = {
        "tool": "deepof",
        "version": version("deepof"),
        "model": "VaDE (recurrent encoder, graph input: CensNet)",
        "data": data,
        "frame_rate": fps,
        "seeds": [r["seed"] for r in recs],
        "best_model": None,
        "returned_model": "last epoch (deep_unsupervised_embedding's default save_checkpoints=False: no best checkpoint kept)",
        "median_duration_s": float(np.median(runs) / fps) if runs else None,
        "fitting_time_s": {str(r["seed"]): r["fitting_time_s"] for r in recs},
        "preprocess_s": {str(r["seed"]): r["preprocess_s"] for r in recs},
        "embedding_s": {str(r["seed"]): r["embedding_s"] for r in recs},
        "device": recs[0]["device"] if recs else None,
        "window_size_frames": recs[0]["window_size"] if recs else None,
        "frame_of_window": "window i (frames i .. i+w-1) is put on frame i + w // 2 (DeepOF's 'center' alignment); "
                           "the first w//2 and last w-1-w//2 rows are -1",
        "hard_cluster": "argmax of the soft counts from embedding_per_video (as DeepOF's own plots do)",
        "settings": {"project": {"arena": "polygonal-manual, loaded from arena_data.pkl", "bodypart_graph": GRAPH,
                                 "video_scale_mm": SETS[data]["side_mm"], "iterative_imputation": "partial",
                                 "remove_outliers": True, "likelihood_tol": 0.75, "interpolation_limit": 5,
                                 "smooth_alpha": 1, "point_map": SETS[data]["map"]},
                     "graph_dataset": GRAPH_SETTINGS,
                     "model": recs[0]["settings"]["model"] if recs else MODEL_DEFAULTS,
                     "embedding_per_video": "defaults (scale standard, global scaler from training)"},
        "train_shape": recs[0]["train_shape"] if recs else None,
        "test_shape": recs[0]["test_shape"] if recs else None,
    }
    (out / "summary.json").write_text(json.dumps(s, indent=1, default=str))
    print(json.dumps(s, indent=1, default=str))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "fit", "summary"])
    ap.add_argument("--data", choices=list(SETS), required=True)
    ap.add_argument("--videos", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--tag", default="")
    ap.add_argument("--preset", choices=["defaults", "tutorial"], default="defaults")
    a = ap.parse_args()
    if a.cmd == "prepare":
        prepare(a.data, a.videos, a.tag)
    elif a.cmd == "fit":
        fit(a.data, a.seed, a.epochs, a.tag, a.preset)
    else:
        summary(a.data, a.tag)


if __name__ == "__main__":
    sys.exit(main())
