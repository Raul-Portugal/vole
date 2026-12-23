# ruff: noqa: E402 - thread limits are set before the imports
"""JABS adapter for the behaviour comparison (eval/tools/bh_compare/PROTOCOL.md).

Run with JABS's own Python:  eval/envs/jabs/Scripts/python.exe eval/tools/bh_compare/jabs_run.py CMD

  prepare [--set sturman|calms21|all]   pose files, placeholder videos, feature projects (jabs-init)
  run PROTOCOL [--only FOLD]            lovo_oft | lovo_epm | curve | transfer_oft_epm |
                                        transfer_epm_oft | calms21 | all
  settings                              merge timings into preds/jabs/settings.json

The user path it reproduces (JABS 0.53.0, no GUI):
  1. legacy pose file <video>_pose_est_v2.h5 (one mouse) or _v4.h5 (two identities), then
     `jabs-pose-file convert` (here its function `convert_legacy`, with the video's fps, width,
     height) into the unified <video>_pose.h5;
  2. a project folder with <video>.mp4 + <video>_pose.h5, `jabs-init -p 6` (features, default
     window size 5, parquet cache);
  3. behaviours added as the GUI adds them (settings_manager.save_behavior(name, {}) = project
     defaults), labels saved as the GUI saves them (VideoLabels + Project.save_annotations);
  4. `jabs-cli export-training DIR --behavior B --classifier random_forest`;
  5. `jabs-classify train` / `jabs-classify classify --classifier` (their own functions
     `jabs.scripts.classify.train` and `classify_pose`, called in this process).
Features are computed once per video in a feature project (`work/feat_<set>`); each training
project links its `jabs/features` folder to that one (a Windows junction), so the same cached
features are read instead of being recomputed for every fold. Features of a video do not depend on
the other videos of a project (checked: the project defaults are the same in every project).
"""

from __future__ import annotations

import os

# at most 6 processor threads (PROTOCOL rule 8), set before numpy / sklearn load
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "6")
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
INPUTS = ROOT / "eval/out/bh_compare/inputs"
CALMS = ROOT / "eval/data/calms21/npz"
WORK = ROOT / "eval/out/bh_compare/jabs_work"
PREDS = ROOT / "eval/out/bh_compare/preds/jabs"
SCRIPTS = Path(sys.executable).parent
N_JOBS = 6
TRAINER = "lean"  # "lean" (lean_train) or "cli" (export_and_train); see lean_train
MIN_LABELS = 20  # jabs.classifier.classifier_utils.LABEL_THRESHOLD (checked below)

# Sturman px per cm (PROTOCOL brief): JABS takes cm_per_pixel in the pose file
STURMAN_PX_PER_CM = {"oft": 8.23, "epm": 11.58}
STURMAN_POINTS = ["nose", "headcentre", "neck", "earl", "earr", "bodycentre", "bcl", "bcr",
                  "hipl", "hipr", "tailbase", "tailcentre", "tailtip"]
CALMS_POINTS = ["nose", "left_ear", "right_ear", "neck", "left_hip", "right_hip", "tail_base"]
JABS_POINTS = ["NOSE", "LEFT_EAR", "RIGHT_EAR", "BASE_NECK", "LEFT_FRONT_PAW", "RIGHT_FRONT_PAW",
               "CENTER_SPINE", "LEFT_REAR_PAW", "RIGHT_REAR_PAW", "BASE_TAIL", "MID_TAIL",
               "TIP_TAIL"]
# JABS keypoint -> source point (None: missing, confidence 0)
STURMAN_MAP = {"NOSE": "nose", "LEFT_EAR": "earl", "RIGHT_EAR": "earr", "BASE_NECK": "neck",
               "LEFT_FRONT_PAW": None, "RIGHT_FRONT_PAW": None, "CENTER_SPINE": "bodycentre",
               "LEFT_REAR_PAW": None, "RIGHT_REAR_PAW": None, "BASE_TAIL": "tailbase",
               "MID_TAIL": "tailcentre", "TIP_TAIL": "tailtip"}
CALMS_MAP = {"NOSE": "nose", "LEFT_EAR": "left_ear", "RIGHT_EAR": "right_ear",
             "BASE_NECK": "neck", "LEFT_FRONT_PAW": None, "RIGHT_FRONT_PAW": None,
             "CENTER_SPINE": None, "LEFT_REAR_PAW": None, "RIGHT_REAR_PAW": None,
             "BASE_TAIL": "tail_base", "MID_TAIL": None, "TIP_TAIL": None}
CALMS_BEHAVIOURS = {"attack": 0, "investigation": 1, "mount": 2}
CALMS_SIZE = (1024, 570)
CALMS_FPS = 30.0


def manifest() -> dict:
    return json.loads((INPUTS / "manifest.json").read_text())


def sturman_npz(test: str, video: str) -> dict:
    return dict(np.load(INPUTS / f"sturman_{test}_{video}.npz"))


def sturman_test_of(video: str) -> str:
    return "oft" if video.startswith("OFT") else "epm"


def calms_files(split: str) -> list[str]:
    return sorted(p.stem for p in CALMS.glob(f"{split}__*.npz"))


# --------------------------------------------------------------------------- pose + video files

def write_placeholder_video(path: Path, frames: int, fps: float) -> None:
    """A 32x32 grey mp4 (MPEG-4 part 2) with exactly `frames` frames: jabs-init opens each video
    and refuses it when its frame count differs from the pose file's; nothing else reads it."""
    import cv2

    if path.exists():
        cap = cv2.VideoCapture(str(path))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        if n == frames:
            return
    tmp = path.with_suffix(".tmp.mp4")
    w = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (32, 32))
    frame = np.full((32, 32, 3), 128, np.uint8)
    for _ in range(frames):
        w.write(frame)
    w.release()
    cap = cv2.VideoCapture(str(tmp))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if n != frames:
        raise RuntimeError(f"placeholder {path}: {n} frames written, {frames} wanted")
    tmp.replace(path)


def write_legacy_pose(path: Path, xy: np.ndarray, conf: np.ndarray, cm_per_pixel: float | None,
                      corners: np.ndarray | None = None):
    """Legacy JABS pose file. xy (T, [N,] 12, 2) as x, y pixels; conf (T, [N,] 12).

    v2 (no instance axis): points, confidence. v4: plus id_mask (0 = valid) and
    instance_embed_id (1-based identity). Legacy points are stored (y, x)."""
    pts = xy[..., ::-1].astype(np.float32)
    conf = conf.astype(np.float32)
    bad = ~np.isfinite(pts).all(axis=-1)
    pts[bad] = 0
    conf[bad] = 0
    tmp = path.with_suffix(".tmp")
    with h5py.File(tmp, "w") as h5:
        g = h5.create_group("poseest")
        g.create_dataset("points", data=pts, compression="gzip")
        g.create_dataset("confidence", data=conf, compression="gzip")
        if xy.ndim == 4:
            t, n = xy.shape[:2]
            g.create_dataset("id_mask", data=np.zeros((t, n), np.uint8))
            g.create_dataset("instance_embed_id",
                             data=np.tile(np.arange(1, n + 1, dtype=np.uint32), (t, 1)))
            g.attrs["version"] = np.array([4, 0], np.uint16)
        else:
            g.attrs["version"] = np.array([2, 0], np.uint16)
        if cm_per_pixel is not None:
            g.attrs["cm_per_pixel"] = np.float32(cm_per_pixel)
            g.attrs["cm_per_pixel_source"] = "manually_set"
        if corners is not None:  # (4, 2), x, y pixels: JABS's one static object of an arena
            h5.create_dataset("static_objects/corners", data=np.asarray(corners, np.float32))
    tmp.replace(path)


def convert_to_unified(legacy: Path, unified: Path, width: int, height: int, fps: float) -> None:
    """What `jabs-pose-file convert LEGACY OUT --width --height --fps` runs."""
    from jabs.io.internal.pose_file.convert import VideoOverrides, convert_legacy

    if unified.exists():
        unified.unlink()
    convert_legacy(legacy, unified, video=VideoOverrides(width=width, height=height, fps=fps))


def map_points(points: np.ndarray, scores: np.ndarray, names: list[str], mapping: dict):
    """points (..., P, 2), scores (..., P) -> (..., 12, 2), (..., 12)."""
    shape = points.shape[:-2]
    xy = np.zeros((*shape, 12, 2), np.float32)
    cf = np.zeros((*shape, 12), np.float32)
    for j, jp in enumerate(JABS_POINTS):
        src = mapping[jp]
        if src is None:
            continue
        i = names.index(src)
        xy[..., j, :] = points[..., i, :]
        cf[..., j] = scores[..., i]
    return xy, cf


def prepare_sturman(corners: bool = False) -> dict:
    """``corners``: the open field only, its four floor corners given as JABS's static object (distances and bearings
    to corners, walls and centre): the arena knowledge JABS can use. The plus maze has no such four corners."""
    m = manifest()
    feat = WORK / ("feat_open_field_corners" if corners else "feat_sturman")
    feat.mkdir(parents=True, exist_ok=True)
    legacy_dir = WORK / "legacy"
    legacy_dir.mkdir(parents=True, exist_ok=True)
    info = {}
    for test in ("oft",) if corners else ("oft", "epm"):
        for video in m["tests"][test]:
            d = sturman_npz(test, video)
            T = len(d["time_s"])
            fps = 1.0 / float(np.median(np.diff(d["time_s"])))
            fps = round(fps, 3)
            xy, cf = map_points(d["points"][..., :2], d["points"][..., 2], STURMAN_POINTS,
                                STURMAN_MAP)
            ring = np.load(INPUTS / f"arena_{test}_{video}.npy") if corners else None
            if corners and ring.shape != (4, 2):
                raise RuntimeError(f"{video}: the floor outline has {len(ring)} corners, not four")
            legacy = legacy_dir / (f"{video}_corners_v2.h5" if corners else f"{video}_pose_est_v2.h5")
            write_legacy_pose(legacy, xy, cf, 1.0 / STURMAN_PX_PER_CM[test], ring)
            import cv2

            cap = cv2.VideoCapture(str(ROOT / f"eval/data/sturman/{video}.mp4"))
            w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            n_real = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            convert_to_unified(legacy, feat / f"{video}_pose.h5", w, h, fps)
            write_placeholder_video(feat / f"{video}.mp4", T, fps)
            info[video] = {"T": T, "fps": fps, "width": w, "height": h,
                           "real_video_frames": n_real}
            print(video, info[video], flush=True)
    return info


def prepare_calms21() -> dict:
    feat = WORK / "feat_calms21"
    feat.mkdir(parents=True, exist_ok=True)
    legacy_dir = WORK / "legacy"
    legacy_dir.mkdir(parents=True, exist_ok=True)
    info = {}
    for split in ("train", "test"):
        for name in calms_files(split):
            d = np.load(CALMS / f"{name}.npz")
            kp = d["keypoints"]  # (T, mouse, xy, point)
            T = kp.shape[0]
            pts = np.transpose(kp, (0, 1, 3, 2))  # (T, mouse, point, xy)
            xy, cf = map_points(pts, d["scores"], CALMS_POINTS, CALMS_MAP)
            legacy = legacy_dir / f"{name}_pose_est_v4.h5"
            write_legacy_pose(legacy, xy, cf, None)
            convert_to_unified(legacy, feat / f"{name}_pose.h5", *CALMS_SIZE, CALMS_FPS)
            write_placeholder_video(feat / f"{name}.mp4", T, CALMS_FPS)
            info[name] = {"T": T, "fps": CALMS_FPS, "nonfinite_points": int(
                (~np.isfinite(kp)).sum())}
            print(name, info[name], flush=True)
    return info


def jabs_init(project: Path) -> float:
    """`jabs-init PROJECT -p 6` (default window size, default cache format)."""
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    t0 = time.perf_counter()
    log = WORK / f"jabs_init_{project.name}.log"
    with open(log, "w", encoding="utf-8") as f:
        r = subprocess.run([str(SCRIPTS / "jabs-init.exe"), "-p", str(N_JOBS), str(project)],
                           stdout=f, stderr=subprocess.STDOUT, env=env)
    if r.returncode != 0:
        raise RuntimeError(f"jabs-init failed on {project}, see {log}")
    return time.perf_counter() - t0


def cmd_prepare(which: str) -> None:
    out = {}
    p = WORK / "prepare.json"
    if p.exists():
        out = json.loads(p.read_text())
    if which in ("sturman", "all"):
        t0 = time.perf_counter()
        out["sturman_videos"] = prepare_sturman()
        out["sturman_pose_seconds"] = time.perf_counter() - t0
        out["sturman_jabs_init_seconds"] = jabs_init(WORK / "feat_sturman")
        p.write_text(json.dumps(out, indent=1))
    if which == "corners":
        prepare_sturman(corners=True)
        out["corners_jabs_init_seconds"] = jabs_init(WORK / "feat_open_field_corners")
        p.write_text(json.dumps(out, indent=1))
    if which in ("calms21", "all"):
        t0 = time.perf_counter()
        out["calms21_videos"] = prepare_calms21()
        out["calms21_pose_seconds"] = time.perf_counter() - t0
        out["calms21_jabs_init_seconds"] = jabs_init(WORK / "feat_calms21")
        p.write_text(json.dumps(out, indent=1))


# --------------------------------------------------------------------------- projects and labels

def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Inclusive (start, end) of each run of True."""
    m = np.concatenate([[False], mask.astype(bool), [False]])
    d = np.flatnonzero(np.diff(m.astype(np.int8)))
    return [(int(a), int(b) - 1) for a, b in zip(d[::2], d[1::2], strict=True)]


def link(src: Path, dst: Path) -> None:
    if dst.exists():
        dst.unlink()
    os.link(src, dst)


def make_training_project(proj: Path, feat: Path, videos: list[str], behaviours: list[str],
                          labels_of) -> dict:
    """A JABS project holding the training videos and their labels.

    labels_of(video) -> {identity: {behaviour: (behaviour_mask, labelled_mask)}}.
    Returns labelled frame counts per behaviour: [behaviour frames, not-behaviour frames]."""
    from jabs.project import Project
    from jabs.project.video_labels import VideoLabels

    if proj.exists():
        shutil.rmtree(proj)
    (proj / "jabs").mkdir(parents=True)
    for v in videos:
        link(feat / f"{v}.mp4", proj / f"{v}.mp4")
        link(feat / f"{v}_pose.h5", proj / f"{v}_pose.h5")
    # the features computed once by jabs-init in the feature project
    subprocess.run(["cmd", "/c", "mklink", "/J", str(proj / "jabs" / "features"),
                    str(feat / "jabs" / "features")], check=True, capture_output=True)
    project = Project(proj, enable_session_tracker=False)
    sm = project.settings_manager
    # behaviours from the copied feature project's project.json are not wanted
    for b in list(sm.behavior_names):
        sm.remove_behavior(b)
    for b in behaviours:
        sm.save_behavior(b, {})  # as the GUI adds a behaviour: a copy of the project defaults
    counts = {b: [0, 0] for b in behaviours}
    for v in videos:
        vpath = proj / f"{v}.mp4"
        with project.load_pose_est(vpath) as pose:
            vl = VideoLabels(f"{v}.mp4", pose.num_frames)
            for ident, per_b in labels_of(v).items():
                for b, (pos, lab) in per_b.items():
                    track = vl.get_track_labels(str(ident), b)
                    for s, e in runs(pos & lab):
                        track.label_behavior(s, e)
                    for s, e in runs(~pos & lab):
                        track.label_not_behavior(s, e)
                    counts[b][0] += int((pos & lab).sum())
                    counts[b][1] += int((~pos & lab).sum())
            project.save_annotations(vl, pose)
    return counts


def export_and_train(proj: Path, behaviour: str, out: Path):
    """`jabs-cli export-training PROJ --behavior B --classifier random_forest --outfile F`, then
    `jabs-classify train F CLF --n-jobs 6`. Returns (classifier, seconds export, seconds train)."""
    from jabs.scripts.classify import train
    from jabs.scripts.cli.cli import cli

    out.mkdir(parents=True, exist_ok=True)
    training = out / f"{behaviour}_training.h5"
    t0 = time.perf_counter()
    cli.main(["export-training", str(proj), "--behavior", behaviour, "--classifier",
              "random_forest", "--outfile", str(training)], standalone_mode=False)
    t1 = time.perf_counter()
    clf = train(training, n_jobs=N_JOBS)
    clf.save(out / f"{behaviour}.pickle")
    t2 = time.perf_counter()
    training.unlink()
    return clf, t1 - t0, t2 - t1


class VaryingColumnsForest:
    """A fitted forest that was given only the features that vary in its training videos, answering as if it
    had been given all of them (see lean_train, ``drop_constant``)."""

    def __init__(self, model, columns: np.ndarray, names: list[str]) -> None:
        self.model, self.columns = model, columns
        self.classes_ = model.classes_
        self.n_features_in_ = len(names)
        self.feature_names_in_ = np.array(names, dtype=object)

    def _kept(self, x):
        return (x.to_numpy(np.float32) if hasattr(x, "to_numpy") else np.asarray(x, np.float32))[:, self.columns]

    def predict(self, x, **_):
        return self.model.predict(self._kept(x))

    def predict_proba(self, x, **_):
        return self.model.predict_proba(self._kept(x))


_MATRIX: dict = {}  # the last training matrix built with drop_constant (CalMS21's behaviours share every row)


def varying_matrix(jobs: list[dict], n_rows: int):
    """The training matrix without the features that never vary in it, and its labels: (X, columns, names, y).
    A feature that needs a point the data lack is 0 on every row (two thirds of them on CalMS21, which has no paws,
    no centre of the spine and no tail): no tree can split on it."""
    from jabs.project.parallel_workers import collect_binary_labeled_features

    def cleaned(job):
        res = collect_binary_labeled_features(job)
        for pf, w, lv in zip(res["per_frame"], res["window"], res["labels"], strict=True):
            names = sorted(pf.columns), sorted(w.columns)
            chunk = np.concatenate([pf[names[0]].to_numpy(np.float32), w[names[1]].to_numpy(np.float32)], axis=1)
            yield names[0] + names[1], np.nan_to_num(chunk, copy=False, nan=0.0, posinf=0.0, neginf=0.0), lv

    y = np.empty(n_rows, np.int8)
    names, lo, hi, r = None, None, None, 0
    for job in jobs:  # which features vary, and the labels
        for nm, chunk, lv in cleaned(job):
            if names is None:
                names, lo, hi = nm, chunk.min(0), chunk.max(0)
            elif nm != names:
                raise RuntimeError("feature columns differ between videos")
            lo, hi = np.minimum(lo, chunk.min(0)), np.maximum(hi, chunk.max(0))
            y[r:r + len(lv)] = lv
            r += len(lv)
    if r != n_rows:
        raise RuntimeError(f"{r} rows collected, {n_rows} expected")
    key = (tuple(str(j.get("video", j)) for j in jobs), n_rows)
    if key in _MATRIX:
        return (*_MATRIX[key], y)
    _MATRIX.clear()  # never two matrices in memory
    columns = np.flatnonzero(lo != hi)
    print(f"{len(columns)} of {len(names)} features vary; matrix {n_rows * len(columns) * 4 / 1e9:.1f} GB", flush=True)
    x, r = np.empty((n_rows, len(columns)), np.float32, order="F"), 0
    for job in jobs:
        for _, chunk, lv in cleaned(job):
            x[r:r + len(lv)] = chunk[:, columns]
            r += len(lv)
    _MATRIX[key] = (x, columns, names)
    return x, columns, names, y


def lean_train(proj: Path, behaviour: str, out: Path, drop_constant: bool = False):
    """The same classifier as export_and_train, built with a quarter of the memory.

    export-training + train holds the labelled features four times over (the per-video frames,
    their concatenation, the frame read back from the h5 file, combine_data and clean_features
    copies): 3 GB for four plus-maze videos, about 13 GB for 19 open-field videos, more for
    CalMS21, which the 16 GB machine cannot hold. This builds the identical training matrix once:
    JABS's own worker (`collect_binary_labeled_features`, what export-training calls per video)
    gives each video's labelled rows; the columns are put in the order the training file gives
    them (per-frame then window features, each sorted by name, as h5py lists datasets), cast to
    float32 and cleaned as `clean_features` does for a random forest (NaN and inf to 0); the
    forest is JABS's own factory (`RandomForestClassifier(n_jobs, random_state=11221979)`, the
    seed export-training writes); the fitted model goes into a JABS `Classifier` so that
    `classify_pose` predicts with it unchanged. Checked bit-identical with export_and_train on
    the lovo_epm EPM_2 fold (`verify`).

    ``drop_constant`` (CalMS21): features that never vary in the training videos are left out of the matrix. The
    forest's default looks at sqrt(all features) per split and counts the empty ones among them, so it is told to look
    at that number times the share that vary: the same number of useful features per split on average, not
    the same draws. The trees differ as with another seed (checked on the plus maze, notes.md)."""
    import jabs.feature_extraction as fe
    from jabs.classifier import Classifier
    from jabs.core.constants import FINAL_TRAIN_SEED
    from jabs.core.enums import ClassifierType
    from jabs.project import Project
    from jabs.project.parallel_workers import (
        _open_pose_and_labels,
        collect_binary_labeled_features,
    )
    from jabs.project.track_labels import TrackLabels

    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    project = Project(proj, enable_session_tracker=False)
    settings = project.settings_manager.get_behavior(behaviour)
    videos = project._usable(list(project.video_manager.videos))
    jobs = [{**project._build_feature_load_job_base(v, settings), "behavior_name": behaviour}
            for v in videos]
    # pass 1: labelled rows per video (as the worker selects them)
    n_rows = 0
    for job in jobs:
        pose, lab = _open_pose_and_labels(job)
        if lab is None:
            continue
        for i in pose.identities:
            lv = lab.get_track_labels(str(i), behaviour).labels_masked_to_identity(
                pose.identity_mask(i))
            n_rows += int((lv != TrackLabels.Label.NONE).sum())
    X = None
    y = np.empty(n_rows, np.int8)
    names = None
    r = 0
    columns = None
    if drop_constant:
        X, columns, names, y = varying_matrix(jobs, n_rows)
        r = n_rows
    for job in [] if drop_constant else jobs:
        res = collect_binary_labeled_features(job)
        for pf, w, lv in zip(res["per_frame"], res["window"], res["labels"], strict=True):
            if names is None:
                pf_names, w_names = sorted(pf.columns), sorted(w.columns)
                names = pf_names + w_names
                # column-major, as the forest's splitter reads one feature over many rows (the
                # values, and so the forest, are the same as in row order). Held in memory: a
                # file on the USB data disk was tried for CalMS21 (7.4 GB) and was far too slow.
                X = np.empty((n_rows, len(names)), np.float32, order="F")
            elif sorted(pf.columns) != pf_names or sorted(w.columns) != w_names:
                raise RuntimeError("feature columns differ between videos")
            k = len(lv)
            chunk = np.concatenate([pf[pf_names].to_numpy(np.float32),
                                    w[w_names].to_numpy(np.float32)], axis=1)
            np.nan_to_num(chunk, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
            X[r:r + k] = chunk
            y[r:r + k] = lv
            r += k
        del res
    if r != n_rows:
        raise RuntimeError(f"{r} rows collected, {n_rows} expected")
    t1 = time.perf_counter()
    clf = Classifier(n_jobs=N_JOBS)
    clf.behavior_name = behaviour
    clf.set_dict_settings(settings)
    clf._apply_training_file_classifier_type(ClassifierType.RANDOM_FOREST, None)
    model = clf._create_classifier(random_seed=FINAL_TRAIN_SEED)
    if columns is not None:
        model.set_params(max_features=max(1, round(np.sqrt(len(names)) * len(columns) / len(names))))
        model = VaryingColumnsForest(model.fit(X, y), columns, names)
    else:
        model.fit(X, y)
    model.feature_names_in_ = np.array(names, dtype=object)
    clf._classifier = model
    clf._feature_names = names
    clf._feature_version = fe.FEATURE_VERSION
    clf.reset_persistence_identity()
    if columns is None:
        clf.save(out / f"{behaviour}.pickle")
    t2 = time.perf_counter()
    del X, model
    return clf, t1 - t0, t2 - t1


def classify(clf, feat: Path, video: str, behaviour: str, out: Path, identity: int, T: int):
    """`jabs-classify classify --classifier CLF --input-pose POSE --out-dir OUT
    --feature-dir FEAT/jabs/features --n-jobs 6`; returns (bool, p_behaviour, seconds)."""
    from jabs.scripts.classify import classify_pose

    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    pose = feat / f"{video}_pose.h5"
    t0 = time.perf_counter()
    classify_pose(clf, pose, out, behaviour, feature_dir=str(feat / "jabs" / "features"),
                  cache_window=True)
    sec = time.perf_counter() - t0
    with h5py.File(out / f"{video}_behavior.h5", "r") as h5:
        g = h5["predictions"][behaviour]
        pred = g["predicted_class"][identity]
        conf = g["probabilities"][identity].astype(np.float32)
    if len(pred) != T:
        raise RuntimeError(f"{video}: JABS gave {len(pred)} frames, input has {T}")
    p = np.where(pred == 1, conf, 1.0 - conf).astype(np.float32)
    p[pred < 0] = np.nan
    return pred == 1, p, sec


# --------------------------------------------------------------------------- protocols

def sturman_labels(behaviours):
    def labels_of(video):
        d = sturman_npz(sturman_test_of(video), video)
        lab = d["labelled"].astype(bool)
        return {0: {b: (d[f"label_{b}"].astype(bool), lab) for b in behaviours}}
    return labels_of


def calms_labels(behaviours):
    def labels_of(name):
        ann = np.load(CALMS / f"{name}.npz")["annotations"]
        lab = np.ones(len(ann), bool)
        return {0: {b: (ann == CALMS_BEHAVIOURS[b], lab) for b in behaviours}}
    return labels_of


WORK_RUNS = "runs"


def run_fold(tag: str, feat: Path, train_videos, test_videos, behaviours, labels_of, T_of,
             identity=0) -> dict:
    """Train one classifier per behaviour on train_videos, predict test_videos.

    Writes preds/jabs/<tag>/<video>.npz. Test labels are never read here."""
    work = WORK / WORK_RUNS / tag
    proj = work / "project"
    rec = {"train": list(train_videos), "test": list(test_videos), "behaviours": {}}
    t0 = time.perf_counter()
    counts = make_training_project(proj, feat, list(train_videos), behaviours, labels_of)
    rec["project_seconds"] = time.perf_counter() - t0
    results = {v: {} for v in test_videos}
    for b in behaviours:
        br = {"labelled_frames": counts[b]}
        if min(counts[b]) < MIN_LABELS:
            br["trained"] = False
            br["reason"] = (f"fewer than {MIN_LABELS} labelled frames of one class "
                            f"(behaviour {counts[b][0]}, not {counts[b][1]}): JABS will not train")
            for v in test_videos:
                T = T_of(v)
                results[v][b] = np.zeros(T, bool)
                results[v][f"p_{b}"] = np.full(T, np.nan, np.float32)
            rec["behaviours"][b] = br
            print(tag, b, "NOT TRAINED", counts[b], flush=True)
            continue
        if TRAINER == "cli":
            clf, s_exp, s_train = export_and_train(proj, b, work / "classifiers")
        else:
            clf, s_exp, s_train = lean_train(proj, b, work / "classifiers", drop_constant=TRAINER == "varying")
        br.update(trained=True, trainer=TRAINER, train_seconds=s_train, predict_seconds={},
                  **{("export_seconds" if TRAINER == "cli" else "collect_seconds"): s_exp})
        for v in test_videos:
            pred, p, sec = classify(clf, feat, v, b, work / "classify" / b / v, identity, T_of(v))
            results[v][b] = pred
            results[v][f"p_{b}"] = p
            br["predict_seconds"][v] = sec
            br.setdefault("predicted_true_share", {})[v] = float(pred.mean())
        rec["behaviours"][b] = br
        print(tag, b, f"export {s_exp:.0f}s train {s_train:.0f}s", flush=True)
    out = PREDS / tag
    out.mkdir(parents=True, exist_ok=True)
    for v, arrs in results.items():
        np.savez_compressed(out / f"{v}.npz", **arrs)
    shutil.rmtree(work / "classify", ignore_errors=True)
    rec["seconds"] = time.perf_counter() - t0
    tdir = PREDS / "_timings"
    tdir.mkdir(parents=True, exist_ok=True)
    (tdir / (tag.replace("/", "__") + ".json")).write_text(json.dumps(rec, indent=1))
    return rec


def sturman_T(video):
    return len(sturman_npz(sturman_test_of(video), video)["time_s"])


def calms_T(name):
    return len(np.load(CALMS / f"{name}.npz")["annotations"])


CORNERS = False  # run --corners: the curve's 16-video folds with the arena's corners, in preds/jabs/_corners


def protocol(name: str, only: str | None) -> None:
    if TRAINER == "varying" and name == "lovo_epm":  # the check of that route: written beside the results
        global PREDS
        PREDS = WORK / "verify" / "varying"
    m = manifest()
    feat_s = WORK / ("feat_open_field_corners" if CORNERS else "feat_sturman")
    oft, epm = m["tests"]["oft"], m["tests"]["epm"]
    beh_oft = ["Supported", "Unsupported", "Grooming"]
    beh_epm = ["Head_Dip", "Stretch", "Rearing", "Grooming"]
    if name in ("lovo_oft", "lovo_epm"):
        vids, beh = (oft, beh_oft) if name == "lovo_oft" else (epm, beh_epm)
        for v in vids:
            if only and v != only:
                continue
            if (PREDS / name / f"{v}.npz").exists() and not only:
                continue
            run_fold(f"{name}/{v}", feat_s, [x for x in vids if x != v], [v], beh,
                     sturman_labels(beh), sturman_T)
            # flatten: preds/jabs/lovo_oft/<video>.npz
            src = PREDS / name / v / f"{v}.npz"
            src.replace(PREDS / name / f"{v}.npz")
            (PREDS / name / v).rmdir()
    elif name == "curve":
        splits = json.loads((INPUTS / "curve_splits.json").read_text())
        for s in splits:
            tag = f"curve/f{s['fold']}_n{s['videos']}"
            if CORNERS and s["videos"] != 16:
                continue
            if only and tag != only:
                continue
            if (PREDS / tag).exists() and all((PREDS / tag / f"{v}.npz").exists()
                                              for v in s["test"]) and not only:
                continue
            run_fold(tag, feat_s, s["train"], s["test"], beh_oft, sturman_labels(beh_oft),
                     sturman_T)
    elif name == "transfer_oft_epm":
        run_fold(name, feat_s, oft, epm, ["Rearing", "Grooming"],
                 sturman_labels(["Rearing", "Grooming"]), sturman_T)
    elif name == "transfer_epm_oft":
        run_fold(name, feat_s, epm, oft, ["Rearing", "Grooming"],
                 sturman_labels(["Rearing", "Grooming"]), sturman_T)
    elif name == "calms21":
        beh = list(CALMS_BEHAVIOURS)
        run_fold(name, WORK / "feat_calms21", calms_files("train"), calms_files("test"), beh,
                 calms_labels(beh), calms_T, identity=0)
    else:
        raise SystemExit(f"unknown protocol {name}")


# --------------------------------------------------------------------------- settings.json

def cmd_settings() -> None:
    import jabs.feature_extraction as fe
    from jabs.classifier import classifier_utils
    from jabs.version import version_str

    prep = json.loads((WORK / "prepare.json").read_text()) if (WORK / "prepare.json").exists() \
        else {}
    proj_json = {}
    pj = WORK / "feat_sturman" / "jabs" / "project.json"
    if pj.exists():
        proj_json["sturman"] = json.loads(pj.read_text()).get("defaults")
    pj = WORK / "feat_calms21" / "jabs" / "project.json"
    if pj.exists():
        proj_json["calms21"] = json.loads(pj.read_text()).get("defaults")
    timings = {}
    for f in sorted((PREDS / "_timings").glob("*.json")):
        timings[f.stem.replace("__", "/")] = json.loads(f.read_text())
    unjudged = {}
    for f in sorted(PREDS.rglob("*.npz")):
        d = np.load(f)
        ps = [k for k in d.files if k.startswith("p_")]
        if ps:
            unjudged[f.relative_to(PREDS).as_posix()[:-4]] = int(np.isnan(d[ps[0]]).sum())
    not_run = {}
    if not (PREDS / "calms21").exists():
        not_run["calms21"] = ("training matrix 507738 x 3698 float32 = 7.4 GB did not fit in the "
                              "shared 16 GB machine's free memory; see notes.md")
    settings = {
        "not_run": not_run,
        "calms21_training": "features that never vary in the training videos left out of the matrix (--varying: two "
                            "thirds are empty, CalMS21 has no paws, spine centre or tail), features tried per split "
                            "scaled to match; checked on the plus maze against the full route (notes.md)",
        "unjudged_rows": unjudged,
        "tool": "JABS (jabs-behavior-classifier)",
        "version": version_str(),
        "feature_version": fe.FEATURE_VERSION,
        "classifier": "Random Forest (sklearn RandomForestClassifier(n_jobs=6, random_state="
                      "training_seed)), JABS's documented and GUI default; all other "
                      "sklearn parameters at their defaults (100 trees)",
        "training_route": "lean_train (JABS's feature worker, column order, cleaning, forest "
                          "factory and seed; one column-major float32 matrix in memory) instead "
                          "of jabs-cli export-training + jabs-classify train, which needs ~4x the "
                          "memory; bit-identical predictions checked on lovo_epm EPM_2 (C-order "
                          "and column-major matrices); timings: 'collect_seconds' + "
                          "'train_seconds' are this route's; the normal route on EPM_2 took "
                          "export 105-227 s + train 34-461 s per behaviour on this machine",
        "classifier_mode": "binary, one classifier per behaviour (JABS's default mode)",
        "window_size": fe.DEFAULT_WINDOW_SIZE,
        "per_behaviour_settings_used": proj_json,
        "balance_labels": False,
        "symmetric_behavior": False,
        "postprocessing": "none (jabs-classify classify writes the raw predicted class)",
        "decision": "argmax of the two class probabilities (0.5), as jabs-classify does",
        "min_labels_to_train": f"{classifier_utils.LABEL_THRESHOLD} frames of behaviour and of "
                               "not-behaviour in the training set (JABS's rule with "
                               "cross-validation off); below it no classifier, output all False",
        "cache_format": "parquet (jabs-init default)",
        "threads": {"jabs-init processes": N_JOBS, "random forest n_jobs": N_JOBS,
                    "OMP/MKL/OPENBLAS threads": 6, "gpu": "none"},
        "units": {"sturman": "cm (cm_per_pixel = 1/8.23 open field, 1/11.58 plus maze, in the "
                             "pose file; JABS then computes distances in cm)",
                  "calms21": "pixels (no scale given; JABS falls back to pixel distances)"},
        "fps": {"sturman": "from the input time_s (25), written into the unified pose file",
                "calms21": 30},
        "pose_files": {"sturman": "legacy pose_est_v2 (one mouse, no social features) "
                                  "converted with JABS's converter to <video>_pose.h5",
                       "calms21": "legacy pose_est_v4 (two identities: 0 resident, 1 intruder;"
                                  " social features on) converted to <video>_pose.h5"},
        "point_mapping": {"sturman": STURMAN_MAP, "calms21": CALMS_MAP,
                          "missing": "confidence 0, coordinate 0 (JABS reads them as no "
                                     "coordinate); JABS also treats any point with "
                                     "confidence <= 0.3 as not valid",
                          "unused_sturman": ["headcentre", "bcl", "bcr", "hipl", "hipr"],
                          "unused_calms21": ["left_hip", "right_hip"]},
        "labels": "only `labelled` rows: behaviour frames as present, the other labelled frames "
                  "as not present (identity 0; CalMS21: every frame, resident only)",
        "videos": "placeholder 32x32 grey mp4 with the input's frame count and fps (jabs-init "
                  "checks video and pose frame counts agree; nothing else reads the video)",
        "prepare": prep,
        "timings": timings,
    }
    PREDS.mkdir(parents=True, exist_ok=True)
    (PREDS / "settings.json").write_text(json.dumps(settings, indent=1, default=str))
    print("wrote", PREDS / "settings.json")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--set", default="all", choices=["sturman", "corners", "calms21", "all"])
    r = sub.add_parser("run")
    r.add_argument("protocol")
    r.add_argument("--only", default=None)
    r.add_argument("--cli", action="store_true", help="train through export-training + train")
    r.add_argument("--varying", action="store_true", help="leave out features that never vary (CalMS21: fits in memory); "
                   "with lovo_epm, the check of that route")
    sub.add_parser("settings")
    r.add_argument("--corners", action="store_true", help="the curve's 16-video folds with the arena's corners given to JABS")
    a = ap.parse_args()
    from jabs.classifier import classifier_utils
    assert classifier_utils.LABEL_THRESHOLD == MIN_LABELS
    if a.cmd == "prepare":
        cmd_prepare(a.set)
    elif a.cmd == "run":
        global TRAINER, CORNERS, PREDS, WORK_RUNS
        if a.corners:
            if a.protocol != "curve":
                raise SystemExit("--corners is for curve (each open-field video judged once, taught by 16 others)")
            CORNERS, PREDS, WORK_RUNS = True, PREDS / "_corners", "runs_corners"
        TRAINER = "cli" if a.cli else "varying" if a.varying else "lean"
        names = (["lovo_epm", "transfer_oft_epm", "transfer_epm_oft", "lovo_oft", "curve",
                  "calms21"] if a.protocol == "all" else [a.protocol])
        for n in names:
            t0 = time.perf_counter()
            protocol(n, a.only)
            print(f"== {n} done in {time.perf_counter() - t0:.0f}s", flush=True)
        if a.corners:
            base = json.loads((PREDS.parent / "settings.json").read_text())
            base["arena"] = "the floor's four corners as the pose file's static object: distances and bearings to corners, walls, centre"
            (PREDS / "settings.json").write_text(json.dumps(base, indent=1))
        else:
            cmd_settings()
    else:
        cmd_settings()


if __name__ == "__main__":
    main()
