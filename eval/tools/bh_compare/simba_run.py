# ruff: noqa: E402, I001 - thread limits are set before the imports
"""SimBA adapter for the behaviour comparison (eval/tools/bh_compare/PROTOCOL.md).

Run with SimBA's own Python:  eval/envs/simba/Scripts/python.exe eval/tools/bh_compare/simba_run.py CMD

  prepare [--set sturman|calms21|all] [--variant ud|bp8]   project, import, outlier correction, features
  run PROTOCOL [--only TAG] [--variant ud|bp8]               lovo_oft | lovo_epm | curve | transfer_oft_epm |
                                                            transfer_epm_oft | calms21 | all
  settings [--variant ud|bp8]                               write preds/simba/settings.json from the timings

The user path it reproduces (SimBA 5.6.1, its Python API, no window):
  1. Create project (ProjectConfigCreator, as the GUI's "CREATE PROJECT CONFIG"): Sturman with a
     user-defined pose configuration of its 13 points (1 animal, config code "user_defined");
     CalMS21 with SimBA's own built-in "MARS" configuration (7 points per mouse, 2 animals, code
     "user_defined"), which is exactly CalMS21's skeleton.
  2. Import DeepLabCut CSVs (import_dlc_csv_data, interpolation None, smoothing None: GUI defaults).
  3. Video parameters (logs/video_info.csv: fps, resolution, pixels per mm).
  4. Outlier correction (OutlierCorrecterMovement then OutlierCorrecterLocation, as the GUI's
     "RUN OUTLIER CORRECTION"), settings in the config.
  5. Extract features: the feature extractor SimBA picks for the pose setting
     (get_bp_config_code_class_pairs()["user_defined"] = UserDefinedFeatureExtractor).
  6. Labels appended as targets_inserted files (features + one 0/1 column per behaviour).
  7. Train single model (TrainRandomForestClassifier) per behaviour with the GUI's model settings.
  8. Run machine model (InferenceBatch, model_dict = model path, threshold, minimum bout).
Features are computed once per video in a feature project (work/<set>_<variant>/); each training run is a
separate SimBA project whose targets_inserted folder holds hard links to the training videos' files.

Variant "bp8" (Sturman only) maps Sturman's points onto SimBA's built-in "1 animal; 8 body-parts" mouse
configuration and uses its own feature extractor (ExtractFeaturesFrom8bps); written to preds/simba/_bp8/.
"""

from __future__ import annotations

import os

# at most 6 processor threads (PROTOCOL rule 8), set before numpy / sklearn / numba load
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
           "NUMBA_NUM_THREADS", "LOKY_MAX_CPU_COUNT"):
    os.environ[_v] = "6"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import gc
import configparser
import json
import shutil
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
INPUTS = ROOT / "eval/out/bh_compare/inputs"
CALMS = ROOT / "eval/data/calms21/npz"
VIDEOS = ROOT / "eval/data/sturman"
WORK = ROOT / "eval/out/bh_compare/simba_work"
PREDS_ROOT = ROOT / "eval/out/bh_compare/preds/simba"
N_JOBS = 6
SEED = 0

STURMAN_POINTS = ["nose", "headcentre", "neck", "earl", "earr", "bodycentre", "bcl", "bcr",
                  "hipl", "hipr", "tailbase", "tailcentre", "tailtip"]
STURMAN_PX_PER_MM = {"oft": 0.8231, "epm": 1.158}
STURMAN_FPS = 25.0
# SimBA's "1 animal; 8 body-parts" (bp_names.csv row 2) <- Sturman point
BP8_MAP = {"Ear_left": "earl", "Ear_right": "earr", "Nose": "nose", "Center": "bodycentre",
           "Lat_left": "bcl", "Lat_right": "bcr", "Tail_base": "tailbase", "Tail_end": "tailtip"}
# SimBA's built-in MARS configuration (bp_names.csv row 7) <- CalMS21 point index
MARS_POINTS = ["Nose", "Ear_left", "Ear_right", "Neck", "Hip_left", "Hip_right", "Tail"]
CALMS_POINTS = ["nose", "left_ear", "right_ear", "neck", "left_hip", "right_hip", "tail_base"]
CALMS_BEHAVIOURS = {"attack": 0, "investigation": 1, "mount": 2}
CALMS_FPS = 30.0
CALMS_SIZE = (1024, 570)
CALMS_PX_PER_MM = 1.0  # unknown; SimBA's features then stay in pixels (a scale only)

# Outlier correction: the tutorial (docs/Scenario1.md) runs it, choosing the criteria by hand from
# "0.7 to 1.5" (movement) and "1.5 or greater" (location); body parts nose and tail base (the
# animal's length, as in SimBA's outlier documentation), aggregation the GUI's default (median).
OUTLIER = {"movement_criterion": 1.5, "location_criterion": 1.5, "mean_or_median": "median"}
# Measured on Sturman's points (simba_work/outlier_trial_sturman_ud.txt): with these settings SimBA's movement
# corrector anchors on the first frame (DeepLabCut's first frame is garbage, likelihood ~0.01) and freezes
# points for up to 100 % of a video, and the location corrector then sets whole videos to 0. So the run uses
# SimBA's documented other path, "SKIP OUTLIER CORRECTION" (OutlierCorrectionSkipper).
OUTLIER_MODE = "skip"

# Train model settings: SimBA's "MACHINE MODEL SETTINGS" window as it opens (machine_model_settings_ui.py),
# except the under-sampling the tutorial asks for ("Use random undersample"; ratio box default 1.0).
MODEL_SETTINGS = {
    "model_to_run": "RF",
    "rf_n_estimators": "2000",
    "rf_max_features": "sqrt",
    "rf_criterion": "gini",
    "train_test_size": "0.2",
    "train_test_split_type": "FRAMES",
    "rf_min_sample_leaf": "1",
    "under_sample_setting": "random undersample",
    "under_sample_ratio": "1.0",
    "over_sample_setting": "None",
    "over_sample_ratio": "1.0",
    "class_weights": "None",
    "rf_max_depth": "None",
    "generate_precision_recall_curves": "yes",  # SimBA's own PR curve, read for the threshold
    "generate_rf_model_meta_data_file": "yes",
}
MIN_BOUT_MS = 0  # SimBA's config default ("None" -> no bout filter); no SimBA tool chooses it from data
# SimBA's 2000 fully grown trees take ~16 bytes per training row per tree (measured: 840 MB for 26,204 rows).
# A forest that would not fit in this 16 GB machine's free memory is trained as parts with different seeds
# on the same sampled training set and its probabilities averaged: a random forest's probability IS the mean
# of its trees', so this is the same model, held in memory a part at a time.
BYTES_PER_ROW_TREE = 20
MAX_FOREST_BYTES = float(os.environ.get("SIMBA_MAX_FOREST_BYTES", 1.6e9))


def manifest() -> dict:
    return json.loads((INPUTS / "manifest.json").read_text())


def preds_dir(variant: str) -> Path:
    return PREDS_ROOT if variant == "ud" else PREDS_ROOT / f"_{variant}"


def limit_threads():
    """SimBA hard-codes n_jobs=-1 for the forest and all cores for its process pools: cap at 6."""
    import simba.mixins.train_model_mixin as tmm
    import simba.utils.read_write as rw

    def find_core_cnt():
        return N_JOBS, 1

    for mod in list(sys.modules.values()):
        if mod is not None and getattr(mod, "__name__", "").startswith("simba") and hasattr(mod, "find_core_cnt"):
            mod.find_core_cnt = find_core_cnt
    rw.find_core_cnt = find_core_cnt
    orig_define = tmm.TrainModelMixin.clf_define

    def clf_define(self, *a, **k):
        k["n_jobs"] = N_JOBS
        return orig_define(self, *a, **k)

    tmm.TrainModelMixin.clf_define = clf_define
    orig_read = tmm.TrainModelMixin.read_pickle

    def read_pickle(self, file_path):
        clf = orig_read(self, file_path)
        if hasattr(clf, "n_jobs"):
            clf.n_jobs = N_JOBS
        return clf

    tmm.TrainModelMixin.read_pickle = read_pickle


# ---------------------------------------------------------------- inputs

def sturman_test_of(video: str) -> str:
    return "oft" if video.startswith("OFT") else "epm"


def sturman_npz(video: str):
    return np.load(INPUTS / f"sturman_{sturman_test_of(video)}_{video}.npz")


def calms_files(split: str) -> list[str]:
    return sorted(p.stem for p in CALMS.glob(f"{split}__*.npz"))


def dlc_csv(path: Path, names: list[str], xyp: np.ndarray):
    """DeepLabCut single-animal CSV: 3 header rows (scorer, bodyparts, coords), x y likelihood per point."""
    T, P, _ = xyp.shape
    cols = pd.MultiIndex.from_tuples([("DLC_scorer", n, c) for n in names for c in ("x", "y", "likelihood")],
                                     names=["scorer", "bodyparts", "coords"])
    df = pd.DataFrame(xyp.reshape(T, P * 3).astype(np.float64), columns=cols)
    df.to_csv(path)


def set_videos(set_name: str) -> list[str]:
    if set_name == "sturman":
        m = manifest()
        return m["tests"]["oft"] + m["tests"]["epm"]
    return calms_files("train") + calms_files("test")


def video_T(set_name: str, video: str) -> int:
    if set_name == "sturman":
        return len(sturman_npz(video)["time_s"])
    return len(np.load(CALMS / f"{video}.npz")["annotations"])


def pose_for(set_name: str, variant: str, video: str) -> tuple[list[str], np.ndarray]:
    if set_name == "sturman":
        pts = sturman_npz(video)["points"]  # (T, 13, 3)
        if variant == "ud":
            return STURMAN_POINTS, pts
        idx = [STURMAN_POINTS.index(BP8_MAP[n]) for n in BP8_MAP]
        return list(BP8_MAP), pts[:, idx]
    d = np.load(CALMS / f"{video}.npz")
    kp, sc = d["keypoints"], d["scores"]  # (T, mouse, xy, 7), (T, mouse, 7)
    names, arrs = [], []
    for m in range(2):
        for i, n in enumerate(MARS_POINTS):
            names.append(f"{n}_{m + 1}")
            arrs.append(np.stack([kp[:, m, 0, i], kp[:, m, 1, i], sc[:, m, i]], axis=1))
    return names, np.stack(arrs, axis=1)


# ---------------------------------------------------------------- feature project

def feat_project(set_name: str, variant: str) -> Path:
    return WORK / f"{set_name}_{variant}"


def config_path(project: Path) -> Path:
    return project / "project_folder" / "project_config.ini"


def all_targets(set_name: str) -> list[str]:
    if set_name == "sturman":
        return ["Supported", "Unsupported", "Grooming", "Rearing", "Head_Dip", "Stretch"]
    return list(CALMS_BEHAVIOURS)


def create_project(parent: Path, name: str, set_name: str, variant: str, targets: list[str]) -> Path:
    from simba.utils.config_creator import ProjectConfigCreator
    if set_name == "sturman" and variant == "ud":
        code, idx, animals = "user_defined", 0, 1
    elif set_name == "sturman" and variant == "bp8":
        code, idx, animals = "8", 2, 1
    else:  # SimBA's built-in MARS configuration
        code, idx, animals = "user_defined", 7, 2
    parent.mkdir(parents=True, exist_ok=True)
    ProjectConfigCreator(project_path=str(parent), project_name=name, target_list=targets,
                         pose_estimation_bp_cnt=code, body_part_config_idx=idx, animal_cnt=animals,
                         file_type="csv")
    proj = parent / name
    if set_name == "sturman" and variant == "ud":
        # what the GUI's "CREATE POSE CONFIG" leaves in the project: the user's body-part names
        bp_file = proj / "project_folder/logs/measures/pose_configs/bp_names/project_bp_names.csv"
        bp_file.write_text("".join(n + "\n" for n in STURMAN_POINTS))
    return proj


def write_video_info(project: Path, set_name: str, videos: list[str]):
    import cv2
    rows = []
    for v in videos:
        if set_name == "sturman":
            cap = cv2.VideoCapture(str(VIDEOS / f"{v}.mp4"))
            w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()
            ppm = STURMAN_PX_PER_MM[sturman_test_of(v)]
            rows.append([v, STURMAN_FPS, w, h, 0.0, ppm])
        else:
            rows.append([v, CALMS_FPS, CALMS_SIZE[0], CALMS_SIZE[1], 0.0, CALMS_PX_PER_MM])
    df = pd.DataFrame(rows, columns=["Video", "fps", "Resolution_width", "Resolution_height",
                                     "Distance_in_mm", "pixels/mm"])
    df.to_csv(project / "project_folder/logs/video_info.csv")


def write_outlier_settings(cfg_file: Path, set_name: str, variant: str):
    cfg = configparser.ConfigParser(allow_no_value=True)
    cfg.read(cfg_file)
    s = "Outlier settings"
    cfg.set(s, "movement_criterion", str(OUTLIER["movement_criterion"]))
    cfg.set(s, "location_criterion", str(OUTLIER["location_criterion"]))
    cfg.set(s, "mean_or_median", OUTLIER["mean_or_median"])
    if set_name == "sturman":
        pair = ("nose", "tailbase") if variant == "ud" else ("Nose", "Tail_base")
        animals = {"animal_1": pair}
    else:
        animals = {"animal_1": ("Nose_1", "Tail_1"), "animal_2": ("Nose_2", "Tail_2")}
    for a, (b1, b2) in animals.items():
        for kind in ("movement", "location"):
            cfg.set(s, f"{kind}_bodypart1_{a}", b1)
            cfg.set(s, f"{kind}_bodypart2_{a}", b2)
    with open(cfg_file, "w") as f:
        cfg.write(f)


def prepare(set_name: str, variant: str):
    from simba.pose_importers.dlc_importer_csv import import_dlc_csv_data
    from simba.outlier_tools.outlier_corrector_location import OutlierCorrecterLocation
    from simba.outlier_tools.outlier_corrector_movement import OutlierCorrecterMovement
    from simba.utils.lookups import get_bp_config_code_class_pairs
    limit_threads()
    proj = feat_project(set_name, variant)
    timings = {}
    videos = set_videos(set_name)
    if not config_path(proj).exists():
        create_project(WORK, proj.name, set_name, variant, all_targets(set_name))
    cfg = config_path(proj)
    feat_dir = proj / "project_folder/csv/features_extracted"
    if len(list(feat_dir.glob("*.csv"))) == len(videos):
        print("features exist", proj)
        return
    # 1. DeepLabCut CSVs and import
    csv_dir = WORK / f"{set_name}_{variant}_dlc_csv"
    csv_dir.mkdir(parents=True, exist_ok=True)
    for v in videos:
        if not (csv_dir / f"{v}.csv").exists():
            names, xyp = pose_for(set_name, variant, v)
            dlc_csv(csv_dir / f"{v}.csv", names, xyp)
    t0 = time.perf_counter()
    if not list((proj / "project_folder/csv/input_csv").glob("*.csv")):
        import_dlc_csv_data(config_path=str(cfg), data_path=str(csv_dir), interpolation_settings=None,
                            smoothing_settings=None)
    timings["import_s"] = time.perf_counter() - t0
    write_video_info(proj, set_name, videos)
    write_outlier_settings(cfg, set_name, variant)
    t0 = time.perf_counter()
    if OUTLIER_MODE == "skip":
        from simba.outlier_tools.skip_outlier_correction import OutlierCorrectionSkipper
        OutlierCorrectionSkipper(config_path=str(cfg)).run()
    else:
        OutlierCorrecterMovement(config_path=str(cfg)).run()
        OutlierCorrecterLocation(config_path=str(cfg)).run()
    timings["outlier_s"] = time.perf_counter() - t0
    timings["outlier_mode"] = OUTLIER_MODE
    # 5. the GUI's feature extraction dispatch (SimBA.py: feature_extractor_classes[pose_setting])
    c = configparser.ConfigParser(allow_no_value=True)
    c.read(cfg)
    pose_setting = c.get("create ensemble settings", "pose_estimation_body_parts")
    animal_cnt = int(c.get("General settings", "animal_no"))
    classes = get_bp_config_code_class_pairs()
    cls = classes[pose_setting]
    if isinstance(cls, dict):
        cls = cls[animal_cnt]
    t0 = time.perf_counter()
    cls(config_path=str(cfg)).run()
    timings["features_s"] = time.perf_counter() - t0
    timings["feature_extractor"] = cls.__name__
    timings["videos"] = len(videos)
    # every feature file has T rows
    bad = []
    for v in videos:
        n = sum(1 for _ in open(feat_dir / f"{v}.csv")) - 1
        if n != video_T(set_name, v):
            bad.append((v, n, video_T(set_name, v)))
    timings["row_mismatch"] = bad
    (proj / "prepare_timings.json").write_text(json.dumps(timings, indent=1))
    print("prepared", proj, timings)


# ---------------------------------------------------------------- labels (targets_inserted)

def labels_for(set_name: str, video: str, behaviours: list[str]) -> tuple[dict, np.ndarray]:
    """Per-frame 0/1 per behaviour, and which rows are labelled (Sturman's stretch; CalMS21 all)."""
    if set_name == "sturman":
        d = sturman_npz(video)
        return {b: d[f"label_{b}"].astype(np.int8) for b in behaviours}, d["labelled"].astype(bool)
    a = np.load(CALMS / f"{video}.npz")["annotations"]
    return {b: (a == CALMS_BEHAVIOURS[b]).astype(np.int8) for b in behaviours}, np.ones(len(a), bool)


def targets_file(set_name: str, variant: str, video: str, behaviours: list[str]) -> Path:
    """features_extracted + behaviour columns, rows outside the people's stretch dropped (unknown label)."""
    pool = WORK / f"{set_name}_{variant}_targets" / "_".join(behaviours)
    pool.mkdir(parents=True, exist_ok=True)
    out = pool / f"{video}.csv"
    if out.exists():
        return out
    feat = pd.read_csv(feat_project(set_name, variant) / "project_folder/csv/features_extracted" / f"{video}.csv",
                       index_col=0)
    labs, keep = labels_for(set_name, video, behaviours)
    if len(feat) != len(keep):
        raise RuntimeError(f"{video}: features {len(feat)} rows, labels {len(keep)}")
    for b in behaviours:
        feat[b] = labs[b]
    feat = feat[keep]
    tmp = out.with_suffix(".tmp")
    feat.to_csv(tmp)
    os.replace(tmp, out)
    return out


# ---------------------------------------------------------------- one training + prediction

def link(src: Path, dst: Path):
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def set_model_settings(cfg_file: Path, behaviour: str):
    cfg = configparser.ConfigParser(allow_no_value=True)
    cfg.read(cfg_file)
    s = "create ensemble settings"
    cfg.set(s, "classifier", behaviour)
    for k, v in MODEL_SETTINGS.items():
        cfg.set(s, k, v)
    with open(cfg_file, "w") as f:
        cfg.write(f)


def threshold_from_pr(pr_csv: Path) -> tuple[float, float]:
    """The discrimination threshold with the highest F1 on SimBA's own PR curve (its 20 % test split of
    the training videos' frames)."""
    pr = pd.read_csv(pr_csv)
    pr = pr.replace([np.inf, -np.inf], np.nan).dropna(subset=["F1"])
    i = int(pr["F1"].values.argmax())
    return float(pr["DISCRIMINATION THRESHOLDS"].values[i]), float(pr["F1"].values[i])


def train_chunked(tr, est_bytes: float, test: list[str], feat_src: Path):
    """The same steps as TrainRandomForestClassifier.run / InferenceBatch, with the forest in parts."""
    from simba.utils.read_write import read_df
    from sklearn.metrics import precision_recall_curve
    n_trees = int(MODEL_SETTINGS["rf_n_estimators"])
    parts = next(k for k in (2, 4, 5, 8, 10, 16, 20, 25, 40) if est_bytes / k <= MAX_FOREST_BYTES)
    tr.perform_sampling()  # SimBA's own split and under-sampling (numpy global seed set by the caller)
    x_vid = {}
    for v in test:  # as InferenceBatch: drop the body-part columns, float32
        x_vid[v] = tr.drop_bp_cords(df=read_df(str(feat_src / f"{v}.csv"), "csv")).astype(np.float32)
    p_test = np.zeros(len(tr.x_test))
    p_vid = {v: np.zeros(len(x)) for v, x in x_vid.items()}
    pred_s = {v: 0.0 for v in test}
    for k in range(parts):
        clf = tr.clf_define(n_estimators=n_trees // parts, max_depth=tr.rf_max_depth,
                            max_features=MODEL_SETTINGS["rf_max_features"], n_jobs=N_JOBS,
                            criterion=MODEL_SETTINGS["rf_criterion"],
                            min_samples_leaf=int(MODEL_SETTINGS["rf_min_sample_leaf"]), verbose=0,
                            class_weight=None, cuda=False)
        clf.set_params(random_state=SEED * 1000 + k)
        clf = tr.clf_fit(clf=clf, x_df=tr.x_train, y_df=tr.y_train)
        p_test += tr.clf_predict_proba(clf=clf, x_df=tr.x_test, multiclass=False, model_name="part", data_path=None)
        for v, x in x_vid.items():
            t0 = time.perf_counter()
            p_vid[v] += tr.clf_predict_proba(clf=clf, x_df=x, multiclass=False, model_name="part", data_path=None)
            pred_s[v] += time.perf_counter() - t0
        del clf
        gc.collect()
        print(f"  part {k + 1}/{parts}", flush=True)
    p_test /= parts
    # SimBA's calc_pr_curve, the same lines (including its 0.00 inserted before sklearn's thresholds)
    precision, recall, thresholds = precision_recall_curve(tr.y_test, p_test, pos_label=1)
    pr = pd.DataFrame({"PRECISION": precision, "RECALL": recall})
    pr["F1"] = 2 * (pr["RECALL"] * pr["PRECISION"]) / (pr["RECALL"] + pr["PRECISION"])
    pr["DISCRIMINATION THRESHOLDS"] = [0.0] + list(thresholds)
    pr_csv = Path(tr.eval_out_path) / f"{tr.clf_name}_pr_curve.csv"
    pr.to_csv(pr_csv, index=False)
    thr, f1 = threshold_from_pr(pr_csv)
    return thr, f1, parts, {v: p / parts for v, p in p_vid.items()}, pred_s


def run_fold(tag: str, set_name: str, variant: str, train: list[str], test: list[str], behaviours: list[str]):
    from simba.model.inference_batch import InferenceBatch
    from simba.model.train_rf import TrainRandomForestClassifier
    limit_threads()
    out = preds_dir(variant) / tag
    tdir = preds_dir(variant) / "_timings"
    tfile = tdir / (tag.replace("/", "__") + ".json")
    if tfile.exists() and all((out / f"{v}.npz").exists() for v in test):
        print("done already", tag)
        return json.loads(tfile.read_text())
    fold_dir = WORK / "runs" / variant / tag.replace("/", "__")
    if fold_dir.exists():
        shutil.rmtree(fold_dir)
    proj = create_project(fold_dir, "p", set_name, variant, behaviours)
    cfg = config_path(proj)
    shutil.copy2(feat_project(set_name, variant) / "project_folder/logs/video_info.csv",
                 proj / "project_folder/logs/video_info.csv")
    tgt = proj / "project_folder/csv/targets_inserted"
    for v in train:
        link(targets_file(set_name, variant, v, behaviours), tgt / f"{v}.csv")
    rec = {"tag": tag, "train": train, "test": test, "behaviours": behaviours, "models": {}, "predict_s": {}}
    model_dict = {}
    chunked = {}  # behaviour -> {video: probability} for forests trained in parts (see train_chunked)
    feat_src = feat_project(set_name, variant) / "project_folder/csv/features_extracted"
    for b in behaviours:
        set_model_settings(cfg, b)
        np.random.seed(SEED)  # noqa: NPY002 - SimBA sets no seed (split, under-sampling, forest); fixed here for reruns
        t0 = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tr = TrainRandomForestClassifier(config_path=str(cfg))
            n_pos = int(tr.y_df.sum())
            n_rows = int(len(tr.y_df))
            if n_pos < 2:
                rec["models"][b] = {"skipped": f"{n_pos} behaviour frames in the training videos", "rows": n_rows}
                print("skip", tag, b, n_pos)
                continue
            est_rows = 2 * min(n_pos, n_rows - n_pos) * (1 - float(MODEL_SETTINGS["train_test_size"]))
            est_bytes = est_rows * BYTES_PER_ROW_TREE * int(MODEL_SETTINGS["rf_n_estimators"])
            if est_bytes <= MAX_FOREST_BYTES:
                tr.run()
                tr.save()
                model_path = proj / "models/generated_models" / f"{b}.sav"
                pr_csv = proj / "models/generated_models/model_evaluations" / f"{b}_pr_curve.csv"
                thr, f1 = threshold_from_pr(pr_csv)
                parts = 1
            else:
                thr, f1, parts, probs, pred_s = train_chunked(tr, est_bytes, test, feat_src)
                chunked[b] = probs
                for v, s_ in pred_s.items():
                    rec["predict_s"][v] = rec["predict_s"].get(v, 0.0) + s_
        secs = time.perf_counter() - t0
        rec["models"][b] = {"train_s": secs, "rows": n_rows, "behaviour_rows": n_pos,
                            "train_rows_after_undersampling": int(len(tr.y_train)),
                            "test_split_rows": int(len(tr.y_test)),
                            "features": int(tr.x_df.shape[1]), "threshold": thr, "pr_test_f1": f1,
                            "forest_parts": parts}
        if parts > 1:
            rec["models"][b]["note"] = ("trained as parts of the 2000-tree forest (memory); train_s includes "
                                        "predicting the held-out videos with each part")
        else:
            model_dict[b] = {"model_path": str(model_path), "threshold": thr, "minimum_bout_length": MIN_BOUT_MS}
        print(f"trained {tag} {b}: {secs:.0f} s, {parts} part(s), threshold {thr:.3f} "
              f"(F1 on SimBA's split {f1:.3f})", flush=True)
        del tr
        gc.collect()
    out.mkdir(parents=True, exist_ok=True)
    for v in test:
        T = video_T(set_name, v)
        arrs = {}
        if model_dict:
            vin = fold_dir / "predict_in" / v
            vout = fold_dir / "predict_out" / v
            vin.mkdir(parents=True, exist_ok=True)
            vout.mkdir(parents=True, exist_ok=True)
            link(feat_src / f"{v}.csv", vin / f"{v}.csv")
            t0 = time.perf_counter()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                InferenceBatch(config_path=str(cfg), features_dir=str(vin), save_dir=str(vout),
                               model_dict=model_dict, verbose=False).run()
            rec["predict_s"][v] = rec["predict_s"].get(v, 0.0) + time.perf_counter() - t0
            res = pd.read_csv(vout / f"{v}.csv", index_col=0)
            if len(res) != T:
                raise RuntimeError(f"{tag} {v}: SimBA output {len(res)} rows, input {T}")
        for b in behaviours:
            if b in model_dict:
                arrs[b] = res[b].values.astype(bool)
                arrs[f"p_{b}"] = res[f"Probability_{b}"].values.astype(np.float32)
            elif b in chunked:
                pv = chunked[b][v]
                if len(pv) != T:
                    raise RuntimeError(f"{tag} {v}: {len(pv)} rows, input {T}")
                arrs[b] = pv > rec["models"][b]["threshold"]  # InferenceBatch: probability > threshold
                arrs[f"p_{b}"] = pv.astype(np.float32)
            else:
                arrs[b] = np.zeros(T, bool)
                arrs[f"p_{b}"] = np.full(T, np.nan, np.float32)
            assert len(arrs[b]) == T
        np.savez_compressed(out / f"{v}.npz", **arrs)
    shutil.rmtree(fold_dir / "predict_out", ignore_errors=True)
    shutil.rmtree(fold_dir / "predict_in", ignore_errors=True)
    # the models are large (2000 trees); keep only the record and the PR curves
    for sav in (proj / "models/generated_models").glob("*.sav"):
        rec["models"].get(sav.stem, {})["model_bytes"] = sav.stat().st_size
        sav.unlink()
    tdir.mkdir(parents=True, exist_ok=True)
    tfile.write_text(json.dumps(rec, indent=1))
    return rec


def run_protocol(name: str, variant: str, only: str | None):
    m = manifest()
    oft, epm = m["tests"]["oft"], m["tests"]["epm"]
    beh_oft = ["Supported", "Unsupported", "Grooming"]
    beh_epm = ["Head_Dip", "Stretch", "Rearing", "Grooming"]
    jobs = []
    if name == "lovo_oft":
        jobs = [("lovo_oft", "sturman", [x for x in oft if x != v], [v], beh_oft) for v in oft]
    elif name == "lovo_epm":
        jobs = [("lovo_epm", "sturman", [x for x in epm if x != v], [v], beh_epm) for v in epm]
    elif name == "curve":
        for s in json.loads((INPUTS / "curve_splits.json").read_text()):
            jobs.append((f"curve/f{s['fold']}_n{s['videos']}", "sturman", s["train"], s["test"], beh_oft))
    elif name == "transfer_oft_epm":
        jobs = [("transfer_oft_epm", "sturman", oft, epm, ["Rearing", "Grooming"])]
    elif name == "transfer_epm_oft":
        jobs = [("transfer_epm_oft", "sturman", epm, oft, ["Rearing", "Grooming"])]
    elif name == "calms21":
        if variant != "ud":
            return
        jobs = [("calms21", "calms21", calms_files("train"), calms_files("test"), list(CALMS_BEHAVIOURS))]
    else:
        raise SystemExit(f"unknown protocol {name}")
    for tag, set_name, train, test, behs in jobs:
        # lovo folds share the protocol directory; their timing record is per held-out video
        rtag = tag if not tag.startswith("lovo") else f"{tag}"
        key = tag if not tag.startswith("lovo") else f"{tag}/{test[0]}"
        if only and only not in key:
            continue
        if tag.startswith("lovo"):
            run_lovo(tag, set_name, variant, train, test, behs)
        else:
            run_fold(rtag, set_name, variant, train, test, behs)


def run_lovo(tag, set_name, variant, train, test, behs):
    # one SimBA project per held-out video; predictions land in preds/<tag>/<video>.npz
    sub = f"{tag}__{test[0]}"
    out_final = preds_dir(variant) / tag / f"{test[0]}.npz"
    tfile = preds_dir(variant) / "_timings" / f"{sub}.json"
    if out_final.exists() and tfile.exists():
        print("done already", sub)
        return
    rec = run_fold(sub, set_name, variant, train, test, behs)
    src = preds_dir(variant) / sub / f"{test[0]}.npz"
    out_final.parent.mkdir(parents=True, exist_ok=True)
    os.replace(src, out_final)
    shutil.rmtree(preds_dir(variant) / sub, ignore_errors=True)
    return rec


# ---------------------------------------------------------------- settings.json

def write_settings(variant: str):
    from importlib.metadata import version
    import sklearn
    tdir = preds_dir(variant) / "_timings"
    recs = [json.loads(p.read_text()) for p in sorted(tdir.glob("*.json"))]
    train_s = {}
    predict_s = {}
    thresholds = {}
    for r in recs:
        for b, mrec in r["models"].items():
            if "train_s" in mrec:
                train_s[f"{r['tag']}/{b}"] = round(mrec["train_s"], 1)
                thresholds[f"{r['tag']}/{b}"] = {"threshold": mrec["threshold"], "pr_test_f1": mrec["pr_test_f1"],
                                                 "features": mrec["features"], "train_rows": mrec["rows"],
                                                 "behaviour_rows": mrec["behaviour_rows"],
                                                 "rows_after_undersampling": mrec["train_rows_after_undersampling"]}
            else:
                thresholds[f"{r['tag']}/{b}"] = mrec
        for v, s in r["predict_s"].items():
            predict_s[f"{r['tag']}/{v}"] = round(s, 2)
    prep = {}
    for s in ("sturman", "calms21"):
        f = feat_project(s, variant) / "prepare_timings.json"
        if f.exists():
            prep[s] = json.loads(f.read_text())
    ts = list(train_s.values())
    ps = list(predict_s.values())
    settings = {
        "tool": "SimBA (simba-uw-tf-dev)",
        "version": version("simba-uw-tf-dev"),
        "sklearn": sklearn.__version__,
        "variant": variant,
        "path": "SimBA's Python API in the order of its GUI and tutorial (docs/Scenario1.md): create project, "
                "import DLC CSV, video parameters, outlier correction, extract features, labels as "
                "targets_inserted files, train single model per behaviour, run machine model (InferenceBatch)",
        "pose_configuration": {
            "sturman": ("user-defined, 1 animal, Sturman's 13 points under their own names "
                        "(pose_estimation_body_parts = user_defined)") if variant == "ud" else
                       "SimBA built-in '1 animal; 8 body-parts' (pose_estimation_body_parts = 8)",
            "calms21": "SimBA built-in 'MARS' configuration, 2 animals x 7 points (user_defined code); "
                       "resident (CalMS21 mouse 0) = animal 1 (_1), intruder = animal 2 (_2)",
        },
        "mapping": {
            "sturman": ({p: p for p in STURMAN_POINTS} if variant == "ud" else BP8_MAP),
            "calms21": {f"{n}_{m+1}": f"mouse{m} {c}" for m in range(2) for n, c in zip(MARS_POINTS, CALMS_POINTS, strict=True)},
            "sturman_points_unused": ([] if variant == "ud" else
                                      [p for p in STURMAN_POINTS if p not in BP8_MAP.values()]),
        },
        "likelihood": "DeepLabCut likelihood (Sturman) / CalMS21 keypoint score, as the p column",
        "import": {"interpolation": None, "smoothing": None,
                   "note": "GUI defaults ('None'); the poses have no missing values"},
        "video_info": {"sturman_fps": STURMAN_FPS, "sturman_pixels_per_mm": STURMAN_PX_PER_MM,
                       "sturman_resolution": "read from each mp4 (open field 928x576, plus maze 1280x960)",
                       "calms21_fps": CALMS_FPS, "calms21_resolution": list(CALMS_SIZE),
                       "calms21_pixels_per_mm": f"{CALMS_PX_PER_MM} (unknown; features stay in pixels: a "
                                                "constant scale, irrelevant to a random forest)"},
        "outlier_correction": {
            "used": "SKIPPED (SimBA's 'SKIP OUTLIER CORRECTION', OutlierCorrectionSkipper)",
            "why": "the tutorial runs it with criteria chosen by hand (movement 0.7-1.5, location >= 1.5). Tried "
                   "first on Sturman with movement 1.5, location 1.5, nose/tail base, median: the movement "
                   "corrector starts from frame 0 (DeepLabCut's frame 0 has likelihood ~0.01 and scattered "
                   "points) and keeps a point frozen until it comes back near that position (in 16 of 25 videos "
                   "at least one body part frozen for >98 % of frames); the location corrector then filled "
                   "flagged frames forward from 0, setting every point of 10 of 25 videos to (0, 0) on every "
                   "frame; with a tail tip ~2 body "
                   "lengths from the nose, the nose is also a 'location outlier' on 5-40 % of frames of the "
                   "good videos. Full table: simba_work/outlier_trial_sturman_ud.txt. Skipping is SimBA's "
                   "documented choice when tracking is good; both datasets' points are a tracker's output "
                   "with no missing values.",
            "trial_settings": OUTLIER,
            "note": "SimBA multiplies the criterion by the MEAN nose-tail-base distance whatever "
                    "mean_or_median says (outlier_corrector_*.py)"},
        "feature_extractor": {s: prep.get(s, {}).get("feature_extractor") for s in ("sturman", "calms21")},
        "labels": "targets_inserted = features_extracted + one 0/1 column per behaviour of the protocol; "
                  "Sturman rows outside the stretch all three people scored dropped from the targets files "
                  "(after features were computed on the whole video); CalMS21 expert label (one column per "
                  "behaviour, 'other' = 0)",
        "classifier": "one binary random forest per behaviour (SimBA's 'train single model')",
        "model_settings": MODEL_SETTINGS,
        "model_settings_how": "the GUI's machine-model-settings defaults (2000 trees, sqrt, gini, test size "
                              "0.2, FRAMES split, min leaf 1, class weights none, no over-sampling); "
                              "under-sampling 'random undersample' at ratio 1.0 because the tutorial says "
                              "'Use random undersample' (ratio box default 1.0; the tutorial suggests "
                              "exploring ratios, not done: no labels of the training videos are held out "
                              "for that except SimBA's own frame split)",
        "seed": f"numpy global seed {SEED} before each model (SimBA sets none; its split, under-sampling and "
                "forest use numpy's global state)",
        "threshold": "per model, the discrimination threshold with the highest F1 on SimBA's own "
                     "precision-recall curve (generate_precision_recall_curves = yes), computed on SimBA's 20 % "
                     "frame test split of the TRAINING videos (natural prevalence; under-sampling is applied "
                     "to the 80 % only). The tutorial picks it by eye on a held-out video's probability plot "
                     "against its labels; this is the same choice made automatically from training data.",
        "minimum_bout_ms": MIN_BOUT_MS,
        "minimum_bout_how": "SimBA's config default (None = no bout filter); no SimBA tool chooses it from "
                            "data and the tutorial gives only an illustration (20 ms)",
        "thresholds_per_model": thresholds,
        "threads": {"random forest n_jobs": N_JOBS, "process pools (find_core_cnt patched)": N_JOBS,
                    "OMP/MKL/OPENBLAS/NUMBA/LOKY": N_JOBS, "gpu": "none (cuda off)"},
        "prepare_timings_s": prep,
        "timings": {"train_s_per_model": train_s, "predict_s_per_video": predict_s,
                    "train_s_median": float(np.median(ts)) if ts else None,
                    "train_s_total": float(np.sum(ts)) if ts else None,
                    "predict_s_median": float(np.median(ps)) if ps else None},
    }
    preds_dir(variant).mkdir(parents=True, exist_ok=True)
    (preds_dir(variant) / "settings.json").write_text(json.dumps(settings, indent=1))
    print("wrote", preds_dir(variant) / "settings.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "run", "settings"])
    ap.add_argument("protocol", nargs="?")
    ap.add_argument("--set", default="all")
    ap.add_argument("--variant", default="ud", choices=["ud", "bp8"])
    ap.add_argument("--only")
    a = ap.parse_args()
    if a.cmd == "prepare":
        sets = ["sturman", "calms21"] if a.set == "all" else [a.set]
        for s in sets:
            if s == "calms21" and a.variant != "ud":
                continue
            prepare(s, a.variant)
    elif a.cmd == "run":
        names = (["lovo_epm", "transfer_oft_epm", "transfer_epm_oft", "calms21", "lovo_oft", "curve"]
                 if a.protocol == "all" else [a.protocol])
        for n in names:
            run_protocol(n, a.variant, a.only)
    else:
        write_settings(a.variant)


if __name__ == "__main__":
    main()
