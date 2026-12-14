"""DeepOF 0.9.0's rule-based supervised annotators on Sturman (open field, plus maze) and CalMS21 test files.

Question 2 of docs/BH-COMPARE.md ("ready-made rules, no training"). Runs in DeepOF's own environment:

    eval/envs/deepof/Scripts/python.exe eval/tools/bh_compare/deepof_rules_run.py [--only oft|epm|calms21] [--video NAME]

What it does, as a DeepOF user would: writes DeepLabCut-style CSV tables with DeepOF's body-part names, builds a
`deepof.data.Project` per data set (custom body-part graph, DeepOF's default preprocessing), gives it the arena
through DeepOF's own arena-data pickle (no clicking, no segmentation model), and runs `supervised_annotation()`
with DeepOF's default parameters. The immobility annotator needs a pickled classifier that DeepOF downloads at
run time; downloads are forbidden here, so that one annotator is left out (stubbed to "not judged") and the
network is blocked for the whole run. Everything else is DeepOF's code, untouched.

Outputs: eval/out/bh_compare/preds/deepof_rules/rules_oft|rules_epm|rules_calms21/<name>.npz,
settings.json, notes.md (written by hand from the run's findings; this script writes run_log.json).
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
           "NUMBA_NUM_THREADS", "TF_NUM_INTRAOP_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "6"
os.environ["TF_NUM_INTEROP_THREADS"] = "2"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import argparse  # noqa: E402
import glob  # noqa: E402
import json  # noqa: E402
import pickle  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import socket  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402


# ---- no network at all: DeepOF must not fetch anything ------------------------------------------------------
class NetworkBlocked(RuntimeError):
    pass


def _blocked(*a, **k):  # noqa: ANN002, ANN003
    raise NetworkBlocked(f"network access attempted and blocked: {a[:2]}")


socket.socket.connect = _blocked  # type: ignore[assignment]
socket.socket.connect_ex = _blocked  # type: ignore[assignment]
socket.create_connection = _blocked  # type: ignore[assignment]

ROOT = Path(__file__).resolve().parents[3]
INPUTS = ROOT / "eval/out/bh_compare/inputs"
WORK = ROOT / "eval/out/bh_compare/deepof_work"
OUT = ROOT / "eval/out/bh_compare/preds/deepof_rules"
STURMAN_VIDEOS = ROOT / "eval/data/sturman"
CALMS21 = ROOT / "eval/data/calms21/npz"

STURMAN_POINTS = ["nose", "headcentre", "neck", "earl", "earr", "bodycentre", "bcl", "bcr", "hipl", "hipr",
                  "tailbase", "tailcentre", "tailtip"]
# Sturman -> DeepOF names (nearest anatomy). headcentre has no DeepOF counterpart and is left out.
STURMAN_MAP = {"nose": "Nose", "earl": "Left_ear", "earr": "Right_ear", "neck": "Spine_1",
               "bodycentre": "Center", "bcl": "Left_fhip", "bcr": "Right_fhip", "hipl": "Left_bhip",
               "hipr": "Right_bhip", "tailbase": "Tail_base", "tailcentre": "Tail_1", "tailtip": "Tail_tip"}
# deepof_14 without Spine_2 and Tail_2 (the data have neither): Center joins the back hips and the tail base
# directly, Tail_1 (the tail's middle) joins the tip. A custom graph is DeepOF's documented way for this.
STURMAN_GRAPH = {
    "Nose": ["Left_ear", "Right_ear"],
    "Spine_1": ["Center", "Left_ear", "Right_ear"],
    "Center": ["Left_fhip", "Right_fhip", "Left_bhip", "Right_bhip", "Tail_base"],
    "Tail_base": ["Tail_1"],
    "Tail_1": ["Tail_tip"],
}
CALMS_POINTS = ["nose", "left_ear", "right_ear", "neck", "left_hip", "right_hip", "tail_base"]
CALMS_MAP = {"nose": "Nose", "left_ear": "Left_ear", "right_ear": "Right_ear", "neck": "Spine_1",
             "left_hip": "Left_bhip", "right_hip": "Right_bhip", "tail_base": "Tail_base"}
# DeepOF's code reads "Center" directly in several annotators (activity, sniffing, sniff-arena, coordinates
# centring), so it cannot run without one: filled as 0.5*neck + 0.25*left_hip + 0.25*right_hip, likelihood the
# smallest of the three.
CALMS_GRAPH = {
    "Nose": ["Left_ear", "Right_ear"],
    "Spine_1": ["Center", "Left_ear", "Right_ear"],
    "Center": ["Left_bhip", "Right_bhip", "Tail_base"],
}
CALMS_IDS = ["R", "I"]  # R = resident (mouse 0, scored), I = intruder (mouse 1)
CALMS_FPS = 30.0
CALMS_W, CALMS_H = 1024, 570
EPM_PX_PER_CM = 11.58
OFT_SIDE_MM = 450.0


def safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "_", name)


# ---- DLC-style tables -----------------------------------------------------------------------------------------
def write_dlc_csv(path: Path, names: list[str], xy: np.ndarray, lik: np.ndarray,
                  individuals: list[str] | None = None) -> None:
    """xy (T, A, P, 2), lik (T, A, P); one animal: A = 1 and no 'individuals' row."""
    t, a, p, _ = xy.shape
    cols_ind, cols_bp, cols_c = [], [], []
    for ai in range(a):
        for pi in range(p):
            for c in ("x", "y", "likelihood"):
                cols_ind.append(individuals[ai] if individuals else "")
                cols_bp.append(names[pi])
                cols_c.append(c)
    data = np.concatenate([xy, lik[..., None]], axis=-1).reshape(t, a * p * 3)
    with open(path, "w", newline="") as f:
        f.write("scorer," + ",".join(["DLC_bhcompare"] * len(cols_bp)) + "\n")
        if individuals:
            f.write("individuals," + ",".join(cols_ind) + "\n")
        f.write("bodyparts," + ",".join(cols_bp) + "\n")
        f.write("coords," + ",".join(cols_c) + "\n")
        for i in range(t):
            f.write(str(i) + "," + ",".join("" if not np.isfinite(v) else repr(float(v)) for v in data[i]) + "\n")


def link_or_copy(src: Path, dst: Path) -> str:
    try:
        os.link(src, dst)
        return "hardlink"
    except OSError:
        shutil.copy2(src, dst)
        return "copy"


def placeholder_video(path: Path, n_frames: int, fps: float) -> None:
    """CalMS21 test files have no video; DeepOF's Project needs one file per table (frame rate, frame count).

    A tiny black mp4 (MPEG-4 part 2) with the table's frame count; DeepOF reads only its frame count here
    (frame_rate is given explicitly, the arena comes from the pickle).
    """
    import cv2

    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (32, 18))
    frame = np.zeros((18, 32, 3), np.uint8)
    for _ in range(n_frames):
        w.write(frame)
    w.release()


# ---- arena pickle in DeepOF's own format (Project.save_arena_data / load_arena_data) ------------------------
def arena_entry(poly_px: np.ndarray, first_side_mm: float) -> tuple[np.ndarray, list[float]]:
    poly_px = np.asarray(poly_px, float)
    side_px = float(np.hypot(*(poly_px[1] - poly_px[0])))
    mm_per_px = first_side_mm / side_px
    centre_mm = poly_px.mean(axis=0) * mm_per_px
    # scales: [centre x mm, centre y mm, first side px, first side mm] as in arena_utils.get_arenas
    return poly_px * mm_per_px, [float(centre_mm[0]), float(centre_mm[1]), side_px, float(first_side_mm)]


def write_arena_pickle(path: Path, arenas: dict[str, tuple[np.ndarray, list[float], tuple[int, int]]]) -> None:
    payload = {
        "roi_dicts": {k: {} for k in arenas},
        "arena_params": {k: v[0] for k, v in arenas.items()},
        "scales": {k: v[1] for k, v in arenas.items()},
        "video_resolution": {k: v[2] for k, v in arenas.items()},
    }
    with open(path, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)


# ---- DeepOF, patched only where a download or a window would happen -------------------------------------------
NO_IMMOBILITY = "immobility classifier not loaded (download refused)"
PATCH_LOG: list[str] = []


def import_deepof():
    import deepof
    import deepof.annotation_utils as au
    import deepof.data
    import deepof.utils

    deepof.data.DISPLAY_AVAILABLE = False  # no confirmation windows; default answers are taken

    def no_download(path, download_path, model_path, model_name):  # noqa: ANN001, ANN202
        PATCH_LOG.append(f"load_precompiled_model refused: {model_name} ({download_path})")
        if str(model_path).endswith(".pkl"):
            return NO_IMMOBILITY
        raise NetworkBlocked(f"DeepOF asked for {model_name}; refused")

    deepof.utils.load_precompiled_model = no_download

    def immobility_not_run(ctx, animal_id):  # noqa: ANN001, ANN202
        assert ctx.extra["immobility_estimator"] == NO_IMMOBILITY
        return np.full(len(ctx.raw_coords), np.nan)

    au.compute_immobility = immobility_not_run

    def get_arena_from_file(self, tables, arena_path=None, debug=False, test=False, load_also_rois=False):  # noqa: ANN001, ANN202
        # The branch of Project.get_arena that loads a saved arena file, without the interactive editing window
        # (get_arenas opens it for every video whenever an arena file is loaded and no ROIs are kept).
        _, arena_params, scales, video_resolution = self.load_arena_data(arena_path, load_also_rois=False)
        roi_dicts = {k: {} for k in arena_params}
        self.save_arena_data(os.path.join(self.project_path, self.project_name, "Coordinates", "arena_data.pkl"),
                             arena_params, roi_dicts, scales, video_resolution)
        return scales, arena_params, roi_dicts, video_resolution

    deepof.data.Project.get_arena = get_arena_from_file
    return deepof


def run_project(deepof, name: str, tables_dir: Path, videos_dir: Path, arena_pkl: Path, graph: dict,
                fps: float, video_scale_mm: float, animal_ids: list[str] | None) -> tuple[dict, dict]:
    from deepof.data_loading import get_dt

    proj_root = WORK / "projects"
    proj_root.mkdir(parents=True, exist_ok=True)
    if (proj_root / name).exists():
        shutil.rmtree(proj_root / name)
    timings = {}
    t0 = time.perf_counter()
    proj = deepof.data.Project(
        project_path=str(proj_root), project_name=name, video_path=str(videos_dir), table_path=str(tables_dir),
        table_format="csv", video_format=".mp4", arena="polygonal-manual", bodypart_graph=graph,
        video_scale=f"{video_scale_mm:.3f} mm", frame_rate=fps,
        animal_ids=animal_ids,
    )
    coords = proj.create(verbose=True, arena_path=str(arena_pkl), debug=False, test=False)
    timings["create_s"] = time.perf_counter() - t0
    # how much of each point DeepOF's own preprocessing left missing (outliers, likelihood < 0.75, not imputed)
    nan_after = {}
    for k in coords._tables.keys():
        t = get_dt(coords._tables, k)
        nan_after[k] = {str(bp): round(float(t[bp].isna().any(axis=1).mean()), 4)
                        for bp in t.columns.get_level_values(0).unique()}
    t1 = time.perf_counter()
    sup = coords.supervised_annotation()
    timings["supervised_annotation_s"] = time.perf_counter() - t1
    info = {"run_numba": bool(coords._run_numba), "frame_rate": coords._frame_rate,
            "supervised_parameters": coords._supervised_parameters, "animal_ids": coords._animal_ids,
            "keys": list(sup.keys()), "nan_share_after_preprocessing": nan_after}
    tabs = {k: get_dt(sup, k) for k in sup.keys()}
    return tabs, {"timings": timings, "info": info}


def save_outputs(df, keep, out_path: Path, n_rows: int) -> dict:  # noqa: ANN001
    """df: DeepOF's supervised table for one video; keep(col) -> bool."""
    assert len(df) == n_rows, f"DeepOF returned {len(df)} rows, input has {n_rows}"
    arrays, report = {}, {"nan_rows": {}}
    continuous = {"distance", "cum-distance", "speed"}
    for col in df.columns:
        if not keep(col):
            continue
        base = col.split("_")[-1] if "_" in col else col
        v = df[col].to_numpy(dtype=float)
        nnan = int(np.isnan(v).sum())
        if nnan:
            report["nan_rows"][col] = nnan
        if base in continuous:
            arrays["cont_" + safe(col)] = v.astype(np.float32)
        else:
            arrays[safe(col)] = np.nan_to_num(v, nan=0.0) > 0.5
    np.savez_compressed(out_path, **arrays)
    report["arrays"] = sorted(arrays)
    report["rate"] = {k: float(a.mean()) for k, a in arrays.items() if a.dtype == bool}
    return report


# ---- Sturman ---------------------------------------------------------------------------------------------------
def sturman(deepof, test: str, only: str | None, log: dict) -> None:
    manifest = json.loads((INPUTS / "manifest.json").read_text())
    videos = manifest["tests"][test]
    if only:
        videos = [v for v in videos if v == only]
    name = f"sturman_{test}" + (f"_{only}" if only else "")
    base = WORK / name
    if base.exists():
        shutil.rmtree(base)
    tdir, vdir = base / "tables", base / "videos"
    tdir.mkdir(parents=True)
    vdir.mkdir(parents=True)
    keep_idx = [STURMAN_POINTS.index(p) for p in STURMAN_MAP]
    names = [STURMAN_MAP[p] for p in STURMAN_MAP]
    arenas, n_rows, vid_frames, how = {}, {}, {}, {}
    fps_seen = set()
    for v in videos:
        d = np.load(INPUTS / f"sturman_{test}_{v}.npz")
        pts = d["points"][:, keep_idx, :].astype(float)
        n_rows[v] = len(pts)
        fps_seen.add(round(float(1.0 / np.median(np.diff(d["time_s"]))), 3))
        write_dlc_csv(tdir / f"{v}DLC_bhcompare.csv", names, pts[:, None, :, :2], pts[:, None, :, 2])
        how[v] = link_or_copy(STURMAN_VIDEOS / f"{v}.mp4", vdir / f"{v}.mp4")
        import cv2

        cap = cv2.VideoCapture(str(vdir / f"{v}.mp4"))
        vid_frames[v] = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        res = (int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
        cap.release()
        poly = np.load(INPUTS / f"arena_{test}_{v}.npy")
        side_px = float(np.hypot(*(poly[1] - poly[0])))
        side_mm = OFT_SIDE_MM if test == "oft" else side_px / EPM_PX_PER_CM * 10.0
        params, scales = arena_entry(poly, side_mm)
        arenas[v] = (params, scales, res)
    assert len(fps_seen) == 1, fps_seen
    fps = fps_seen.pop()
    pkl = base / "arena_data.pkl"
    write_arena_pickle(pkl, arenas)
    scale_mm = float(np.median([a[1][3] for a in arenas.values()]))
    tabs, meta = run_project(deepof, name, tdir, vdir, pkl, STURMAN_GRAPH, fps, scale_mm, None)
    out = OUT / f"rules_{test}"
    out.mkdir(parents=True, exist_ok=True)
    per = {}
    for v in videos:
        per[v] = save_outputs(tabs[v], lambda c: c not in ("immobility",), out / f"{v}.npz", n_rows[v])
        per[v].update({"rows": n_rows[v], "video_frames": vid_frames[v], "video": how[v],
                       "first_side_px": arenas[v][1][2], "first_side_mm": arenas[v][1][3],
                       "mm_per_px": arenas[v][1][3] / arenas[v][1][2]})
    log[name] = {**meta, "fps": fps, "video_scale_mm": scale_mm, "videos": per,
                 "per_video_s": meta["timings"]["supervised_annotation_s"] / len(videos)}


# ---- CalMS21 ---------------------------------------------------------------------------------------------------
def sturman_oft_mouse_length_mm() -> float:
    """Median nose to tail-base distance (mm) of Sturman's open-field mice (scale: 45 cm arena side)."""
    manifest = json.loads((INPUTS / "manifest.json").read_text())
    meds = []
    for v in manifest["tests"]["oft"]:
        d = np.load(INPUTS / f"sturman_oft_{v}.npz")["points"]
        poly = np.load(INPUTS / f"arena_oft_{v}.npy")
        mm_per_px = OFT_SIDE_MM / float(np.hypot(*(poly[1] - poly[0])))
        n, tb = d[:, 0], d[:, 10]
        ok = (n[:, 2] > 0.9) & (tb[:, 2] > 0.9)
        meds.append(np.median(np.hypot(*(n[ok, :2] - tb[ok, :2]).T)) * mm_per_px)
    return float(np.median(meds))


def calms21(deepof, only: str | None, log: dict, lik_one: bool = False) -> None:
    """lik_one: every point's likelihood 1.0 (DeepOF's own convention for SLEAP files, which carry no calibrated
    likelihood) instead of MARS's scores; written to rules_calms21_lik1."""
    files = sorted(glob.glob(str(CALMS21 / "test__*.npz")))
    if only:
        files = [f for f in files if Path(f).stem == only]
    suffix = "_lik1" if lik_one else ""
    name = "calms21" + suffix + (f"_{only}" if only else "")
    base = WORK / name
    if base.exists():
        shutil.rmtree(base)
    tdir, vdir = base / "tables", base / "videos"
    tdir.mkdir(parents=True)
    vdir.mkdir(parents=True)
    # scale: CalMS21 gives none. One scale for all files: Sturman's median nose-tail base length in mm over
    # CalMS21's median nose-tail base length in pixels (both mice, all frames of all test files: MARS's scores
    # are not calibrated like DeepLabCut's likelihoods, their median is about 0.7, so no score filter).
    lens = []
    for f in sorted(glob.glob(str(CALMS21 / "test__*.npz"))):
        z = np.load(f)
        k = z["keypoints"]
        for m in range(2):
            lens.append(np.hypot(k[:, m, 0, 0] - k[:, m, 0, 6], k[:, m, 1, 0] - k[:, m, 1, 6]))
    len_px = float(np.median(np.concatenate(lens)))
    len_mm = sturman_oft_mouse_length_mm()
    mm_per_px = len_mm / len_px
    frame_poly = np.array([[0, 0], [CALMS_W, 0], [CALMS_W, CALMS_H], [0, CALMS_H]], float)
    names = [CALMS_MAP[p] for p in CALMS_POINTS] + ["Center"]
    arenas, n_rows, keys = {}, {}, {}
    for f in files:
        stem = Path(f).stem
        key = stem.replace("test__", "").replace("_task1_annotator1", "")
        assert "DLC" not in key
        keys[key] = stem
        z = np.load(f)
        k = z["keypoints"].astype(float)  # (T, 2, 2, 7)
        s = z["scores"].astype(float)  # (T, 2, 7)
        xy = np.transpose(k, (0, 1, 3, 2))  # (T, A, P, 2)
        centre = 0.5 * xy[:, :, 3] + 0.25 * xy[:, :, 4] + 0.25 * xy[:, :, 5]
        c_lik = s[:, :, 3:6].min(axis=2)
        xy = np.concatenate([xy, centre[:, :, None]], axis=2)
        lik = np.concatenate([s, c_lik[:, :, None]], axis=2)
        if lik_one:
            lik = np.ones_like(lik)
        n_rows[key] = len(xy)
        write_dlc_csv(tdir / f"{key}DLC_bhcompare.csv", names, xy, lik, individuals=CALMS_IDS)
        placeholder_video(vdir / f"{key}.mp4", len(xy), CALMS_FPS)
        params, scales = arena_entry(frame_poly, CALMS_W * mm_per_px)
        arenas[key] = (params, scales, (CALMS_H, CALMS_W))
    pkl = base / "arena_data.pkl"
    write_arena_pickle(pkl, arenas)
    tabs, meta = run_project(deepof, name, tdir, vdir, pkl, CALMS_GRAPH, CALMS_FPS, CALMS_W * mm_per_px,
                             list(CALMS_IDS))
    out = OUT / ("rules_calms21" + suffix)
    out.mkdir(parents=True, exist_ok=True)

    def keep(col: str) -> bool:
        # the resident's own annotations and pair annotations with the resident first (actor, or symmetric)
        return col.startswith("R_") and col != "R_immobility"

    per = {}
    for key, stem in keys.items():
        per[stem] = save_outputs(tabs[key], keep, out / f"{stem}.npz", n_rows[key])
        per[stem]["rows"] = n_rows[key]
        per[stem]["all_deepof_columns"] = list(tabs[key].columns)
    log[name] = {**meta, "fps": CALMS_FPS, "mm_per_px": mm_per_px, "mouse_length_px": len_px,
                 "sturman_mouse_length_mm": len_mm, "video_scale_mm": CALMS_W * mm_per_px, "files": per,
                 "per_video_s": meta["timings"]["supervised_annotation_s"] / len(keys)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["oft", "epm", "calms21", "calms21_lik1"], action="append")
    ap.add_argument("--video", help="one video (Sturman name) or CalMS21 file stem, for a first check")
    a = ap.parse_args()
    parts = a.only or ["oft", "epm", "calms21", "calms21_lik1"]
    t_imp = time.perf_counter()
    deepof = import_deepof()
    import deepof.data as dd

    log = {"deepof_version": getattr(dd, "current_deepof_version", None), "python": sys.version,
           "import_s": time.perf_counter() - t_imp}
    OUT.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for p in parts:
            t = time.perf_counter()
            if p.startswith("calms21"):
                calms21(deepof, a.video, log, lik_one=p == "calms21_lik1")
            else:
                sturman(deepof, p, a.video, log)
            log[f"{p}_total_s"] = time.perf_counter() - t
    seen = {}
    for w in caught:
        msg = re.sub(r"\x1b\[[0-9;]*m", "", str(w.message)).strip()[:300]
        seen[msg] = seen.get(msg, 0) + 1
    log["warnings"] = seen
    log["patches"] = PATCH_LOG
    tag = "_".join(parts) + (f"_{a.video}" if a.video else "")
    (OUT / f"run_log_{tag}.json").write_text(json.dumps(log, indent=1, default=str))
    print(json.dumps({k: v for k, v in log.items() if k.endswith("_s") or k == "warnings"}, indent=1, default=str))


if __name__ == "__main__":
    main()
