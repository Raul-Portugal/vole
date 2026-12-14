"""Shared inputs and scoring for the behaviour comparison (docs/BH-COMPARE.md).

    uv run python eval/tools/bh_compare/common.py export      # Sturman points + labels -> eval/out/bh_compare/inputs/

Every tool reads the same pose: Sturman et al.'s own DeepLabCut points (one row per video frame, matched to
the video's frame timestamps with the row shift recorded by `eval/tools/sturman_dlc.py`), and CalMS21's own
points (`eval/data/calms21/npz/`). Every tool's answer comes back as per-frame flags on those rows and is
turned into bouts in seconds and judged by the same `behaviour_sturman.agreement_table` (Sturman) or the same
frame F1 (CalMS21), so no tool is scored by its own code.

Sturman labels are GPL-3.0: evaluation only; the exported per-frame majority is written to the data disk
(eval/out), never into the repository.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "eval" / "tools"))

from behaviour_rules_eval import _with_stretch  # noqa: E402
from behaviour_sturman import agreement_table, load_labels  # noqa: E402
from sturman_dlc import DLC, arena_for, read_dlc  # noqa: E402

OUT = REPO / "eval" / "out" / "bh_compare"
INPUTS = OUT / "inputs"
RESULTS = REPO / "eval" / "results" / "bh_compare"
SUMMARY = {"oft": REPO / "eval/results/sturman_dlc/oft_summary.json",
           "epm": REPO / "eval/results/sturman_dlc/epm_summary.json"}
VOLE_TRACKS = {"oft": REPO / "eval/out/sturman_oft_b1", "epm": REPO / "eval/out/sturman_epm_b1"}
TARGETS = {"oft": ["Supported", "Unsupported", "Grooming"], "epm": ["Head Dip", "Stretch", "Rearing", "Grooming"]}
# Sturman's 13 body points, in this order everywhere (arena points tl, tr, bl, br, centre are left out)
BODY = ["nose", "headcentre", "neck", "earl", "earr", "bodycentre", "bcl", "bcr", "hipl", "hipr",
        "tailbase", "tailcentre", "tailtip"]
# Vole's names for them (the general model's 11 points plus the tail)
VOLE_NAMES = {"nose": "nose", "headcentre": "head_midpoint", "neck": "neck", "earl": "left_ear",
              "earr": "right_ear", "bodycentre": "mouse_center", "bcl": "left_midside", "bcr": "right_midside",
              "hipl": "left_hip", "hipr": "right_hip", "tailbase": "tail_base", "tailcentre": "tail_middle",
              "tailtip": "tail_tip"}
CALMS = REPO / "eval" / "data" / "calms21" / "npz"
CALMS_POINTS = ["nose", "left_ear", "right_ear", "neck", "left_hip", "right_hip", "tail_base"]
CALMS_BEHAVIOURS = {"attack": 0, "investigation": 1, "mount": 2}
CALMS_FPS = 30.0


def videos(test: str) -> list[str]:
    s = json.loads(SUMMARY[test].read_text())
    rows = s["videos"] if "videos" in s else s["rows"]
    return sorted((r["video"] for r in rows), key=lambda v: int(v.split("_")[1]))


def row_shift(test: str) -> dict[str, int]:
    s = json.loads(SUMMARY[test].read_text())
    rows = s["videos"] if "videos" in s else s["rows"]
    return {r["video"]: int(r["dlc_row_shift"]) for r in rows}


def labels(test: str) -> dict:
    lab = _with_stretch(load_labels(test))
    for one in lab.values():
        for r in one["raters"].values():
            if "Rearing" not in r:
                r["Rearing"] = sorted(r.get("Supported", []) + r.get("Unsupported", []))
    return lab


def frame_times(test: str, vid: str, n_rows: int, shift: int) -> np.ndarray:
    """Seconds of each DeepLabCut row from the video's own frame timestamps (row = frame - shift)."""
    from vole.tracks import load_tracks

    tr = load_tracks(VOLE_TRACKS[test] / f"{vid}.vole-tracks.nc")
    by_frame = dict(zip(tr.frame.tolist(), tr.time_s.tolist(), strict=True))
    t = np.full(n_rows, np.nan)
    for r in range(n_rows):
        t[r] = by_frame.get(r + shift, np.nan)
    return t


def sturman_points(test: str, vid: str) -> tuple[np.ndarray, np.ndarray]:
    """(time_s (T,), points (T, 13, 3) x, y, likelihood) for the rows that have a video timestamp."""
    dlc = read_dlc(DLC / test.upper() / f"{vid}.csv")
    pts = np.stack([dlc[p] for p in BODY], axis=1)
    t = frame_times(test, vid, len(pts), row_shift(test)[vid])
    ok = np.isfinite(t)
    return t[ok], pts[ok]


def majority(time_s: np.ndarray, lab: dict, behaviour: str) -> tuple[np.ndarray, np.ndarray]:
    """(flags: at least 2 of 3 people, labelled: inside the span all people covered)."""
    from vole.behaviour.bouts import flags_from_bouts

    t0, t1 = lab["span"]
    votes = sum(flags_from_bouts(time_s, r.get(behaviour, [])).astype(int) for r in lab["raters"].values())
    return votes >= 2, (time_s >= t0) & (time_s < t1)


def video_attrs(test: str, vid: str) -> dict:
    """The video's size and frame count, as Vole's own tracks of it recorded them (the wall features need the size)."""
    from vole.tracks import load_tracks

    return dict(load_tracks(VOLE_TRACKS[test] / f"{vid}.vole-tracks.nc").attrs["video"])


def vole_tracks_from_points(time_s: np.ndarray, pts: np.ndarray, video: dict, min_likelihood: float = 0.6):  # noqa: ANN201
    """A one-animal Tracks from Sturman's points alone (no outline): body centre = their body centre. Points under
    ``min_likelihood`` are missing, as Vole's DeepLabCut import does by default (`vole.pose.importers.table_to_tracks`,
    min_score 0.6, DeepLabCut's own cut-off)."""
    from vole.tracks import FrameState, Outlines, Tracks

    names = [VOLE_NAMES[p] for p in BODY]
    tr = Tracks.empty(time_s, keypoints=["body_centre", *names])
    xy = np.where((pts[..., 2] >= min_likelihood)[..., None], pts[..., :2], np.nan)
    tr.position[:, 0, 1:] = xy
    tr.confidence[:, 0, 1:] = pts[..., 2]
    centre = xy[:, BODY.index("bodycentre")]
    tr.position[:, 0, 0] = centre
    tr.confidence[:, 0, 0] = pts[:, BODY.index("bodycentre"), 2]
    nose, tail = xy[:, 0], xy[:, BODY.index("tailbase")]
    tr.orientation[:, 0] = np.arctan2(nose[:, 1] - tail[:, 1], nose[:, 0] - tail[:, 0])
    tr.length[:, 0] = np.linalg.norm(nose - tail, axis=-1)
    tr.width[:, 0] = np.linalg.norm(xy[:, BODY.index("hipl")] - xy[:, BODY.index("hipr")], axis=-1)
    tr.state[:, 0] = np.where(np.isfinite(centre).all(axis=1), FrameState.GOOD, FrameState.NOT_FOUND)
    tr.outlines = Outlines.from_polygons([[None] for _ in range(len(time_s))])
    tr.attrs["video"] = dict(video)
    return tr


def arena(test: str, vid: str):  # noqa: ANN201
    return arena_for(test, read_dlc(DLC / test.upper() / f"{vid}.csv"))


def bouts_from_rows(time_s: np.ndarray, flags: np.ndarray) -> list[tuple[float, float]]:
    """Bouts in seconds from per-row flags (a bout ends at the next row's time)."""
    f = np.asarray(flags, bool)
    if not f.any():
        return []
    d = np.diff(np.concatenate([[0], f.astype(int), [0]]))
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    step = float(np.median(np.diff(time_s)))
    t_end = np.append(time_s[1:], time_s[-1] + step)
    return [(float(time_s[a]), float(t_end[b - 1])) for a, b in zip(starts, ends, strict=True)]


def score_sturman(test: str, detected_rows: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]]) -> dict:
    """``detected_rows``: {video: {behaviour: (time_s, flags)}} -> agreement with each person beside the
    people's own agreement, per behaviour (the same table for every tool)."""
    det = {v: {b: bouts_from_rows(t, f) for b, (t, f) in bs.items()} for v, bs in detected_rows.items()}
    return agreement_table(test, det, labels(test))


def curve_splits(vids: list[str]) -> list[dict]:
    """The learning-curve subsets, the same for every tool (as `behaviour_classify_sturman.curve`): 5 folds
    of 4 test videos; 1, 2, 4, 8 or 16 of the other videos to learn from."""
    out = []
    for fold in range(5):
        test = vids[fold * 4:(fold + 1) * 4]
        rest = [v for v in vids if v not in test]
        for n in (1, 2, 4, 8, 16):
            out.append({"fold": fold, "videos": n, "train": [rest[(fold + i) % len(rest)] for i in range(n)],
                        "test": test})
    return out


def calms_videos(split: str) -> list[Path]:
    """CalMS21 task-1 videos of one split (``train`` or ``test``), as `eval/tools/calms21.py convert` wrote them:
    keypoints (T, mouse, xy, 7 points), scores (T, mouse, 7), annotations (T,) 0 attack 1 investigation 2 mount
    3 other; mouse 0 the resident (the one scored), mouse 1 the intruder; 30 frames/s."""
    return sorted(CALMS.glob(f"{split}__*.npz"))


def score_calms(predicted: dict[str, dict[str, np.ndarray]]) -> dict:
    """Frame F1 per behaviour on CalMS21's test set, all test videos concatenated, as the dataset's paper
    computes it (each frame counts once; 'other' is not a class scored); macro = unweighted mean.
    ``predicted``: {video stem: {behaviour: flags per frame}}; a missing video counts as nothing found."""
    out: dict = {}
    for b, code in CALMS_BEHAVIOURS.items():
        tp = fp = fn = 0
        for p in calms_videos("test"):
            truth = np.load(p)["annotations"] == code
            det = np.zeros(len(truth), bool)
            f = predicted.get(p.stem, {}).get(b)
            if f is not None:
                n = min(len(f), len(truth))
                det[:n] = np.asarray(f[:n], bool)
            tp += int((det & truth).sum())
            fp += int((det & ~truth).sum())
            fn += int((~det & truth).sum())
        out[b] = {"frame_f1": round(2 * tp / max(2 * tp + fp + fn, 1), 3),
                  "precision": round(tp / max(tp + fp, 1), 3), "recall": round(tp / max(tp + fn, 1), 3)}
    out["macro_frame_f1"] = round(float(np.mean([out[b]["frame_f1"] for b in CALMS_BEHAVIOURS])), 3)
    return out


TRANSFER = [("oft", "epm", "Rearing"), ("oft", "epm", "Grooming"), ("epm", "oft", "Rearing"), ("epm", "oft", "Grooming")]


def export() -> None:
    """Per video: time, the 13 points, and per behaviour the majority flags and the labelled span."""
    INPUTS.mkdir(parents=True, exist_ok=True)
    manifest: dict = {"body_points": BODY, "targets": TARGETS, "tests": {}}
    for test in ("oft", "epm"):
        lab = labels(test)
        vids = [v for v in videos(test) if v in lab]
        manifest["tests"][test] = vids
        for vid in vids:
            t, pts = sturman_points(test, vid)
            flags = {}
            for b in TARGETS[test] + (["Rearing"] if test == "oft" else []):
                f, labelled = majority(t, lab[vid], b)
                flags[b] = f
            np.savez_compressed(INPUTS / f"sturman_{test}_{vid}.npz", time_s=t, points=pts.astype(np.float32),
                                labelled=labelled, **{f"label_{b.replace(' ', '_')}": f for b, f in flags.items()})
            print(f"{test} {vid}: {len(t)} rows, fps {1 / np.median(np.diff(t)):.2f}, "
                  + ", ".join(f"{b} {int(f[labelled].sum())}" for b, f in flags.items()), flush=True)
    (INPUTS / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")


def export_arenas() -> None:
    """The arena's floor outline in pixels for each Sturman video (as Vole fits it from Sturman's maze points),
    for tools that need the arena drawn: inputs/arena_<test>_<video>.npy, (K, 2) float, one outer ring."""
    import cv2

    for test in ("oft", "epm"):
        for vid in json.loads((INPUTS / "manifest.json").read_text())["tests"][test]:
            a = arena(test, vid)
            v = video_attrs(test, vid)
            mask = a.floor_mask(int(v["width"]), int(v["height"])).astype(np.uint8)
            cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            ring = max(cs, key=cv2.contourArea)[:, 0, :].astype(float)
            ring = cv2.approxPolyDP(ring.astype(np.float32), 2.0, True)[:, 0, :]
            np.save(INPUTS / f"arena_{test}_{vid}.npy", ring)
            print(test, vid, len(ring), "corners")


if __name__ == "__main__":
    if sys.argv[1:] == ["export"]:
        export()
    elif sys.argv[1:] == ["arenas"]:
        export_arenas()
    else:
        print(__doc__)