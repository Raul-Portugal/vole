"""The Bohacek lab's diazepam open field (Zenodo 11235915, CC BY 4.0): does discovery without labels find a
known drug effect, and only real effects?

    uv run python eval/tools/diazepam.py track [--jobs 4]     # Vole's fast tracker on the 32 videos (~45 min)
    uv run python eval/tools/diazepam.py discover [--pose]    # patterns, stability, dose effect, shuffled groups
    uv run --extra train python eval/tools/diazepam.py pose --model M.onnx [--minutes 10]  # pose points (GPU)

32 top-view recordings (30 min, 1280 x 1024, black mice on bedding), 8 each after saline or 1, 2, 3 mg/kg
diazepam (METADATA_ROCHE.csv). One floor outline for all videos, read by eye from one frame (the rig is fixed);
the box is taken as 40 cm square (assumed). No behaviour labels exist: the check is the dose groups.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

DATA = Path("eval/data/diazepam")
OUT = Path("eval/out/diazepam")
CORNERS = [(342, 232), (918, 230), (918, 800), (340, 800)]  # floor, top-left clockwise (by eye)
SIDE_CM = 40.0  # assumed


def metadata() -> list[dict]:
    with (DATA / "METADATA_ROCHE.csv").open(encoding="utf-8-sig") as f:
        return [{"video": r["Video"], "group": r["Group"], "dose": float(r["Dosage"]), "animal": r["Animal ID"]}
                for r in csv.DictReader(f, delimiter=";")]


def _video_path(name: str) -> Path:
    hits = list((DATA / "videos").rglob(name))
    if not hits:
        raise FileNotFoundError(name)
    return hits[0]


def arena():  # noqa: ANN201
    from vole.app.arena_fit import OpenFieldFit

    return OpenFieldFit(corners=np.array(CORNERS, float), side_cm=SIDE_CM).to_arena("Roche open field (40 cm assumed)")


def track_one(name: str) -> str:
    from vole.measures import open_field
    from vole.pipeline import analyse_video
    from vole.tracks import save_tracks

    out = OUT / f"{Path(name).stem}.vole-tracks.nc"
    if out.exists():
        return f"{name} exists"
    started = time.monotonic()
    from vole.tracking.classical.tracker import ClassicalParams

    # the transparent walls sit right against the floor in this fisheye picture and show the mouse's reflection:
    # with the default band watched for hands every frame looked like a hand reaching in (found 0%)
    params = ClassicalParams(watch_band=0.2, lean_over=0.2)
    a = analyse_video(_video_path(name), arena(), open_field(), animal_length_cm=9.0, params=params)
    save_tracks(a.tracks, out)
    found = float(a.tracks.found(0).mean())
    return f"{name} {time.monotonic() - started:.0f} s, found {100 * found:.1f}%"


def track(jobs: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(jobs) as pool:
        for line in pool.map(track_one, [m["video"] for m in metadata()]):
            print(line, flush=True)


def pose(model_path: str, minutes: float) -> None:
    """A pose model's points over the first ``minutes`` of each video, from the fast tracker's tracks, into
    ``eval/out/diazepam_pose/`` (what ``discover --pose`` and the syllable checks read)."""
    from dataclasses import replace

    from vole.pose.run import PoseModel, run_pose
    from vole.tracks import FrameState, load_tracks, save_tracks

    model = PoseModel.load(model_path)
    dest = OUT.with_name("diazepam_pose")
    dest.mkdir(parents=True, exist_ok=True)
    print(f"model {model_path} on {model.device}", flush=True)
    for m in metadata():
        out = dest / f"{Path(m['video']).stem}.vole-tracks.nc"
        if out.exists():
            continue
        started = time.monotonic()
        tr = load_tracks(OUT / f"{Path(m['video']).stem}.vole-tracks.nc")
        state = tr.state.copy()
        state[tr.time_s > minutes * 60.0] = FrameState.NOT_ANALYSED
        res = run_pose(model, _video_path(m["video"]), replace(tr, state=state))
        res.state[:] = tr.state  # the tracker's states; points only inside the window
        res.attrs["pose_model"] = str(model_path)
        res.attrs["pose_minutes"] = minutes
        save_tracks(res, out)
        print(f"{m['video']} {time.monotonic() - started:.0f} s", flush=True)


def discover(pose: bool, minutes: float) -> None:
    from vole.behaviour.discover import (
        DiscoverSettings,
        compare_groups,
        discover_patterns,
        pattern_table,
    )
    from vole.tracks import load_tracks

    meta = metadata()
    tracks = {}
    folder = OUT if not pose else OUT.with_name("diazepam_pose")
    for m in meta:
        tr = load_tracks(folder / f"{Path(m['video']).stem}.vole-tracks.nc")
        tracks[m["video"]] = (tr, arena())
    started = time.monotonic()
    settings = DiscoverSettings(window_s=(0.0, minutes * 60.0))
    res = discover_patterns(tracks, settings)
    groups = {m["video"]: f"{m['dose']:g} mg/kg" for m in meta}
    out: dict = {"settings": settings.__dict__, "minutes_to_fit": round((time.monotonic() - started) / 60, 1),
                 "stability": res.stability, "patterns": pattern_table(res)}
    rng = np.random.default_rng(0)
    vs = sorted(groups)
    for name, labels in (("saline vs 3 mg/kg", {"0 mg/kg": "saline", "3 mg/kg": "3 mg/kg"}),
                         ("all four doses", None)):
        g = {v: (labels[groups[v]] if labels else groups[v]) for v in vs if labels is None or groups[v] in labels}
        out[name] = compare_groups(res, g, permutations=2000, seed=0)
        print(name, "overall p", out[name]["overall"]["p"], "patterns p<0.05 after correction:",
              sum(1 for p in out[name]["patterns"] if p["q"] < 0.05), flush=True)
    # false positives: random halves of the saline + 3 mg/kg animals, no real difference between them
    pool = [v for v in vs if groups[v] in ("0 mg/kg", "3 mg/kg")]
    controls = [v for v in vs if groups[v] == "0 mg/kg"]
    fp_overall, fp_any = 0, 0
    trials = 40
    for _ in range(trials):
        perm = rng.permutation(controls + [v for v in vs if groups[v] == "1 mg/kg"])
        g = {v: ("A" if k < len(perm) // 2 else "B") for k, v in enumerate(perm)}
        c = compare_groups(res, g, permutations=500, seed=int(rng.integers(1 << 30)))
        fp_overall += c["overall"]["p"] < 0.05
        fp_any += any(p["q"] < 0.05 for p in c["patterns"])
    _ = pool
    out["shuffled_saline_and_1mg"] = {"trials": trials, "overall_p_below_0.05": fp_overall,
                                      "any_pattern_q_below_0.05": fp_any,
                                      "note": "random halves of the 8 saline and 8 1-mg/kg animals: a real dose effect"
                                              " between those two may exist, so this is not a pure null"}
    # a pure null: random halves of the saline animals only (4 vs 4)
    fp0 = 0
    for _ in range(trials):
        perm = rng.permutation(controls)
        g = {v: ("A" if k < 4 else "B") for k, v in enumerate(perm)}
        c = compare_groups(res, g, permutations=200, seed=int(rng.integers(1 << 30)))
        fp0 += c["overall"]["p"] < 0.05
    out["shuffled_saline_only"] = {"trials": trials, "overall_p_below_0.05": fp0, "min_possible_p": c["overall"]["min_p"]}
    print("shuffled:", out["shuffled_saline_and_1mg"], out["shuffled_saline_only"], flush=True)
    dest = Path("eval/results/discover")
    dest.mkdir(parents=True, exist_ok=True)
    (dest / f"diazepam{'_pose' if pose else ''}.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print("stability", res.stability)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("track", "discover", "pose"))
    ap.add_argument("--model", default=None, help="pose model (.onnx with its card) for the pose command")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--pose", action="store_true")
    ap.add_argument("--minutes", type=float, default=10.0)
    args = ap.parse_args()
    if args.command == "track":
        track(args.jobs)
    elif args.command == "pose":
        pose(args.model, args.minutes)
    else:
        discover(args.pose, args.minutes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
