"""Forced swim on the Sturman et al. (2020) videos against four people's floating labels.

    uv run python eval/tools/fst_sturman.py [--out eval/out/fst] [--reuse]

The 10 labelled videos (eval/data/sturman, Zenodo 3608658, CC-BY 4.0; labels from
eval/data/sturman_labels/AllFSTLables.csv). Each video shows a top view (left half) and a side view
(right half); the mouse is found in the top view, one compartment around the beaker, with the
compartment tracker of tail suspension, and immobility comes from how much of its outline changes
per second. Each person's scored stretch runs from their first to last "start/end" mark; a person
whose marks do not span at least 300 s (a missing end mark) is left out of that video, and the
comparison uses the stretch all the others scored.

Reported (summary.json):
* per video, floating time by each person and immobile time by the software at each threshold;
* the threshold chosen by leaving each video out in turn (chosen on the other nine against the
  people's mean), and the error on the video left out: a fair estimate of the error on new videos;
* agreement on 1-second moments (share of seconds where the software agrees with the majority of
  the people), and the same for each person against the majority of the other three, as the
  human baseline.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from vole.measures import ImmobilityRule, immobility  # noqa: E402
from vole.measures.immobility import immobility_measures  # noqa: E402
from vole.tracking.compartments import CompartmentParams, even_compartments, track_compartments  # noqa: E402
from vole.tracks import load_tracks, save_tracks  # noqa: E402

VIDEOS = Path("eval/data/sturman")
LABELS = Path("eval/data/sturman_labels/AllFSTLables.csv")
BEAKER = (90, 215, 285, 405)  # the top view's beaker, in pixels of the whole frame (left half)
THRESHOLDS = [round(x, 2) for x in np.arange(0.25, 6.01, 0.25)]
STEP_S = 0.1  # grid for comparing stretches
LAST_FOUR_FROM_S = 120.0  # "the last 4 minutes" of a 6-minute test start here
START_MARKS = {"Start_End", "Start/End", "StartEnd"}
FULL_SPAN_S = 300.0  # a person's marks must span at least this much of the 6-minute test


def read_labels() -> dict[str, dict[str, dict]]:
    """video -> person -> {"window": (start, end), "floating": [(a, b), ...]}."""
    out: dict[str, dict[str, dict]] = {}
    with LABELS.open(encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter=";"):
            person = out.setdefault(row["ID"], {}).setdefault(row["Experimenter"], {"marks": [], "floating": []})
            a, b = float(row["from"]), float(row["to"])
            if row["type"] in START_MARKS:
                person["marks"] += [a, b]
            elif row["type"] == "Floating":
                person["floating"].append((a, b))
    for people in out.values():
        for p in people.values():
            m = p.pop("marks")
            p["window"] = (min(m), max(m)) if m else None
    return out


def on_grid(stretches: list[tuple[float, float]], grid: np.ndarray) -> np.ndarray:
    flag = np.zeros(len(grid), bool)
    for a, b in stretches:
        flag |= (grid >= a) & (grid < b)
    return flag


def per_second(flag: np.ndarray) -> np.ndarray:
    """Each whole second: floating if most of it was."""
    k = int(round(1.0 / STEP_S))
    n = len(flag) // k
    return flag[: n * k].reshape(n, k).mean(axis=1) >= 0.5


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="eval/out/fst")
    ap.add_argument("--reuse", action="store_true", help="read the track files written before")
    ap.add_argument("--signal", default="flow_residual", help="flow_residual (the shipped rule since version 3), "
                    "changed_share (consecutive frames, the rule before it), changed_share_lagged (frames 0.2 s "
                    "apart, as freezing) or changed_share_30")
    args = ap.parse_args()
    global THRESHOLDS
    if args.signal == "changed_share_lagged":
        THRESHOLDS = [round(x, 2) for x in np.arange(0.1, 3.01, 0.1)]
    elif args.signal == "flow_residual":  # body sizes per second (tail suspension's signal since version 4)
        THRESHOLDS = [round(x, 3) for x in np.arange(0.05, 1.001, 0.025)]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    labels = read_labels()
    arena = even_compartments(*BEAKER, 1)

    videos = {}
    for vid in sorted(labels, key=lambda v: int(v.split("_")[1])):
        # only people whose start and end marks span the test (some files lack an end mark)
        people = {k: v for k, v in labels[vid].items()
                  if v["window"] is not None and v["window"][1] - v["window"][0] >= FULL_SPAN_S}
        left_out = sorted(set(labels[vid]) - set(people))
        t0 = max(p["window"][0] for p in people.values())
        t1 = min(p["window"][1] for p in people.values())
        track_file = out / f"{vid}.vole-tracks.nc"
        if args.reuse and track_file.exists():
            tracks = load_tracks(track_file)
        else:
            started = time.monotonic()
            tracks = track_compartments(VIDEOS / f"{vid}.mp4", arena, CompartmentParams(polarity="dark"))
            save_tracks(tracks, track_file)
            print(f"{vid}: tracked in {time.monotonic() - started:.0f} s", flush=True)
        grid = np.arange(t0, t1, STEP_S)
        human = {name: on_grid(p["floating"], grid) for name, p in people.items()}
        found = float(np.mean(tracks.found(0)[(tracks.time_s >= t0) & (tracks.time_s < t1)]))
        soft = {}
        for th in THRESHOLDS:
            imm = immobility(tracks, ImmobilityRule(threshold=th, signal=args.signal))
            m = immobility_measures(imm, tracks.time_s, t0, t1)
            flag = np.zeros(len(grid), bool)
            idx = np.clip(np.searchsorted(tracks.time_s, grid, side="right") - 1, 0, tracks.n_frames - 1)
            flag = imm.immobile[idx]
            soft[th] = {"time": m["immobile_time"], "flag": flag}
        videos[vid] = {"window": (t0, t1), "found": found, "human": human, "soft": soft, "left_out": left_out}

    def human_mean(v: dict) -> float:
        return float(np.mean([f.sum() * STEP_S for f in v["human"].values()]))

    def majority(v: dict, leave: str | None = None) -> np.ndarray:
        flags = [f for k, f in v["human"].items() if k != leave]
        return np.mean(flags, axis=0) > 0.5

    def last_four(v: dict, th: float) -> dict:
        """The same comparison over the last 4 minutes only (from 120 s after the people's start),
        the part many labs score; the software's threshold is the one chosen on the other videos."""
        later = np.arange(len(v["soft"][th]["flag"])) * STEP_S >= LAST_FOUR_FROM_S
        people = {k: float(f[later].sum() * STEP_S) for k, f in v["human"].items()}
        soft_t = float(v["soft"][th]["flag"][later].sum() * STEP_S)
        return {"floating_s_people_mean": round(float(np.mean(list(people.values()))), 1),
                "immobile_s_software": round(soft_t, 1),
                "error_s": round(soft_t - float(np.mean(list(people.values()))), 1),
                "seconds_agree_with_majority": round(float(np.mean(
                    per_second(v["soft"][th]["flag"][later]) == per_second(majority(v)[later]))), 3),
                "people_deviation_from_other_three_s": [
                    round(t - float(np.mean([u for j, u in people.items() if j != k])), 1) for k, t in people.items()]}

    # leave one video out: the threshold with the smallest mean absolute error in floating time
    # against the people's mean on the other nine
    rows = []
    for vid, v in videos.items():
        others = [w for k, w in videos.items() if k != vid]
        err = {th: np.mean([abs(w["soft"][th]["time"] - human_mean(w)) for w in others]) for th in THRESHOLDS}
        th = min(err, key=err.get)
        s = per_second(v["soft"][th]["flag"])
        maj = per_second(majority(v))
        people_agree = {}
        for name in v["human"]:
            people_agree[name] = float(np.mean(per_second(v["human"][name]) == per_second(majority(v, name))))
        rows.append({
            "video": vid, "window_s": [round(x, 2) for x in v["window"]], "found_share": round(v["found"], 4),
            "threshold_chosen_on_others": th,
            "people_left_out_no_full_span": v["left_out"],
            "floating_s_people": {k: round(f.sum() * STEP_S, 1) for k, f in v["human"].items()},
            "floating_s_people_mean": round(human_mean(v), 1),
            "immobile_s_software": round(v["soft"][th]["time"], 1),
            "error_s": round(v["soft"][th]["time"] - human_mean(v), 1),
            "seconds_agree_with_majority": round(float(np.mean(s == maj)), 3),
            "seconds_each_person_agrees_with_other_three": {k: round(x, 3) for k, x in people_agree.items()},
            "last_4_minutes": last_four(v, th),
        })
    errors = np.array([r["error_s"] for r in rows])
    human_dev = []
    for v in videos.values():
        times = [f.sum() * STEP_S for f in v["human"].values()]
        for k, t in enumerate(times):
            human_dev.append(t - np.mean(times[:k] + times[k + 1:]))
    best_all = {th: float(np.mean([abs(v["soft"][th]["time"] - human_mean(v)) for v in videos.values()]))
                for th in THRESHOLDS}
    soft_t = np.array([r["immobile_s_software"] for r in rows])
    human_t = np.array([r["floating_s_people_mean"] for r in rows])
    summary = {
        "videos": rows,
        "held_out": {
            "mean_abs_error_s": round(float(np.mean(np.abs(errors))), 1),
            "mean_error_s": round(float(np.mean(errors)), 1),
            "largest_abs_error_s": round(float(np.max(np.abs(errors))), 1),
            "pearson_r_software_vs_people_mean": round(float(np.corrcoef(soft_t, human_t)[0, 1]), 3),
            "seconds_agree_with_majority_mean": round(float(np.mean([r["seconds_agree_with_majority"] for r in rows])), 3),
        },
        "people": {
            "mean_abs_deviation_from_other_three_s": round(float(np.mean(np.abs(human_dev))), 1),
            "largest_abs_deviation_s": round(float(np.max(np.abs(human_dev))), 1),
            "seconds_agree_with_other_three_mean": round(float(np.mean(
                [x for r in rows for x in r["seconds_each_person_agrees_with_other_three"].values()])), 3),
        },
        "last_4_minutes": {
            "mean_abs_error_s": round(float(np.mean([abs(r["last_4_minutes"]["error_s"]) for r in rows])), 1),
            "mean_error_s": round(float(np.mean([r["last_4_minutes"]["error_s"] for r in rows])), 1),
            "largest_abs_error_s": round(float(np.max([abs(r["last_4_minutes"]["error_s"]) for r in rows])), 1),
            "pearson_r_software_vs_people_mean": round(float(np.corrcoef(
                [r["last_4_minutes"]["immobile_s_software"] for r in rows],
                [r["last_4_minutes"]["floating_s_people_mean"] for r in rows])[0, 1]), 3),
            "seconds_agree_with_majority_mean": round(float(np.mean(
                [r["last_4_minutes"]["seconds_agree_with_majority"] for r in rows])), 3),
            "people_mean_abs_deviation_from_other_three_s": round(float(np.mean(
                [abs(x) for r in rows for x in r["last_4_minutes"]["people_deviation_from_other_three_s"]])), 1),
        },
        "threshold_error_on_all_ten": {str(k): round(x, 1) for k, x in best_all.items()},
        "thresholds_chosen": sorted({r["threshold_chosen_on_others"] for r in rows}),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("held_out", "people", "last_4_minutes", "thresholds_chosen")}, indent=1))
    for r in rows:
        print(r["video"], r["threshold_chosen_on_others"], r["floating_s_people_mean"], r["immobile_s_software"],
              r["error_s"], r["seconds_agree_with_majority"], r["found_share"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
