"""Home-cage mode on real infrared home-cage video: CalMS21's overhead videos through the home-cage study workspace.

    uv run python eval/tools/homecage_calms21.py run [--reuse] [--processes N]
    uv run python eval/tools/homecage_calms21.py judge

Data (CC BY 4.0, Sun et al. 2021, CaltechDATA s0vdx-0k302; already in eval/data/calms21/): a black resident (with a
head cable) and a white intruder in the resident's home cage on wood-chip bedding, filmed from above under infrared
light at 30 frames/s, 1024 x 570; the expert's frame-by-frame labels of the resident's attack, investigation and
mount; the dataset's own pose from MARS (a network trained on people's points: agreement, not error).

What this checks, as a user of the "Home-cage study" window would run it (``vole.homecage.workspace``):
- each video is one cage of two mice, one file each, its start time made up (CalMS21 gives none); the files are hard
  links with dated names in eval/out/homecage_calms21/files/ (no copy); the study folder (tracks, pictures, tables)
  is ``--study`` (default D:/vole-data/homecage/real/calms21, the data disk);
- the cage floor is the bedding found from the median frame (as ``touching_calms21.floor_of``), pixels per cm from
  MARS' median nose-to-tail-base length taken as 9 cm, mice "both" darker and lighter than the floor;
- tracking as the window does it: cage mode, about 5 tracked frames a second (every 6th frame here), several files at
  once (``HomeCageWorkspace.track_files``).

``judge`` compares, per video, on the frames the workspace tracked:
- mice found (both, each), against the several-animal tracker on every frame (eval/out/touching_calms21, if there);
- names (which tracked mouse is the resident) and body centres against MARS;
- the home-cage measures on the one-second grid (``vole.homecage.measures.seconds``): distance, time moving and time
  near each other from Vole's tracks against the same measures from MARS' tracks (like with like);
- time near against the expert's seconds of attack, investigation or mount (a person, but not the same definition:
  "near" is bodies within one body length, so it is expected to be larger).
Writes eval/results/homecage/calms21_cage.json.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "eval" / "tools"))

VIDEOS = REPO / "eval" / "data" / "calms21" / "videos"
NPZ = REPO / "eval" / "data" / "calms21" / "npz"
LINKS = REPO / "eval" / "out" / "homecage_calms21" / "files"
EARLIER = REPO / "eval" / "out" / "touching_calms21"
RESULT = REPO / "eval" / "results" / "homecage" / "calms21_cage.json"
STUDY = Path(os.environ.get("VOLE_DATA", "D:/vole-data")) / "homecage" / "real" / "calms21"
LENGTH_CM = 9.0
START = dt.datetime(2026, 1, 5, 10, 0, 0)  # made up: CalMS21 gives no clock


def videos() -> list[str]:
    return sorted(p.stem for p in VIDEOS.glob("*.mp4"))


def cage_name(video: str) -> str:
    return video.split("_")[0]  # mouse079


def mars(video: str):  # noqa: ANN201
    from calms21 import tracks_from
    return tracks_from(NPZ / f"test__{video}.npz")


def prepare(study: Path):  # noqa: ANN201
    """Dated hard links, the study, its cages and floors (once)."""
    from touching_calms21 import floor_of

    from vole.homecage.study import Cage, HomeCageStudy, Mouse
    from vole.homecage.workspace import CageArena, HomeCageWorkspace

    cages = []
    for k, v in enumerate(videos()):
        c = cage_name(v)
        d = LINKS / c
        d.mkdir(parents=True, exist_ok=True)
        link = d / f"{c}_{(START + dt.timedelta(hours=k)).strftime('%Y%m%d_%H%M%S')}.mp4"
        if not link.exists():
            os.link(VIDEOS / f"{v}.mp4", link)
        cages.append(Cage(name=c, folder=str(d), mice=[Mouse("resident", "black"), Mouse("intruder", "white")]))
    if (study / "vole_homecage.json").exists():
        ws = HomeCageWorkspace(study)
    else:
        ws = HomeCageWorkspace(study, HomeCageStudy(name="CalMS21 infrared home cages", cages=cages))
    for v in videos():
        c = cage_name(v)
        if ws.arena(c) is None:
            ref, _ = mars(v)
            px = float(np.nanmedian(ref.length))
            ws.set_arena(c, CageArena(floor=[list(map(float, p)) for p in floor_of(VIDEOS / f"{v}.mp4")],
                                      px_per_cm=px / LENGTH_CM, animal_length_cm=LENGTH_CM, polarity="both"))
    return ws


def run(study: Path, reuse: bool, processes: int | None) -> None:
    ws = prepare(study)
    todo = []
    for v in videos():
        c = cage_name(v)
        for f in ws.files(c):
            if f.problem:
                print(f"{c}: {f.name}: {f.problem}")
            elif not (reuse and f.tracked):
                todo.append((c, f.name))
    t0 = time.monotonic()
    by_cage: dict[str, list[str]] = {}
    for c, name in todo:
        by_cage.setdefault(c, []).append(name)
    jobs = [(c, n) for c, ns in by_cage.items() for n in ns]
    if jobs:
        out = ws.track_jobs(jobs, processes=processes,
                            progress=lambda x: print(f"\r{100 * x:5.1f}%", end="", flush=True))
        print()
        for (c, n), q in out.items():
            print(f"{c} {n}: {q if isinstance(q, str) else q.get('words', '')}")
    print(f"tracked {len(jobs)} files in {time.monotonic() - t0:.0f} s")
    judge(study)


def _found_share(tr, a: int | None = None) -> float:  # noqa: ANN001
    if a is None:
        return float(np.mean(np.all([tr.found(i) for i in range(tr.n_individuals)], 0)))
    return float(np.mean(tr.found(a)))


def judge(study: Path) -> None:
    from touching_calms21 import naming_per_frame, ordered

    from vole.homecage.measures import CageMeasureSettings, seconds
    from vole.homecage.workspace import HomeCageWorkspace
    from vole.tracks import load_tracks

    ws = HomeCageWorkspace(study)
    st = CageMeasureSettings()
    per = {}
    for v in videos():
        c = cage_name(v)
        files = [f for f in ws.files(c) if f.tracked]
        if not files:
            continue
        stem = Path(files[0].name).stem
        tr = load_tracks(ws.cage_dir(c) / f"{stem}_tracked.h5")
        ref, ann = mars(v)
        px_cm = ws.arena(c).px_per_cm
        rows = np.asarray(tr.frame)  # each tracked row's video frame
        keep = rows < ref.n_frames
        tr_rows = rows[keep]
        # MARS on the same frames (so the one-second grid and the frame step are the same on both sides)
        import dataclasses
        sub = dataclasses.replace(ref, time_s=ref.time_s[tr_rows], frame=tr_rows,
                                  position=ref.position[tr_rows], confidence=ref.confidence[tr_rows],
                                  state=ref.state[tr_rows], area=ref.area[tr_rows],
                                  orientation=ref.orientation[tr_rows], length=ref.length[tr_rows],
                                  width=ref.width[tr_rows], frame_confidence=ref.frame_confidence[tr_rows],
                                  outlines=ref.outlines.__class__.from_polygons([[None, None]] * len(tr_rows)),
                                  signals={k: s[tr_rows] for k, s in ref.signals.items()})
        sub.attrs["animal_length_cm"] = LENGTH_CM
        res, names_right = naming_per_frame(tr, sub, tr, reviewed=False)
        _, names_reviewed = naming_per_frame(tr, sub, tr, reviewed=True)  # every listed contact answered
        vole = ordered(tr, res)  # resident first
        vole.attrs.update({k: tr.attrs[k] for k in ("animal_length_cm",) if k in tr.attrs})
        # body centres against MARS where both have the mouse
        d_cm = []
        for a in range(2):
            p, q = vole.point("body_centre", a), sub.point("body_centre", a)
            ok = vole.found(a) & np.isfinite(q).all(1)
            d_cm.append(np.hypot(*(p[ok] - q[ok]).T) / px_cm)
        d_all = np.concatenate(d_cm) if d_cm else np.array([])
        sv, sm = seconds(vole, px_cm, None, st), seconds(sub, px_cm, None, st)
        S = min(len(sv.time_s), len(sm.time_s))
        both_seen = sv.seen[:S] & sm.seen[:S]
        measures = {}
        for a, name in enumerate(("resident", "intruder")):
            measures[name] = {
                "distance_cm": [float(np.nansum(sv.step_cm[:S, a])), float(np.nansum(sm.step_cm[:S, a]))],
                "moving_s": [float(sv.moving[:S, a].sum()), float(sm.moving[:S, a].sum())],
                "moving_seconds_agree": float(np.mean(sv.moving[:S, a][both_seen[:, a]]
                                                      == sm.moving[:S, a][both_seen[:, a]]))
                if both_seen[:, a].any() else float("nan"),
                "seen_s": [float(sv.seen[:S, a].sum()), float(sm.seen[:S, a].sum())],
            }
        pair_ok = both_seen.all(1)
        near_v, near_m = sv.near[:S, 0, 1], sm.near[:S, 0, 1]
        # the expert's labels on the same one-second grid (a second counts when any of its frames is labelled)
        lab = np.asarray(ann)[: ref.n_frames]
        t_lab = ref.time_s[: len(lab)]
        sec_of = np.floor(t_lab - tr.time_s[0]).astype(int)
        social = np.zeros(S, bool)
        inside = (sec_of >= 0) & (sec_of < S)
        np.logical_or.at(social, sec_of[inside], (lab[inside] <= 2))
        per[v] = {
            "tracked_rows": int(len(tr_rows)), "frame_step": int(tr.attrs.get("frame_step", 1)),
            "seconds_to_track": float(tr.attrs.get("seconds_to_track", float("nan"))),
            "found_both": _found_share(tr), "found_each": [_found_share(tr, 0), _found_share(tr, 1)],
            "mars_found_both": _found_share(sub),
            "heap_rows": int(np.sum(np.asarray(tr.signals.get("heap_size", np.zeros((1, 1))))[:, 0] >= 2))
            if "heap_size" in tr.signals else 0,
            "contacts": len(tr.attrs.get("contacts", [])), "contacts_listed": int(tr.attrs.get("contacts_listed", 0)),
            "names_right_vs_mars": names_right, "names_right_after_listed_contacts_checked": names_reviewed,
            "centre_cm_vs_mars": {"median": float(np.median(d_all)) if len(d_all) else None,
                                  "p90": float(np.percentile(d_all, 90)) if len(d_all) else None,
                                  "within_2cm": float(np.mean(d_all <= 2.0)) if len(d_all) else None},
            "measures_vole_vs_mars": measures,
            "near_s": [float(near_v[pair_ok].sum()), float(near_m[pair_ok].sum())],
            "near_seconds_agree": float(np.mean(near_v[pair_ok] == near_m[pair_ok])) if pair_ok.any() else None,
            "expert_social_s": float(social.sum()),
            "expert_social_inside_vole_near": float(np.mean(near_v[social & pair_ok])) if (social & pair_ok).any()
            else None,
        }
        e = EARLIER / v / "tracks.nc"
        if e.exists():
            full = load_tracks(e)
            per[v]["every_frame_tracker_found_both"] = _found_share(full)
        q = per[v]
        print(f"{v}: found both {q['found_both']:.3f} (every-frame tracker "
              f"{q.get('every_frame_tracker_found_both', float('nan')):.3f}), names {q['names_right_vs_mars']:.3f}, "
              f"(checked {q['names_right_after_listed_contacts_checked']:.3f}, listed {q['contacts_listed']} of "
              f"{q['contacts']}), centre median {q['centre_cm_vs_mars']['median']:.2f} cm, near {q['near_s'][0]:.0f}/{q['near_s'][1]:.0f}"
              f" s (MARS), expert social {q['expert_social_s']:.0f} s")
    if not per:
        print("nothing tracked yet")
        return

    def ratio(key: str, a: str) -> list[float]:
        return [per[v]["measures_vole_vs_mars"][a][key][0] / max(per[v]["measures_vole_vs_mars"][a][key][1], 1e-9)
                for v in per]

    summary = {
        "videos": len(per),
        "minutes": float(sum(per[v]["tracked_rows"] * per[v]["frame_step"] for v in per) / 30.0 / 60.0),
        "found_both_mean": float(np.mean([per[v]["found_both"] for v in per])),
        "every_frame_found_both_mean": float(np.mean([per[v]["every_frame_tracker_found_both"] for v in per
                                                      if "every_frame_tracker_found_both" in per[v]]))
        if any("every_frame_tracker_found_both" in per[v] for v in per) else None,
        "names_right_mean": float(np.mean([per[v]["names_right_vs_mars"] for v in per])),
        "names_right_after_check_mean": float(np.mean([per[v]["names_right_after_listed_contacts_checked"]
                                                       for v in per])),
        "contacts_listed_per_hour": float(sum(per[v]["contacts_listed"] for v in per) / max(sum(
            per[v]["tracked_rows"] * per[v]["frame_step"] for v in per) / 30.0 / 3600.0, 1e-9)),
        "contacts_per_hour": float(sum(per[v]["contacts"] for v in per) / max(sum(
            per[v]["tracked_rows"] * per[v]["frame_step"] for v in per) / 30.0 / 3600.0, 1e-9)),
        "centre_cm_median_of_medians": float(np.median([per[v]["centre_cm_vs_mars"]["median"] for v in per])),
        "distance_ratio_vole_over_mars": {a: [float(np.min(ratio("distance_cm", a))), float(np.median(
            ratio("distance_cm", a))), float(np.max(ratio("distance_cm", a)))] for a in ("resident", "intruder")},
        "moving_seconds_agree_mean": {a: float(np.nanmean([per[v]["measures_vole_vs_mars"][a]["moving_seconds_agree"]
                                                           for v in per])) for a in ("resident", "intruder")},
        "near_seconds_agree_mean": float(np.mean([per[v]["near_seconds_agree"] for v in per
                                                  if per[v]["near_seconds_agree"] is not None])),
        "expert_social_inside_vole_near_mean": float(np.mean([per[v]["expert_social_inside_vole_near"] for v in per
                                                              if per[v]["expert_social_inside_vole_near"] is not None])),
    }
    from vole import __version__
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps({"measured": dt.date.today().isoformat(), "version": __version__,
                                  "data": "CalMS21 task-1 test videos on disk (CC BY 4.0), infrared overhead home cage",
                                  "reference": "MARS pose (network) and the expert's behaviour labels (person)",
                                  "summary": summary, "per_video": per}, indent=1))
    print(json.dumps(summary, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["run", "judge"])
    ap.add_argument("--study", default=str(STUDY))
    ap.add_argument("--reuse", action="store_true")
    ap.add_argument("--processes", type=int, default=None)
    a = ap.parse_args()
    if a.what == "run":
        run(Path(a.study), a.reuse, a.processes)
    else:
        judge(Path(a.study))


if __name__ == "__main__":
    main()
