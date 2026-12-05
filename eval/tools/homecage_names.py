"""Home-cage step H3 (docs/HOMECAGE.md): the same names for each mouse across files and days.

    uv run python eval/tools/homecage_names.py render [--data DIR]
    uv run --extra train python eval/tools/homecage_names.py track [--data DIR]
    uv run python eval/tools/homecage_names.py pictures [--data DIR]   (pictures again from the stored tracks)
    uv run --extra train python eval/tools/homecage_names.py name [--data DIR] [--learn N]   (default 5)

A drawn week (``vole.synth.homecage``): four mice with bleached marks (shoulders, rump, two spots, unmarked), 14
files of 5 minutes, 12 hours apart (20:00 and 08:00), the mice awake three times as often as the drawn default (so
that every file has mice apart to name: a sleepy 4-minute file has none), the marks fading 8% a day (half gone by
the last file). Each file is tracked on its own as a home cage is (``CageOptions``, learned identity in the file). The cage
is learned from the first ``--learn`` files (default 5, the first two and a half days; 0: the first files with 1000
pictures of mice apart, which on this week is one file and too little); the person's naming is simulated by giving
each group the drawn mouse most of its pictures belong to (recorded as such). Every later file is named by the cage
(``vole.homecage.names``), in order, the cage refreshed after each.

Scored per file against the drawn truth, on frames where a mouse is apart (not in a heap, nearest other mouse more
than a body length away) and found: names right (best guess), names sure, sure names wrong (the unlisted errors:
must be none), the same in the file under the cage's names (``cage_tracks``: a sure cage mouse more than half a body
length from its drawn mouse is wrong), and whether the cage asked to be named again. Results in ``eval/results/homecage/h3_names.json``.
Large files in ``--data`` (default ``$VOLE_DATA/homecage/h3``).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "eval" / "tools"))

from homecage_find import _mask  # noqa: E402

from vole.synth.homecage import ACTIVITIES, HomeCageSpec, render_homecage  # noqa: E402
from vole.tracks import load_tracks, save_tracks  # noqa: E402

SPEC = HomeCageSpec(cage="week", seed=21, start="2026-12-01T20:00:00", n_files=14, period_s=12 * 3600.0,
                    file_s=300.0, awake_scale=3.0, mark_fade_per_day=0.08)
HEAP_MIN = 3


def data_dir(arg: str | None) -> Path:
    if arg:
        return Path(arg)
    root = os.environ.get("VOLE_DATA")
    return (Path(root) / "homecage" / "h3") if root else REPO / "eval" / "out" / "homecage" / "h3"


def _series(d: Path) -> dict:
    return json.loads((d / f"{SPEC.cage}_series.json").read_text())


def render(d: Path) -> None:
    t = time.perf_counter()
    render_homecage(SPEC, d)
    print(f"drawn in {time.perf_counter() - t:.0f} s", flush=True)


def _ctx(series: dict, f: dict):  # noqa: ANN202
    from vole.tracking.context import TrackerContext

    return TrackerContext(arena_mask=_mask(f, tuple(series["size"])), px_per_cm=SPEC.px_per_cm, polarity="dark",
                          n_animals=4, animal_length_cm=9.0)


def track(d: Path) -> None:
    from vole.homecage import scan_folder
    from vole.homecage.background import other_samples
    from vole.homecage.names import file_pictures
    from vole.homecage.scenes import scene_changes
    from vole.tracking.classical.multi import CageOptions, track_video_multi

    series = _series(d)
    tl = scan_folder(d, now=time.time() + 1e6)
    for f in series["files"]:
        stem = Path(f["file"]).stem
        if (d / f"{stem}_tracked.h5").exists():
            continue
        ctx = _ctx(series, f)
        t = time.perf_counter()
        others = other_samples(tl, d / f["file"], ctx, cache_dir=d / "samples")
        cuts = tuple(c["frame"] for c in scene_changes(d / f["file"], ctx))
        cage = CageOptions(other_samples=others, heap_min=HEAP_MIN, scene_changes=cuts)
        tracks = track_video_multi(d / f["file"], ctx, learned_identity="auto", cage=cage)
        tracks.attrs["seconds_to_track"] = time.perf_counter() - t
        tracks.attrs["source_file"] = f["file"]
        save_tracks(tracks, d / f"{stem}_tracked.h5")
        fp = file_pictures(d / f["file"], tracks)
        fp.save(d / f"{stem}_pictures.npz")
        li = tracks.attrs.get("learned_identity") or {}
        print(f"{stem}: tracked in {tracks.attrs['seconds_to_track']:.0f} s, {len(fp)} pictures, "
              f"identity {li.get('mode', li.get('why', 'off'))}", flush=True)


def pictures(d: Path) -> None:
    from vole.homecage.names import file_pictures

    for f in _series(d)["files"]:
        stem = Path(f["file"]).stem
        fp = file_pictures(d / f["file"], load_tracks(d / f"{stem}_tracked.h5"))
        fp.save(d / f"{stem}_pictures.npz")
        print(f"{stem}: {len(fp)} pictures", flush=True)


def _truth_of_pred(pred, truth, body_px: float) -> np.ndarray:  # noqa: ANN001
    """For each frame and tracked animal, the drawn mouse it is on (within half a body length, one to one), or -1."""
    T = min(pred.n_frames, truth.n_frames)
    n, nt = pred.n_individuals, truth.n_individuals
    pc = np.stack([pred.point("body_centre", a)[:T] for a in range(n)], 1)
    tc = np.stack([truth.point("body_centre", b)[:T] for b in range(nt)], 1)
    out = np.full((pred.n_frames, n), -1)
    for f in range(T):
        pi = np.flatnonzero(np.isfinite(pc[f]).all(1))
        ti = np.flatnonzero(np.isfinite(tc[f]).all(1))
        if not len(pi) or not len(ti):
            continue
        dd = np.hypot(*(pc[f][pi][:, None] - tc[f][ti][None]).transpose(2, 0, 1))
        r, c = linear_sum_assignment(dd)
        for a, b in zip(r, c, strict=True):
            if dd[a, b] <= 0.5 * body_px:
                out[f, pi[a]] = ti[b]
    return out


def _apart(truth, ex: dict, body_px: float) -> np.ndarray:  # noqa: ANN001
    """(T, nt): the drawn mouse is present, not in a heap or the shelter, and more than a body length from the
    nearest other mouse."""
    T, nt = truth.n_frames, truth.n_individuals
    tc = np.stack([truth.point("body_centre", b) for b in range(nt)], 1)
    act = ex["activity"]
    ok = ex["present"].astype(bool) & (ex["in_heap"] < 0) & (act != ACTIVITIES.index("shelter"))
    for b in range(nt):
        d = np.hypot(*(tc[:, [c for c in range(nt) if c != b]] - tc[:, [b]]).transpose(2, 0, 1))
        ok[:, b] &= np.nan_to_num(np.nanmin(d, 1) if d.size else np.full(T, np.inf), nan=np.inf) > body_px
    return ok


def name(d: Path, learn: int) -> None:
    from vole.homecage.names import FilePictures, cage_tracks, file_fragments, learn_cage, name_file

    series = _series(d)
    body_px = 9.0 * SPEC.px_per_cm
    files = []
    for f in series["files"]:
        stem = Path(f["file"]).stem
        pred = load_tracks(d / f"{stem}_tracked.h5")
        fp = FilePictures.load(d / f"{stem}_pictures.npz")
        truth = load_tracks(d / f["truth"])
        ex = dict(np.load(d / f["extras"]))
        files.append((stem, pred, fp, file_fragments(fp, pred), truth, ex))
    if learn <= 0:  # the first files that hold enough pictures of the mice apart (a sleepy day gives none)
        total, learn = 0, 0
        while learn < len(files) and total < 1000:
            total += len(files[learn][2])
            learn += 1
    t = time.perf_counter()
    model, rec = learn_cage([(fp, fr, pred) for _, pred, fp, fr, _, _ in files[:learn]], 4)
    seconds_learn = time.perf_counter() - t
    # the person's naming, simulated: each group gets the drawn mouse most of its pictures were on
    emb, frags, g = rec.pop("_groups")
    learned = rec.pop("_files")
    votes = np.zeros((4, 4))
    base = 0
    for (_stem, pred, _fp, _fr, truth, _ex), (fp, fr) in zip(files[:learn], learned, strict=True):
        who = _truth_of_pred(pred, truth, body_px)
        for k in range(len(fp)):
            fi = fr.of[k]
            if fi < 0 or g.fragment_group[base + fi] < 0:
                continue
            b = who[int(fp.frame[k]), int(fp.animal[k])]
            if b >= 0:
                votes[g.fragment_group[base + fi], b] += 1
        base += len(fr)
    r, c = linear_sum_assignment(-votes)
    truth_names = files[0][4].individuals
    model = model.named({int(gr): truth_names[int(tb)] for gr, tb in zip(r, c, strict=True)})
    naming = {"votes_group_by_mouse": votes.astype(int).tolist(),
              "agreement": float(votes[r, c].sum() / max(votes.sum(), 1))}
    order = {nm: k for k, nm in enumerate(model.names)}
    to_truth = np.array([truth_names.index(nm) for nm in model.names])
    out_files = []
    for i, (stem, pred, fp, fr, truth, ex) in enumerate(files):
        t = time.perf_counter()
        res = name_file(model, fp, fr, pred, file=stem)
        sec = time.perf_counter() - t
        if i >= learn:
            model.refresh(res)
        who = _truth_of_pred(pred, truth, body_px)
        apart = _apart(truth, ex, body_px)
        T = min(pred.n_frames, truth.n_frames)
        right = wrong_sure = sure = total = 0
        for f in range(T):
            for a in range(pred.n_individuals):
                b = who[f, a]
                if b < 0 or not apart[f, b]:
                    continue
                total += 1
                guess = res.name[f, a]
                ok = guess >= 0 and to_truth[guess] == b
                right += ok
                if res.how[f, a] > 0:
                    sure += 1
                    wrong_sure += not ok
        # the file under the cage's names (what the measures read): a sure name must sit on its own mouse
        shown = cage_tracks(pred, res, model)
        sc = np.stack([shown.point("body_centre", k)[:T] for k in range(model.n)], 1)
        tc = np.stack([truth.point("body_centre", b)[:T] for b in range(truth.n_individuals)], 1)
        ns = shown.signals["name_sure"][:T]
        shown_sure = shown_wrong = 0
        for k in range(model.n):
            b = to_truth[k]
            m = (ns[:, k] > 0) & np.isfinite(sc[:, k]).all(1) & apart[:T, b]
            shown_sure += int(m.sum())
            dd = np.hypot(*(sc[m, k] - tc[m, b]).T)
            shown_wrong += int(np.sum(~(dd <= 0.5 * body_px)))
        hist = model.history[-1] if i >= learn and model.history else {}
        row = {"file": stem, "learned_from": i < learn, "mice_apart_frames": total,
               "names_right": right / total if total else None, "names_sure": sure / total if total else None,
               "sure_wrong": wrong_sure, "shown_sure": shown_sure, "shown_sure_wrong": shown_wrong,
               "exam": res.exam, "passed": res.passed, "drift": res.drift,
               "name_again": hist.get("name_again"), "sure_share_found": res.sure_share,
               "seconds_to_name": round(sec, 1), "identity_in_file": (pred.attrs.get("learned_identity") or {}).get(
                   "mode", (pred.attrs.get("learned_identity") or {}).get("why")), **res.record}
        out_files.append(row)
        print(f"{stem}: right {row['names_right']}, sure {row['names_sure']}, sure but wrong {wrong_sure}, "
              f"exam {res.exam}, drift {res.drift:.2f}, again {row['name_again']}", flush=True)
        if i == len(files) - 1:
            save_tracks(shown, d / f"{stem}_cage_names.h5")
    later = [r for r in out_files if not r["learned_from"] and r["mice_apart_frames"]]
    tot = sum(r["mice_apart_frames"] for r in later)
    summary = {
        "files_named": len(later),
        "names_right": sum(r["names_right"] * r["mice_apart_frames"] for r in later) / tot if tot else None,
        "names_sure": sum(r["names_sure"] * r["mice_apart_frames"] for r in later) / tot if tot else None,
        "sure_wrong_frames": sum(r["sure_wrong"] for r in later),
        "shown_sure_wrong_frames": sum(r["shown_sure_wrong"] for r in later),
        "files_failed_exam": sum(not r["passed"] for r in later),
        "files_name_again": sum(bool(r["name_again"]) for r in later),
    }
    result = {"spec": SPEC.to_dict(), "learn_files": learn, "seconds_learn": round(seconds_learn, 1),
              "learn_record": {k: v for k, v in rec.items() if not k.startswith("_")}, "naming": naming,
              "model": {"names": model.names, "baseline": model.baseline, "network": model.network},
              "order": order, "files": out_files, "summary": summary}
    out = REPO / "eval" / "results" / "homecage" / "h3_names.json"
    out.write_text(json.dumps(result, indent=1, default=float), encoding="utf-8")
    print(json.dumps(summary, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["render", "track", "pictures", "name"])
    ap.add_argument("--data")
    ap.add_argument("--learn", type=int, default=5)
    a = ap.parse_args()
    d = data_dir(a.data)
    if a.what == "render":
        render(d)
    elif a.what == "track":
        track(d)
    elif a.what == "pictures":
        pictures(d)
    else:
        name(d, a.learn)


if __name__ == "__main__":
    main()
