"""Home-cage step H2 (docs/HOMECAGE.md): finding four mice in a home cage, heaps reported as heaps.

    uv run python eval/tools/homecage_find.py render [--case NAME|all] [--data DIR]
    uv run --extra train python eval/tools/homecage_find.py track [--case NAME|all] [--mode cage|plain] [--data DIR]
    uv run python eval/tools/homecage_find.py score [--mode cage|plain] [--data DIR]

Cases (drawn by ``vole.synth.homecage``; four marked mice, 15 fps):
  asleep      one full hour at ZT3 (the mice asleep in one heap nearly all of it) inside a day of hourly files
              drawn 40 s long each (22:00 the day before to 22:00), so the hours around it can be used
  asleep_moved  the same, but the mice carried the nest to another corner at 03:00, seven hours before: the
              earlier hours show the nest where it no longer is
  night       20 minutes from lights-off (busy), a single file
  change      20 minutes with a cage change 5 minutes in (mice out 60 s, cage empty 30 s), a single file

``--mode cage`` tracks with ``CageOptions`` (frames from the other hours within 12 h, heaps of three or more
reported as heaps, start before every mouse was seen apart, a cage change in the file found and the empty cage
learned again after it); ``plain`` as every other test is tracked (the H0
baseline). Scores per case: each mouse found or accounted for (found apart within half a body length; or reported
in a heap whose middle is within a body length), positions reported for mice that were in a heap of three or more,
positions where no mouse was, centre error, names and contacts. Results in
``eval/results/homecage/h2_<mode>.json``. Large files in ``--data`` (default ``$VOLE_DATA/homecage/h2``).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from vole.evaluation.identity import identity_metrics, position_metrics  # noqa: E402
from vole.synth.homecage import ACTIVITIES, CageChange, HomeCageSpec, render_homecage  # noqa: E402
from vole.tracks import load_tracks, save_tracks  # noqa: E402

DAY = dict(seed=11, start="2026-12-01T22:00:00", n_files=25, short_s=40.0, full_files=(12,))
CASES: dict[str, tuple[HomeCageSpec, int]] = {
    "asleep": (HomeCageSpec(cage="asleep", **DAY), 12),
    "asleep_moved": (HomeCageSpec(cage="moved", nest_moves_s=(5 * 3600.0,), **DAY), 12),
    "night": (HomeCageSpec(cage="night", seed=12, start="2026-12-02T19:00:00", file_s=1200, period_s=1200), 0),
    "change": (HomeCageSpec(cage="change", seed=13, start="2026-12-02T09:55:00", file_s=1200, period_s=1200,
                            cage_changes=(CageChange(at_s=300, out_s=60, empty_s=30),)), 0),
}
HEAP_MIN = 3


def data_dir(arg: str | None) -> Path:
    if arg:
        return Path(arg)
    root = os.environ.get("VOLE_DATA")
    return (Path(root) / "homecage" / "h2") if root else REPO / "eval" / "out" / "homecage" / "h2"


def _series(d: Path, name: str) -> tuple[Path, dict, dict]:
    spec, target = CASES[name]
    folder = d / name
    series = json.loads((folder / f"{spec.cage}_series.json").read_text())
    f = next(x for x in series["files"] if x["index"] == target) if "index" in series["files"][0] else series["files"][target]
    return folder, series, f


def _mask(f: dict, size: tuple[int, int]) -> np.ndarray:
    z = next(iter(f["zones"].values()))
    m = np.zeros((size[1], size[0]), np.uint8)
    cv2.fillPoly(m, [np.round(np.array(z["floor"])).astype(np.int32)], 1)
    return m.astype(bool)


def render(d: Path, cases: list[str]) -> None:
    for name in cases:
        t = time.perf_counter()
        render_homecage(CASES[name][0], d / name)
        print(f"{name}: drawn in {time.perf_counter() - t:.0f} s", flush=True)


def _name(mode: str, every: int) -> str:
    return mode if every <= 1 else f"{mode}_e{every}"


def rows_of(tracks, frames: np.ndarray):  # noqa: ANN001, ANN201
    """The truth on the video frames the tracking kept (every n-th, H5)."""
    import dataclasses

    from vole.tracks import Outlines

    k = np.asarray(frames, int)
    per = {f: getattr(tracks, f)[k] for f in ("time_s", "frame", "position", "confidence", "state",
                                              "frame_confidence", "area", "orientation", "length", "width")}
    return dataclasses.replace(tracks, **per, outlines=Outlines.empty(len(k), tracks.n_individuals),
                               signals={key: v[k] for key, v in tracks.signals.items()}, attrs=dict(tracks.attrs))


def track(d: Path, cases: list[str], mode: str, every: int = 1) -> None:
    from vole.homecage import scan_folder
    from vole.homecage.background import other_samples
    from vole.homecage.scenes import scene_changes
    from vole.tracking.classical.multi import CageOptions, track_video_multi
    from vole.tracking.context import TrackerContext

    for name in cases:
        folder, series, f = _series(d, name)
        spec = CASES[name][0]
        ctx = TrackerContext(arena_mask=_mask(f, tuple(series["size"])), px_per_cm=spec.px_per_cm,
                             polarity="dark", n_animals=4, animal_length_cm=9.0)
        cage = None
        t = time.perf_counter()
        if mode == "cage":
            tl = scan_folder(folder, now=time.time() + 1e6)
            others = other_samples(tl, folder / f["file"], ctx, cache_dir=folder / "samples")
            cuts = tuple(c["frame"] for c in scene_changes(folder / f["file"], ctx))
            cage = CageOptions(other_samples=others, heap_min=HEAP_MIN, scene_changes=cuts, every=every)
        tracks = track_video_multi(folder / f["file"], ctx, learned_identity="off", cage=cage)
        tracks.attrs["seconds_to_track"] = time.perf_counter() - t
        save_tracks(tracks, folder / f"tracked_{_name(mode, every)}.h5")
        hc = tracks.attrs.get("home_cage") or {}
        print(f"{name}: tracked in {tracks.attrs['seconds_to_track']:.0f} s ({tracks.n_frames} frames); "
              f"repaired {((hc.get('absorbed') or {}).get('repaired_px'))} px", flush=True)


def _accounted(pred, truth, ex: dict, body_px: float) -> dict:
    """Per truth mouse and frame: found (a reported position within half a body length, one to one), in a heap
    (a mouse reported in a heap whose middle is within a body length, one to one with the rest), or neither."""
    T = min(pred.n_frames, truth.n_frames)
    nt, npred = truth.n_individuals, pred.n_individuals
    tc = np.stack([truth.point("body_centre", b)[:T] for b in range(nt)], 1)
    pc = np.stack([pred.point("body_centre", a)[:T] for a in range(npred)], 1)
    gs = pred.signals.get("heap_size")
    gx, gy = pred.signals.get("group_x"), pred.signals.get("group_y")
    present = ex["present"][:T].astype(bool) & np.isfinite(tc).all(2)
    in_heap = (ex["in_heap"][:T] >= 0) & (ex["heap_size"][:T] >= HEAP_MIN)
    found = np.zeros((T, nt), bool)
    heaped = np.zeros((T, nt), bool)
    pos_in_heap = 0  # positions reported for a mouse that was in a heap of HEAP_MIN or more
    stray = 0  # positions reported far from every mouse
    err = []
    for f in range(T):
        ti = np.flatnonzero(present[f])
        pi = np.flatnonzero(np.isfinite(pc[f]).all(1))
        used_t: set[int] = set()
        if len(pi):
            if len(ti):
                dd = np.hypot(*(pc[f][pi][:, None] - tc[f][ti][None]).transpose(2, 0, 1))
                r, c = linear_sum_assignment(dd)
                ok = dd[r, c] <= 0.5 * body_px
                for a, b, good in zip(r, c, ok, strict=True):
                    if good:
                        found[f, ti[b]] = True
                        used_t.add(int(ti[b]))
                        err.append(dd[a, b])
                        pos_in_heap += int(in_heap[f, ti[b]])
                stray += int(len(pi) - ok.sum())
            else:
                stray += len(pi)
        if gs is None:
            continue
        hi = np.flatnonzero((gs[f] >= HEAP_MIN) & np.isfinite(gx[f]))
        rest = [b for b in ti if b not in used_t]
        if len(hi) and rest:
            g = np.c_[gx[f][hi], gy[f][hi]]
            dd = np.hypot(*(g[:, None] - tc[f][rest][None]).transpose(2, 0, 1))
            r, c = linear_sum_assignment(dd)
            for a, b in zip(r, c, strict=True):
                if dd[a, b] <= 1.0 * body_px:
                    heaped[f, rest[b]] = True
    n_present = int(present.sum())
    acc = found | heaped
    by = {}
    for k, sel in {"heap": in_heap & present, "apart": present & ~in_heap & ~ex["in_shelter"][:T].astype(bool),
                   "shelter": present & ex["in_shelter"][:T].astype(bool) & ~in_heap}.items():
        by[k] = {"mouse_frames": int(sel.sum()), "found": float(found[sel].mean()) if sel.any() else None,
                 "accounted": float(acc[sel].mean()) if sel.any() else None}
    return {"mouse_frames": n_present, "found": float(found[present].mean()) if n_present else None,
            "in_heap_reported": float(heaped[present].mean()) if n_present else None,
            "accounted": float(acc[present].mean()) if n_present else None,
            "positions_for_mice_in_heaps": pos_in_heap, "stray_positions": stray,
            "stray_per_hour": stray / max(T / 15.0 / 3600.0, 1e-9),
            "centre_error_median_px": float(np.median(err)) if err else None, "by_condition": by}


def score(d: Path, mode: str, every: int = 1) -> dict:
    res = {}
    for name in CASES:
        try:
            folder, series, f = _series(d, name)
        except FileNotFoundError:
            continue
        p = folder / f"tracked_{_name(mode, every)}.h5"
        if not p.exists():
            continue
        pred = load_tracks(p)
        truth = load_tracks(folder / f["truth"])
        ex = dict(np.load(folder / f["extras"]))
        if every > 1:  # judge on the frames tracked
            truth = rows_of(truth, pred.frame)
            per_frame = len(ex["present"])
            ex = {k: v[pred.frame] if v.ndim and len(v) == per_frame else v for k, v in ex.items()}
        spec = CASES[name][0]
        body_px = 9.0 * spec.px_per_cm
        ident = identity_metrics(pred, truth, body_px)
        ident.pop("changes", None)
        secs = pred.attrs.get("seconds_to_track")
        res[name] = {
            "frames": int(pred.n_frames), "seconds_to_track": secs,
            "frames_per_s": pred.n_frames / secs if secs else None,
            "truth": {"share_in_heap_3plus": float(((ex["in_heap"] >= 0) & (ex["heap_size"] >= HEAP_MIN)).mean()),
                      "share_in_shelter": float(ex["in_shelter"].mean()),
                      "share_absent": float((ex["activity"] == ACTIVITIES.index("absent")).mean())},
            "accounted": _accounted(pred, truth, ex, body_px),
            "positions": position_metrics(pred, truth, body_px, spec.px_per_cm),
            "identity": ident,
            "home_cage": pred.attrs.get("home_cage"),
            "finder": (pred.attrs.get("finder") or {}).get("chosen"),
        }
    out = REPO / "eval" / "results" / "homecage"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"h2_{_name(mode, every)}.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["render", "track", "score"])
    ap.add_argument("--data")
    ap.add_argument("--case", default="all")
    ap.add_argument("--mode", default="cage", choices=["cage", "plain"])
    ap.add_argument("--every", type=int, default=1, help="cage mode: follow every n-th frame (H5)")
    a = ap.parse_args()
    d = data_dir(a.data)
    cases = list(CASES) if a.case == "all" else a.case.split(",")
    if a.what == "render":
        render(d, cases)
    elif a.what == "track":
        track(d, cases, a.mode, a.every)
    else:
        score(d, a.mode, a.every)


if __name__ == "__main__":
    main()
