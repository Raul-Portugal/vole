"""Home-cage step H0 (docs/HOMECAGE.md): today's several-animal tracker on drawn home-cage files.

    uv run --extra train python eval/tools/homecage_baseline.py render [--data DIR]
    uv run --extra train python eval/tools/homecage_baseline.py track [--case NAME|all] [--identity off|auto] [--data DIR]
    uv run python eval/tools/homecage_baseline.py score [--data DIR] [--tag TAG]

Cases (four marked mice, 15 fps, drawn by ``vole.synth.homecage``):
  day_hour   one hour at ZT3-4 (mostly asleep in one heap: the long-rest case)
  night      20 minutes from lights-off (busy)
  change     20 minutes in the light phase with a cage change 5 minutes in (mice out 60 s)

Large files go to ``--data`` (default ``$VOLE_DATA/homecage/h0`` or ``eval/out/homecage/h0``). Scores per
case: each mouse found (within half a body length of a tracked animal) overall and by what the truth says it
was doing (apart, in a heap, in the shelter), centre error, positions where no mouse is, names right,
name changes (listed or not), contacts and contacts listed per hour. Results in
``eval/results/homecage/h0_<identity><tag>.json``.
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

CASES = {
    "day_hour": HomeCageSpec(cage="day", seed=11, start="2026-12-02T10:00:00", file_s=3600, period_s=3600),
    "night": HomeCageSpec(cage="night", seed=12, start="2026-12-02T19:00:00", file_s=1200, period_s=1200),
    "change": HomeCageSpec(cage="change", seed=13, start="2026-12-02T09:55:00", file_s=1200, period_s=1200,
                           cage_changes=(CageChange(at_s=300, out_s=60, empty_s=30),)),
}


def data_dir(arg: str | None) -> Path:
    if arg:
        return Path(arg)
    root = os.environ.get("VOLE_DATA")
    return (Path(root) / "homecage" / "h0") if root else REPO / "eval" / "out" / "homecage" / "h0"


def _case_files(d: Path, name: str) -> tuple[Path, dict]:
    series = json.loads((d / name / f"{CASES[name].cage}_series.json").read_text())
    return d / name, series


def render(d: Path) -> None:
    for name, spec in CASES.items():
        t = time.perf_counter()
        render_homecage(spec, d / name)
        print(f"{name}: drawn in {time.perf_counter() - t:.0f} s")


def _mask(series: dict, size: tuple[int, int]) -> np.ndarray:
    z = series["files"][0]["zones"]["0"]
    m = np.zeros((size[1], size[0]), np.uint8)
    cv2.fillPoly(m, [np.round(np.array(z["floor"])).astype(np.int32)], 1)
    return m.astype(bool)


def track(d: Path, cases: list[str], identity: str, tag: str) -> None:
    from vole.tracking.classical.multi import track_video_multi
    from vole.tracking.context import TrackerContext

    for name in cases:
        folder, series = _case_files(d, name)
        f = series["files"][0]
        spec = CASES[name]
        ctx = TrackerContext(arena_mask=_mask(series, tuple(series["size"])), px_per_cm=spec.px_per_cm,
                             polarity="dark", n_animals=4, animal_length_cm=9.0)
        t = time.perf_counter()
        tracks = track_video_multi(folder / f["file"], ctx, learned_identity=identity)
        tracks.attrs["seconds_to_track"] = time.perf_counter() - t
        save_tracks(tracks, folder / f"tracked_{identity}{tag}.h5")
        print(f"{name}: tracked in {tracks.attrs['seconds_to_track']:.0f} s ({tracks.n_frames} frames)")


def _by_condition(pred, truth, ex: dict, body_px: float) -> dict:
    """Found and centre error by what each mouse was doing (from the truth)."""
    act = ex["activity"]
    heap = ex["in_heap"] >= 0
    shelter = ex["in_shelter"]
    cond = {"apart": (~heap) & (~shelter) & (act != ACTIVITIES.index("absent")),
            "heap": heap, "shelter": shelter & ~heap}
    pc = np.stack([pred.point("body_centre", a) for a in range(pred.n_individuals)], 1)
    tc = np.stack([truth.point("body_centre", b) for b in range(truth.n_individuals)], 1)
    n = min(len(pc), len(tc))
    got = np.zeros(tc.shape[:2][:1] + (truth.n_individuals,), bool)[:n]
    err = np.full(got.shape, np.nan)
    for f in range(n):
        tp_ok = np.isfinite(tc[f]).all(1)
        pp_ok = np.isfinite(pc[f]).all(1)
        if not tp_ok.any() or not pp_ok.any():
            continue
        ti, pi = np.flatnonzero(tp_ok), np.flatnonzero(pp_ok)
        dd = np.hypot(*(pc[f][pi][:, None] - tc[f][ti][None]).transpose(2, 0, 1))
        r, c = linear_sum_assignment(dd)
        for a, b in zip(r, c, strict=True):
            if dd[a, b] <= 0.5 * body_px:
                got[f, ti[b]] = True
                err[f, ti[b]] = dd[a, b]
    out = {}
    for k, sel in cond.items():
        sel = sel[:n]
        if sel.sum() == 0:
            out[k] = {"mouse_frames": 0}
            continue
        e = err[sel & got]
        out[k] = {"mouse_frames": int(sel.sum()), "share_of_mouse_frames": float(sel.sum() / max(1, (act[:n] != 0).sum())),
                  "found": float(got[sel].mean()),
                  "centre_error_median_px": float(np.median(e)) if len(e) else None,
                  "centre_error_p95_body_lengths": float(np.percentile(e, 95) / body_px) if len(e) else None}
    return out


def score(d: Path, identity: str, tag: str) -> dict:
    res = {}
    for name in CASES:
        folder, series = _case_files(d, name)
        p = folder / f"tracked_{identity}{tag}.h5"
        if not p.exists():
            continue
        f = series["files"][0]
        pred = load_tracks(p)
        truth = load_tracks(folder / f["truth"])
        ex = dict(np.load(folder / f["extras"]))
        spec = CASES[name]
        body_px = 9.0 * spec.px_per_cm
        ident = identity_metrics(pred, truth, body_px)
        ident.pop("changes")
        res[name] = {
            "frames": int(pred.n_frames), "seconds_to_track": pred.attrs.get("seconds_to_track"),
            "frames_per_s": pred.n_frames / pred.attrs["seconds_to_track"] if pred.attrs.get("seconds_to_track") else None,
            "truth_share_in_heap": float((ex["in_heap"] >= 0).mean()),
            "positions": position_metrics(pred, truth, body_px, spec.px_per_cm),
            "by_condition": _by_condition(pred, truth, ex, body_px),
            "identity": ident,
            "learned_identity": {k: v for k, v in (pred.attrs.get("learned_identity") or {}).items()
                                 if not isinstance(v, (list, dict))},
            "finder": (pred.attrs.get("finder") or {}).get("chosen"),
        }
    out = REPO / "eval" / "results" / "homecage"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"h0_{identity}{tag}.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["render", "track", "score"])
    ap.add_argument("--data")
    ap.add_argument("--case", default="all")
    ap.add_argument("--identity", default="off")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    d = data_dir(a.data)
    if a.what == "render":
        render(d)
    elif a.what == "track":
        track(d, list(CASES) if a.case == "all" else [a.case], a.identity, a.tag)
    else:
        score(d, a.identity, a.tag)


if __name__ == "__main__":
    main()
