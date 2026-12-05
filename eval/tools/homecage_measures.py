"""Home-cage step H4 (docs/HOMECAGE.md): each measure from tracking against the same measure from the drawn truth.

    uv run python eval/tools/homecage_measures.py [--data DIR]

Uses the drawn hours of H2 (``eval/tools/homecage_find.py``, tracked with ``--mode cage``): ``asleep`` (an hour at
ZT3, the mice asleep in one heap nearly all of it), ``night`` (20 minutes from lights-off, busy) and ``change``
(20 minutes with a cage change). The truth is put in the same form as the tracking: a mouse in a heap of three or
more has no position and carries ``heap_size`` and the heap's middle, as H2 reports heaps; the tracked mice are
matched to the drawn mice by the names that agree most. Per drawn mouse, over the whole file: distance, time moving,
asleep (alone, in a heap), sleep bouts, time in each zone; per pair, time near. Results in
``eval/results/homecage/h4_measures.json``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "eval" / "tools"))

from vole.evaluation.identity import identity_metrics  # noqa: E402
from vole.homecage import measures as hm  # noqa: E402
from vole.homecage.clock import LightSchedule  # noqa: E402
from vole.tracks import FrameState, load_tracks  # noqa: E402

CASES = {"asleep": "asleep", "night": "night", "change": "change"}
HEAP_MIN = 3
ZONES = ("shelter", "nest", "food_window", "spout")
COMPARE = ("distance_cm", "moving_s", "asleep_s", "asleep_alone_s", "asleep_in_heap_s", "sleep_bouts",
           "in_heap_s", "seen_s", *(f"zone_{z}_s" for z in ZONES), "zone_shelter_not_seen_s")


def data_dir(arg: str | None) -> Path:
    if arg:
        return Path(arg)
    root = os.environ.get("VOLE_DATA")
    return (Path(root) / "homecage" / "h2") if root else REPO / "eval" / "out" / "homecage" / "h2"


def _file(folder: Path) -> tuple[dict, dict]:
    series = json.loads(next(folder.glob("*_series.json")).read_text())
    hours = [f for f in series["files"] if Path(folder / f["file"]).exists()]
    f = max(hours, key=lambda x: (folder / x["file"]).stat().st_size)  # the full-length file that was tracked
    return series, f


def truth_as_tracked(truth, ex: dict):  # noqa: ANN001, ANN201
    """The drawn truth in the tracking's form: heap members (three or more) without positions, with
    ``heap_size`` and the heap's middle; absent mice not found."""
    import copy

    tr = copy.deepcopy(truth)
    T, n = tr.n_frames, tr.n_individuals
    c = np.stack([truth.point("body_centre", a) for a in range(n)], 1)
    heap = (ex["in_heap"][:T] >= 0) & (ex["heap_size"][:T] >= HEAP_MIN)
    gx = np.full((T, n), np.nan, np.float32)
    gy = np.full((T, n), np.nan, np.float32)
    for f in np.flatnonzero(heap.any(1)):
        for h in np.unique(ex["in_heap"][f][heap[f]]):
            who = heap[f] & (ex["in_heap"][f] == h)
            gx[f, who], gy[f, who] = np.nanmean(c[f, who, 0]), np.nanmean(c[f, who, 1])
    gone = heap | ~ex["present"][:T].astype(bool)
    tr.position[gone] = np.nan
    tr.state[gone] = FrameState.NOT_FOUND
    tr.signals["heap_size"] = np.where(heap, ex["heap_size"][:T], 0).astype(np.float32)
    tr.signals["group_x"], tr.signals["group_y"] = gx, gy
    return tr


def _totals(rows: list[dict]) -> dict:
    out: dict = {}
    for r in rows:
        if r["measure"] in ("speed_moving_cm_s", "sleep_bout_mean_s", "sleep_bouts_per_h_asleep"):
            continue
        out.setdefault(r["mouse"], {}).setdefault(r["measure"], 0.0)
        out[r["mouse"]][r["measure"]] += r["value"]
    return out


def compare(folder: Path, tracked: str = "tracked_cage") -> dict | None:
    p = folder / f"{tracked}.h5"
    if not p.exists():
        return None
    series, f = _file(folder)
    spec = series["spec"]
    px = float(spec["px_per_cm"])
    zones_all = next(iter(f["zones"].values()))
    zones = {z: zones_all[z] for z in ZONES if z in zones_all}
    sched = LightSchedule(spec.get("lights_on", "07:00"), float(spec.get("light_hours", 12.0)))
    start = dt.datetime.fromisoformat(f["start"])
    pred = load_tracks(p)
    truth = load_tracks(folder / f["truth"])
    ex = dict(np.load(folder / f["extras"]))
    T = min(pred.n_frames, truth.n_frames)
    truth_t = truth_as_tracked(truth, ex)
    step = int(pred.attrs.get("frame_step", 1))
    if step > 1:  # tracked on every step-th frame: names matched on those frames
        from homecage_find import rows_of

        naming = identity_metrics(pred, rows_of(truth, pred.frame), 9.0 * px)["naming"]
    else:
        naming = identity_metrics(pred, truth, 9.0 * px)["naming"]  # tracked animal -> drawn mouse
    rows_p = hm.file_rows(pred, start, sched, px, zones)
    rows_t = hm.file_rows(truth_t, start, sched, px, zones)
    tp, tt = _totals(rows_p), _totals(rows_t)
    rename = {pred.individuals[a]: truth.individuals[b] for a, b in naming.items()}
    per_mouse = {}
    for m in truth.individuals:
        mine = next((k for k, v in rename.items() if v == m), None)
        per_mouse[m] = {k: {"truth": round(tt[m].get(k, 0.0), 1),
                            "tracked": None if mine is None else round(tp[mine].get(k, 0.0), 1)} for k in COMPARE}
    pairs = {}
    for k, v in tp.items():
        if "+" not in k:
            continue
        a, b = k.split("+")
        if a in rename and b in rename:
            key = "+".join(sorted([rename[a], rename[b]]))
            pairs[key] = {"tracked": round(v["near_s"], 1)}
    for k, v in tt.items():
        if "+" in k:
            pairs.setdefault("+".join(sorted(k.split("+"))), {})["truth"] = round(v["near_s"], 1)
    agg = {}
    for k in COMPARE:
        tru = sum(per_mouse[m][k]["truth"] for m in per_mouse)
        trk = sum(per_mouse[m][k]["tracked"] or 0.0 for m in per_mouse)
        agg[k] = {"truth": round(tru, 1), "tracked": round(trk, 1),
                  "ratio": round(trk / tru, 3) if tru else None}
    near_t = sum(v.get("truth", 0.0) for v in pairs.values())
    near_p = sum(v.get("tracked", 0.0) for v in pairs.values())
    agg["near_s_all_pairs"] = {"truth": round(near_t, 1), "tracked": round(near_p, 1),
                               "ratio": round(near_p / near_t, 3) if near_t else None}
    return {"file": f["file"], "seconds": float(truth.time_s[T - 1] - truth.time_s[0]), "all_mice": agg,
            "per_mouse": per_mouse, "pairs": pairs, "settings": hm.settings_record()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--every", type=int, default=1, help="the tracking on every n-th frame (H5)")
    a = ap.parse_args()
    d = data_dir(a.data)
    res = {}
    for name in CASES:
        r = compare(d / name, "tracked_cage" if a.every <= 1 else f"tracked_cage_e{a.every}")
        if r is None:
            continue
        res[name] = r
        print(name, json.dumps(r["all_mice"]), flush=True)
    out = REPO / "eval" / "results" / "homecage" / ("h4_measures.json" if a.every <= 1 else f"h4_measures_e{a.every}.json")
    out.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
