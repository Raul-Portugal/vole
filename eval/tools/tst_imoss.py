"""Tail-suspension immobility against a person and a force sensor: the iMOSS videos.

iMOSS (Ye et al. 2026, Frontiers in Behavioral Neuroscience; github.com/addy9908/iMOSS, release
V1.0.0, MIT): four side-view videos (1920x1080, 30 fps), four male C57BL/6J mice each (M01-M16),
hung together when a shelf under them is pulled away, tails in a climbing tube, a load cell under
each mouse (80 Hz). Scoring by a person: frame by frame for M05-M08 (video TST2), total immobile
seconds for all 16 (``immobility_threshold_data.xlsx``, column Manual_Time).

    uv run --with openpyxl python eval/tools/tst_imoss.py prepare   # xlsx -> eval/data/imoss/labels.json
    uv run python eval/tools/tst_imoss.py track [--reuse]           # compartment tracker per video
    uv run python eval/tools/tst_imoss.py score [--signal flow_residual] [--record]

Windows. The person's window of a scored mouse starts at the first frame they marked and lasts 360 s
of the camera's clock (as iMOSS-MV writes it). For the 12 mice with totals only, the window is the one
iMOSS-AS finds from the load cell (its own automatic start, re-implemented here); on M05-M08 that start
is compared with the person's. "Vole's own start" is what the application would use (present for 5 s).

The sensor's immobility is iMOSS-AS re-implemented (band-pass 1-20 Hz, |signal| > 0.792 g is a spike,
spikes closer than 1.8 s make the time between them mobile): an instrument, reported apart from the
person.

Data in ``eval/data/imoss/`` (not in git); outputs in ``eval/out/tst_imoss/``; ``--record`` copies the
summary to ``eval/results/tst_imoss/``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from vole.arena import Arena  # noqa: E402
from vole.measures import ImmobilityRule, immobility  # noqa: E402
from vole.measures.immobility import frame_durations, shortened  # noqa: E402
from vole.tracking.compartments import track_compartments  # noqa: E402
from vole.tracks import load_tracks, save_tracks  # noqa: E402

DATA = ROOT / "eval/data/imoss"
OUT = ROOT / "eval/out/tst_imoss"
RESULTS = ROOT / "eval/results/tst_imoss"
SESSIONS = {
    "TST1": "2025-03-28T10_10_53",
    "TST2": "2025-03-28T10_33_10",
    "TST3": "2025-03-28T11_16_51",
    "TST4": "2025-03-28T11_38_18",
}
SCORED = ("M05", "M06", "M07", "M08")  # frame by frame (TST2)
DURATION_S = 360.0
THRESHOLDS = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0, 8.0]
FLOW_THRESHOLDS = [0.16, 0.2, 0.22, 0.24, 0.26, 0.28, 0.3, 0.32, 0.35, 0.4, 0.45, 0.5]  # flow_residual
DEFAULT = 3.5


def mice(session: str) -> list[str]:
    k = int(session[-1])
    return [f"M{4 * (k - 1) + j:02d}" for j in range(1, 5)]


def video(session: str) -> Path:
    return DATA / f"ZY_{session}_{SESSIONS[session]}.avi"


def compartments() -> Arena:
    """The person's boxes for TST2 (``*_rois.csv``), used for all four sessions (same rig, same
    day; checked by eye on a frame of each)."""
    rows = list(csv.DictReader(open(DATA / f"ZY_TST2_{SESSIONS['TST2']}_rois.csv")))
    zones = {}
    for k, r in enumerate(rows, start=1):
        x, y, w, h = (float(r[c]) for c in ("X", "Y", "Width", "Height"))
        zones[f"compartment_{k}"] = np.array([(x, y), (x + w, y), (x + w, y + h), (x, y + h)], float)
    return Arena(name="imoss", zones=zones, kind="compartments")


# ---------------------------------------------------------------- prepare (needs openpyxl)

def prepare() -> None:
    import openpyxl

    out: dict = {"manual_total_s": {}, "frames": {}}
    wb = openpyxl.load_workbook(DATA / "immobility_threshold_data.xlsx", read_only=True)
    for row in list(wb.worksheets[0].iter_rows(values_only=True))[1:]:
        if row[0] and row[3] is not None:
            out["manual_total_s"][str(row[0])] = float(row[3])
    for m in SCORED:
        wb = openpyxl.load_workbook(DATA / f"ZY_TST2_{SESSIONS['TST2']}_{m}.xlsx", read_only=True)
        rows = list(wb["Summary"].iter_rows(values_only=True))
        head = rows[0]
        fi, ii, ti = head.index("Frame"), head.index("Immobility"), head.index("Time(s)")
        out["frames"][m] = {"frame": [int(r[fi]) for r in rows[1:]], "immobile": [int(r[ii]) for r in rows[1:]],
                            "time_s": [float(r[ti]) for r in rows[1:]]}
    (DATA / "labels.json").write_text(json.dumps(out))
    print("wrote", DATA / "labels.json", {m: sum(v["immobile"]) / 30 for m, v in out["frames"].items()})


# ---------------------------------------------------------------- the sensor (iMOSS-AS)

def _load_csv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    t, v = [], []
    with open(path) as f:
        r = csv.reader(f)
        next(r)
        for row in r:
            t.append(float(row[1]) / 1000.0)
            v.append(float(row[2]))
    return np.asarray(t), np.asarray(v)


def camera_times(session: str) -> np.ndarray:
    """Camera clock (s) of each video frame, frame 0 first."""
    t, _ = _load_csv(DATA / f"Raw_Behavior_data/iMOSS_validation/ZY_{session}_cam_{SESSIONS[session]}.csv")
    return t


def load_cell(session: str, mouse: str) -> tuple[np.ndarray, np.ndarray]:
    j = mice(session).index(mouse) + 1
    t, v = _load_csv(DATA / f"Raw_Behavior_data/iMOSS_validation/ZY_{session}_{mouse}_{j}_{SESSIONS[session]}.csv")
    return t, v / 1000.0  # grams, as iMOSS-AS


def sensor_start(t: np.ndarray, g: np.ndarray) -> float:
    """iMOSS-AS's automatic start: the over-smoothed load stays above a level for 270 s from a
    provisional start; then the first sample above the quietest 800 samples' mean."""
    from scipy import signal as sps

    step = float(np.mean(np.diff(t)))
    flat = sps.filtfilt(np.ones(100) / 100, 1, g)
    level = flat.mean() * 0.9 + flat.min() * 0.1
    need = int(270 / step)
    above = (flat > level).astype(int)
    run = np.convolve(above[::-1], np.ones(need, int), mode="full")[:len(above)][::-1]
    ok = np.flatnonzero(run == need)
    i0 = int(ok[0]) if len(ok) else 0
    tail = g[i0:]
    third = len(tail) // 3
    mid = tail[third:len(tail) - third]
    s = np.array([np.std(g[max(i0 + third + k - 125, 0):i0 + third + k + 125]) for k in range(len(mid))])
    base = mid[np.argsort(s)[:800]].mean()
    above_base = np.flatnonzero(tail > base)
    return float(t[i0 + above_base[0]]) if len(above_base) else float(t[i0])


def sensor_immobile(t: np.ndarray, g: np.ndarray, start: float, threshold: float = 0.792,
                    gap: float = 1.8) -> tuple[np.ndarray, np.ndarray]:
    """iMOSS-AS's filtered rule within [start, start + 360]: the sample times and immobile flags."""
    from scipy import signal as sps

    inside = (t >= start) & (t <= start + DURATION_S)
    tt, gg = t[inside], g[inside]
    step = float(np.mean(np.diff(t)))
    fs = int(1 / step)
    b, a = sps.butter(4, [1 / (0.5 * fs), 20 / (0.5 * fs)], btype="band")
    f = sps.filtfilt(b, a, gg)
    spikes = tt[np.abs(f) > threshold]
    imm = np.ones(len(tt), bool)
    if len(spikes) == 0:
        return tt, imm
    for a_, b_ in zip(spikes[:-1], spikes[1:], strict=True):
        if b_ - a_ < gap:
            imm[(tt >= a_) & (tt <= b_)] = False
    imm[tt < spikes[0]] = False
    if DURATION_S - (spikes[-1] - tt[0]) < gap:
        imm[tt > spikes[-1]] = False
    return tt, imm


# ---------------------------------------------------------------- tracking

def track(reuse: bool) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    arena = compartments()
    for s in SESSIONS:
        v = video(s)
        out = OUT / f"{s}_tracks.h5"
        if not v.exists():
            print("missing", v)
            continue
        if reuse and out.exists():
            continue
        t0 = time.time()
        tracks = track_compartments(v, arena)
        save_tracks(tracks, out)
        print(f"{s}: {time.time() - t0:.0f} s, starts {tracks.attrs['trial_starts_s']}", flush=True)


# ---------------------------------------------------------------- scoring

def _stats(a: list[float], b: list[float]) -> dict:
    """Software ``a`` against reference ``b``: r, bias, limits of agreement, mean absolute error."""
    x, y = np.asarray(a, float), np.asarray(b, float)
    d = x - y
    r = float(np.corrcoef(x, y)[0, 1]) if len(x) > 2 and x.std() > 0 and y.std() > 0 else math.nan
    return {"n": len(x), "r": round(r, 3), "bias_s": round(float(d.mean()), 1),
            "loa_s": [round(float(d.mean() - 1.96 * d.std(ddof=1)), 1), round(float(d.mean() + 1.96 * d.std(ddof=1)), 1)],
            "mae_s": round(float(np.abs(d).mean()), 1), "max_abs_s": round(float(np.abs(d).max()), 1)}


def _kappa(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(bool), b.astype(bool)
    po = float((a == b).mean())
    pe = float(a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()))
    return round((po - pe) / (1 - pe), 3) if pe < 1 else math.nan


def _bouts(flags: np.ndarray, times: np.ndarray, step: float) -> dict:
    """Latency to the first immobile stretch of at least 1 s, longest stretch, and stretches."""
    edges = np.diff(np.concatenate([[0], flags.astype(np.int8), [0]]))
    runs = [(a, b) for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True)]
    runs = [(a, b) for a, b in runs if (b - a) * step >= 1.0]
    return {"latency_s": round(float(times[runs[0][0]] - times[0]), 1) if runs else math.nan,
            "longest_s": round(max(((b - a) * step for a, b in runs), default=0.0), 1),
            "stretches": len(runs)}


def _seconds(flags: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Per whole second of the window: immobile for at least half of it."""
    sec = ((times - times[0]) // 1).astype(int)
    n = int(sec.max()) + 1
    tot = np.bincount(sec, minlength=n)
    imm = np.bincount(sec, weights=flags.astype(float), minlength=n)
    return (imm / np.maximum(tot, 1)) >= 0.5


def score(signal: str, record: bool) -> dict:
    global THRESHOLDS
    if signal == "flow_residual":
        THRESHOLDS = FLOW_THRESHOLDS
    labels = json.loads((DATA / "labels.json").read_text())
    manual = labels["manual_total_s"]
    rows = {}
    for s in SESSIONS:
        path = OUT / f"{s}_tracks.h5"
        if not path.exists():
            print("not tracked:", s)
            continue
        tracks = load_tracks(path)
        cam = camera_times(s)
        n = min(len(cam), tracks.n_frames)
        if len(cam) != tracks.n_frames:
            print(f"{s}: camera clock has {len(cam)} frames, video {tracks.n_frames}")
        dt = frame_durations(tracks.time_s)
        for k, m in enumerate(mice(s)):
            tg, g = load_cell(s, m)
            t_sensor = sensor_start(tg, g)
            st, simm = sensor_immobile(tg, g, t_sensor)
            row: dict = {"session": s, "manual_total_s": manual.get(m), "sensor_start_cam_s": t_sensor - cam[0]}
            # the person's window (scored mice) or the sensor's (the others), as camera frames
            if m in labels["frames"]:
                lf = labels["frames"][m]
                frames = np.asarray(lf["frame"])
                person = np.asarray(lf["immobile"], bool)
                row["person_start_cam_s"] = float(lf["time_s"][0] - cam[0])
            else:
                inside = (cam >= t_sensor) & (cam < t_sensor + DURATION_S)
                frames = np.flatnonzero(inside)
                person = None
            frames = frames[frames < n]
            ftimes = cam[frames]
            # the sensor's flags at each frame (sample at or before)
            j = np.clip(np.searchsorted(st, ftimes, side="right") - 1, 0, len(st) - 1)
            sensor_f = simm[j] & (ftimes >= st[0]) & (ftimes <= st[-1])
            row["sensor_total_s"] = round(float(sensor_f.sum() / 30.0), 1)
            vole_start = tracks.attrs["trial_starts_s"][k]
            row["vole_start_cam_s"] = vole_start
            presence = (tracks.attrs.get("presence_starts_s") or tracks.attrs["trial_starts_s"])[k]
            row["vole_presence_start_cam_s"] = presence
            if vole_start is not None:
                row["vole_start_minus_sensor_s"] = round(vole_start - row["sensor_start_cam_s"], 2)
                if "person_start_cam_s" in row:
                    row["vole_start_minus_person_s"] = round(vole_start - row["person_start_cam_s"], 2)
                short = shortened(tracks, k)
                if short is not None:
                    own = (tracks.time_s >= vole_start) & (tracks.time_s < vole_start + DURATION_S)
                    row["shortened_s"] = round(float(dt[own & short].sum()), 1)
            row["found_in_window"] = round(float(tracks.found(k)[frames].mean()), 4)
            row["by_threshold"] = {}
            for thr in THRESHOLDS:
                imm = immobility(tracks, ImmobilityRule(threshold=thr, signal=signal), k)
                vf = imm.immobile[frames]
                cell = {"same_window_s": round(float(dt[frames][vf].sum()), 1)}
                if vole_start is not None:
                    own = (tracks.time_s >= vole_start) & (tracks.time_s < vole_start + DURATION_S)
                    cell["own_window_s"] = round(float(dt[own & imm.immobile].sum()), 1)
                if person is not None:
                    cell["frames_agree"] = round(float((vf == person[:len(vf)]).mean()), 4)
                    cell["frames_kappa"] = _kappa(vf, person[:len(vf)])
                    ps, vs = _seconds(person[:len(vf)], ftimes), _seconds(vf, ftimes)
                    cell["seconds_agree"] = round(float((ps == vs).mean()), 4)
                    cell["seconds_kappa"] = _kappa(vs, ps)
                    cell["bouts"] = _bouts(vf, ftimes, 1 / 30)
                row["by_threshold"][thr] = cell
            if person is not None:
                p = person[:len(frames)]
                row["person_frames_total_s"] = round(float(p.sum() / 30.0), 1)
                row["person_bouts"] = _bouts(p, ftimes, 1 / 30)
                row["sensor_vs_person"] = {"frames_agree": round(float((sensor_f == p).mean()), 4),
                                           "frames_kappa": _kappa(sensor_f, p),
                                           "seconds_kappa": _kappa(_seconds(sensor_f, ftimes), _seconds(p, ftimes)),
                                           "bouts": _bouts(sensor_f, ftimes, 1 / 30)}
            rows[m] = row
    summary = {"signal": signal, "mice": rows, "summary": summarise(rows)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"summary_{signal}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary["summary"], indent=1))
    if record:
        RESULTS.mkdir(parents=True, exist_ok=True)
        (RESULTS / f"summary_{signal}.json").write_text(json.dumps(summary, indent=1))
    return summary


def summarise(rows: dict) -> dict:
    ms = sorted(rows)
    person = [rows[m]["manual_total_s"] for m in ms]
    sensor = [rows[m]["sensor_total_s"] for m in ms]
    out: dict = {"mice": len(ms), "sensor_vs_person_totals": _stats(sensor, person)}
    starts = [rows[m].get("vole_start_minus_sensor_s") for m in ms]
    if all(s is not None for s in starts):
        out["start_minus_sensor_s"] = {"values": starts, "within_1s": int(sum(abs(s) <= 1.0 for s in starts)),
                                       "median_abs": round(float(np.median(np.abs(starts))), 2)}
    short = [rows[m].get("shortened_s") for m in ms]
    if all(s is not None for s in short):
        out["shortened_s"] = {"values": short, "over_10s": int(sum(s > 10 for s in short))}
    per_thr = {}
    for thr in THRESHOLDS:
        same = [rows[m]["by_threshold"][thr]["same_window_s"] for m in ms]
        cell = {"vs_person": _stats(same, person), "vs_sensor": _stats(same, sensor)}
        own = [rows[m]["by_threshold"][thr].get("own_window_s") for m in ms]
        if all(o is not None for o in own):
            cell["own_window_vs_person"] = _stats(own, person)
        scored = [m for m in ms if "frames_agree" in rows[m]["by_threshold"][thr]]
        if scored:
            cell["scored_seconds_agree"] = round(float(np.mean([rows[m]["by_threshold"][thr]["seconds_agree"] for m in scored])), 4)
            cell["scored_seconds_kappa"] = round(float(np.mean([rows[m]["by_threshold"][thr]["seconds_kappa"] for m in scored])), 3)
        per_thr[str(thr)] = cell
    out["by_threshold"] = per_thr
    # threshold chosen on the other sessions (mean absolute error of totals against the person)
    held = {}
    for s in SESSIONS:
        train = [m for m in ms if rows[m]["session"] != s]
        test = [m for m in ms if rows[m]["session"] == s]
        if not test or not train:
            continue
        best = min(THRESHOLDS, key=lambda t: np.mean([abs(rows[m]["by_threshold"][t]["same_window_s"] - rows[m]["manual_total_s"]) for m in train]))
        held[s] = {"threshold": best, "mice": {m: rows[m]["by_threshold"][best]["same_window_s"] for m in test}}
    if held:
        vals = {m: v for h in held.values() for m, v in h["mice"].items()}
        out["held_out"] = {"thresholds": {s: h["threshold"] for s, h in held.items()},
                           "vs_person": _stats([vals[m] for m in ms if m in vals], [rows[m]["manual_total_s"] for m in ms if m in vals])}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["prepare", "track", "score"])
    ap.add_argument("--reuse", action="store_true")
    ap.add_argument("--signal", default="flow_residual",
                    help="flow_residual (the shipped rule since version 4) or changed_share (the rule before it)")
    ap.add_argument("--record", action="store_true")
    a = ap.parse_args()
    if a.command == "prepare":
        prepare()
    elif a.command == "track":
        track(a.reuse)
    else:
        score(a.signal, a.record)


if __name__ == "__main__":
    main()
