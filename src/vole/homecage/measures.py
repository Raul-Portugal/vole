"""Home-cage measures per mouse and per bin of the room's clock (docs/HOMECAGE.md, step H4).

Everything is computed on a one-second grid (the first frame of each second of the file), so that a bout's
length does not depend on the frame rate, with each mouse's position, heading and outline area smoothed by a running
median over ``smooth_s`` (5 s): on drawn hours a resting mouse's tracked centre, heading and outline jumped on about
a fifth of its seconds (touching another mouse, the shelter's edge), enough to break every 40 s run and to double
the distance. Per mouse and second:

- *seen*: the mouse has a position; *in a heap*: it is a member of a still heap of three or more (signal
  ``heap_size``, H2); *not seen*: neither. A mouse not seen whose last place seen was in the shelter is counted
  "in the shelter, not seen".
- *distance*: the step of the body centre from one second to the next, where the mouse is seen at both.
  *Moving*: a step above ``moving_cm_s`` (2 cm/s, EthoVision's usual start threshold, Noldus 2001).
- *still*: a seen mouse whose centre moved less than ``still_cm_s``, whose heading turned less than
  ``still_turn_deg`` and whose outline area changed less than ``still_area`` in the second (so grooming, which
  keeps the centre in place, is not still); a mouse in a heap is still when the heap's middle is (H2 defines a
  heap by its stillness).
- *asleep*: in a run of at least ``sleep_s`` (40 s) still seconds, runs joined across at most ``bridge_s`` (2)
  other seconds when the mouse is back within ``bridge_cm`` (1 cm) of where it was (on drawn hours a resting
  mouse's tracked outline was restless on single seconds; the truth is measured with the same rule): immobility of 40 s or more agreed with EEG sleep
  on 92-95% of epochs in single-housed mice (Pack et al. 2007, Physiol Genomics 28:232; Fisher et al. 2012, PLoS
  One 7:e33228). Seconds asleep in a heap are reported apart ("asleep_in_heap_s"): huddled sleep has not been
  checked against EEG. A sleep bout is a run; its length and the bouts per hour asleep (fragmentation) are reported.
- *zones*: the zone the body centre is in, or for a mouse in a heap the heap's middle (polygons or circles in full-picture pixels, ``{"shelter": {"centre":
  [x, y], "radius": r}, "food_window": [[x, y], ...]}``); the first zone listed wins where two overlap.
- *pairs*: seconds two mice are both seen with centres within ``near_body`` body lengths, or in the same heap
  (heap middles within half a body length). Where the track carries ``name_sure`` (``homecage.names.cage_tracks``),
  only seconds both names are sure count, and the seconds left out are reported.

The long table (``long_table``): one row per cage, mouse, day of the light cycle, ZT bin and measure; ready for a
mixed model with cage and mouse as random effects (cage-mates are not independent). Circadian measures over hourly
activity (``circadian``) follow Van Someren et al. 1999 (Chronobiol Int 16:505).
"""

from __future__ import annotations

import datetime as dt
from dataclasses import asdict, dataclass

import numpy as np

from .clock import LightSchedule

UNSEEN_SHELTER = "shelter_not_seen"


@dataclass(frozen=True)
class CageMeasureSettings:
    bin_h: float = 1.0
    moving_cm_s: float = 2.0
    still_cm_s: float = 0.5
    still_turn_deg: float = 10.0
    still_area: float = 0.08
    sleep_s: float = 40.0
    smooth_s: int = 5  # running median over this many seconds (odd)
    bridge_s: int = 2  # still runs joined across at most this many other seconds ...
    bridge_cm: float = 1.0  # ... when the mouse is back within this distance of where it was
    near_body: float = 1.0
    heap_min: int = 3
    shelter_zone: str = "shelter"


@dataclass
class Seconds:
    """One file on the one-second grid. ``(S,)`` or ``(S, n)`` arrays."""

    time_s: np.ndarray  # seconds from the file's start
    names: list[str]
    seen: np.ndarray  # bool (S, n)
    in_heap: np.ndarray  # bool (S, n)
    step_cm: np.ndarray  # float (S, n): from this second to the next (NaN unknown); the last second NaN
    moving: np.ndarray  # bool (S, n)
    still: np.ndarray  # bool (S, n)
    asleep: np.ndarray  # bool (S, n)
    bout_id: np.ndarray  # int (S, n): -1 not asleep, else the bout's number within this mouse
    zone: np.ndarray  # object (S, n): zone name, UNSEEN_SHELTER, "" (seen, in no zone) or None (not seen)
    near: np.ndarray  # bool (S, n, n)
    sure: np.ndarray  # bool (S, n): the name is sure (all True without ``name_sure``)


def _in_zone(xy: np.ndarray, zone) -> np.ndarray:  # noqa: ANN001
    import cv2

    if isinstance(zone, dict):
        c = np.asarray(zone["centre"], float)
        return np.hypot(*(xy - c).T) <= float(zone["radius"])
    poly = np.asarray(zone, np.float32).reshape(-1, 1, 2)
    return np.array([cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0 if np.isfinite(x) else False
                     for x, y in xy])


def _median(x: np.ndarray, w: int) -> np.ndarray:
    """Running median along the first axis over ``w`` values (NaN left out; NaN where the value itself is NaN)."""
    if w <= 1 or len(x) == 0:
        return x
    h = w // 2
    pad = np.concatenate([np.full((h, *x.shape[1:]), np.nan), x, np.full((h, *x.shape[1:]), np.nan)])
    win = np.lib.stride_tricks.sliding_window_view(pad, w, axis=0)
    with np.errstate(all="ignore"):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            m = np.nanmedian(win, axis=-1)
    return np.where(np.isnan(x), np.nan, m)


def _heading_median(ori: np.ndarray, w: int) -> np.ndarray:
    """Heading smoothed by the mean direction over ``w`` values (headings are circular)."""
    if w <= 1 or len(ori) == 0:
        return ori
    z = np.exp(1j * ori)
    re, im = _median(z.real, w), _median(z.imag, w)
    return np.where(np.isnan(ori), np.nan, np.arctan2(im, re))


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """(start, stop) index pairs of the True runs, stop exclusive."""
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1), strict=True))


def seconds(tracks, px_per_cm: float, zones: dict | None = None,  # noqa: ANN001
            settings: CageMeasureSettings | None = None) -> Seconds:
    """The file on the one-second grid (see the module)."""
    st = settings or CageMeasureSettings()
    t = tracks.time_s - tracks.time_s[0]
    n = tracks.n_individuals
    idx = np.unique(np.searchsorted(t, np.arange(0.0, t[-1] + 1e-9, 1.0)))
    idx = idx[idx < len(t)]
    S = len(idx)
    body_px = float(tracks.attrs.get("animal_length_cm", 9.0)) * px_per_cm
    c = np.stack([tracks.point("body_centre", a)[idx] for a in range(n)], 1).astype(float)  # (S, n, 2)
    seen = np.isfinite(c).all(2)
    for a in range(n):
        seen[:, a] &= tracks.found(a)[idx]
    c[~seen] = np.nan
    c = _median(c, st.smooth_s)
    hs = tracks.signals.get("heap_size")
    in_heap = (hs[idx] >= st.heap_min) if hs is not None else np.zeros((S, n), bool)
    in_heap &= ~seen
    gx, gy = tracks.signals.get("group_x"), tracks.signals.get("group_y")
    hxy = (np.stack([gx[idx], gy[idx]], 2).astype(float) if gx is not None and gy is not None
           else np.full((S, n, 2), np.nan))
    hxy[~in_heap] = np.nan
    hxy = _median(hxy, st.smooth_s)
    step = np.full((S, n), np.nan)
    step[:-1] = np.hypot(*(c[1:] - c[:-1]).transpose(2, 0, 1)) / px_per_cm
    hstep = np.full((S, n), np.nan)
    hstep[:-1] = np.hypot(*(hxy[1:] - hxy[:-1]).transpose(2, 0, 1)) / px_per_cm
    ori = _heading_median(np.where(seen, tracks.orientation[idx].astype(float), np.nan), st.smooth_s)
    turn = np.full((S, n), np.nan)
    turn[:-1] = np.degrees(np.abs(np.angle(np.exp(1j * (ori[1:] - ori[:-1])))))
    area = _median(np.where(seen, tracks.area[idx].astype(float), np.nan), st.smooth_s)
    darea = np.full((S, n), np.nan)
    darea[:-1] = np.abs(area[1:] - area[:-1]) / np.maximum(area[:-1], 1e-9)
    moving = np.nan_to_num(step) > st.moving_cm_s
    still_seen = (step < st.still_cm_s) & (np.nan_to_num(turn, nan=0.0) < st.still_turn_deg) & (
        np.nan_to_num(darea, nan=0.0) < st.still_area)
    still = still_seen | (hstep < st.still_cm_s)
    where = np.where(seen[..., None], c, hxy)  # a heap's members are where its middle is
    asleep = np.zeros((S, n), bool)
    bout = np.full((S, n), -1)
    for a in range(n):
        joined = still[:, a].copy()
        runs = _runs(still[:, a])
        for (_, e0), (s1, _) in zip(runs[:-1], runs[1:], strict=True):
            back = np.hypot(*(where[s1, a] - where[e0 - 1, a])) / px_per_cm
            if s1 - e0 <= st.bridge_s and np.isfinite(back) and back <= st.bridge_cm:
                joined[e0:s1] = True
        k = 0
        for s0, s1 in _runs(joined):
            if s1 - s0 >= st.sleep_s:  # a run of k still seconds spans k seconds
                asleep[s0:s1, a] = True
                bout[s0:s1, a] = k
                k += 1
    zone = np.full((S, n), None, object)
    if zones:
        for a in range(n):
            col = np.full(S, "", object)
            placed = seen[:, a] | (in_heap[:, a] & np.isfinite(hxy[:, a]).all(1))
            col[~placed] = None
            where = np.where(seen[:, a, None], c[:, a], hxy[:, a])  # a heap's members are where its middle is
            free = placed.copy()
            for zname, z in zones.items():
                inside = free & _in_zone(where, z)
                col[inside] = zname
                free &= ~inside
            last = None  # not seen since last seen in the shelter
            for s in range(S):
                if seen[s, a]:
                    last = col[s]
                elif not in_heap[s, a] and last == st.shelter_zone:
                    col[s] = UNSEEN_SHELTER
            zone[:, a] = col
    near = np.zeros((S, n, n), bool)
    for a in range(n):
        for b in range(a + 1, n):
            close = np.hypot(*(c[:, a] - c[:, b]).T) <= st.near_body * body_px
            same_heap = in_heap[:, a] & in_heap[:, b] & (np.hypot(*(hxy[:, a] - hxy[:, b]).T) <= 0.5 * body_px)
            near[:, a, b] = near[:, b, a] = np.nan_to_num(close) | np.nan_to_num(same_heap)
    ns = tracks.signals.get("name_sure")
    sure = (ns[idx] > 0) if ns is not None else np.ones((S, n), bool)
    return Seconds(time_s=t[idx], names=list(tracks.individuals), seen=seen, in_heap=in_heap, step_cm=step,
                   moving=moving, still=still, asleep=asleep, bout_id=bout, zone=zone, near=near, sure=sure)


def _summary(sec: Seconds, sel: np.ndarray, a: int, zone_names: list[str]) -> dict[str, float]:
    """Measures of mouse ``a`` over the seconds ``sel`` (bool (S,))."""
    seen, heap = sec.seen[sel, a], sec.in_heap[sel, a]
    out = {"recorded_s": float(sel.sum()), "seen_s": float(seen.sum()), "in_heap_s": float(heap.sum()),
           "not_seen_s": float((~seen & ~heap).sum())}
    out["distance_cm"] = float(np.nansum(sec.step_cm[sel, a]))
    out["moving_s"] = float(sec.moving[sel, a].sum())
    mv = sec.moving[sel, a]
    out["speed_moving_cm_s"] = float(np.nanmean(sec.step_cm[sel, a][mv])) if mv.any() else float("nan")
    out["moving_distance_cm"] = float(np.nansum(sec.step_cm[sel, a][mv]))
    asl = sec.asleep[sel, a]
    out["asleep_s"] = float(asl.sum())
    out["asleep_in_heap_s"] = float((asl & heap).sum())
    out["asleep_alone_s"] = float((asl & ~heap).sum())
    starts = sel & (sec.bout_id[:, a] >= 0) & np.r_[True, sec.bout_id[1:, a] != sec.bout_id[:-1, a]]
    out["sleep_bouts"] = float(starts.sum())  # bouts that start in these seconds
    lengths = [int((sec.bout_id[:, a] == b).sum()) for b in np.unique(sec.bout_id[starts, a])]
    out["sleep_bout_mean_s"] = float(np.mean(lengths)) if lengths else float("nan")
    out["sleep_bout_total_s"] = float(np.sum(lengths)) if lengths else 0.0
    out["sleep_bouts_per_h_asleep"] = (out["sleep_bouts"] / (out["asleep_s"] / 3600.0)
                                       if out["asleep_s"] > 0 else float("nan"))
    z = sec.zone[sel, a]
    for zn in zone_names:
        out[f"zone_{zn}_s"] = float(np.sum(z == zn))
    out[f"zone_{UNSEEN_SHELTER}_s"] = float(np.sum(z == UNSEEN_SHELTER))
    return out


def file_rows(tracks, start: dt.datetime, schedule: LightSchedule, px_per_cm: float,  # noqa: ANN001
              zones: dict | None = None, settings: CageMeasureSettings | None = None,
              cage: str = "", file: str = "") -> list[dict]:
    """The long table's rows for one file: per mouse, day and ZT bin, every measure; per pair, the seconds near
    (names sure), and the seconds left out for unsure names."""
    st = settings or CageMeasureSettings()
    sec = seconds(tracks, px_per_cm, zones, st)
    when = [start + dt.timedelta(seconds=float(s)) for s in sec.time_s]
    zt = np.array([schedule.zt_hours(w) for w in when])
    day = np.array([schedule.zt_day(w).isoformat() for w in when])
    zbin = np.floor(zt / st.bin_h).astype(int)
    zone_names = list(zones or {})
    rows = []
    for d in np.unique(day):
        for b in np.unique(zbin[day == d]):
            sel = (day == d) & (zbin == b)
            base = {"cage": cage, "file": file, "day": str(d), "zt_bin_h": float(b * st.bin_h)}
            for a, name in enumerate(sec.names):
                for k, v in _summary(sec, sel, a, zone_names).items():
                    rows.append({**base, "mouse": name, "measure": k, "value": v})
                rows.append({**base, "mouse": name, "measure": "name_unsure_s",
                             "value": float((sel & ~sec.sure[:, a]).sum())})
            for a in range(len(sec.names)):
                for c in range(a + 1, len(sec.names)):
                    both = sel & sec.sure[:, a] & sec.sure[:, c]
                    pair = f"{sec.names[a]}+{sec.names[c]}"
                    rows.append({**base, "mouse": pair, "measure": "near_s",
                                 "value": float((both & sec.near[:, a, c]).sum())})
                    rows.append({**base, "mouse": pair, "measure": "pair_names_unsure_s",
                                 "value": float((sel & ~(sec.sure[:, a] & sec.sure[:, c])).sum())})
    return rows


def settings_record(settings: CageMeasureSettings | None = None) -> dict:
    return asdict(settings or CageMeasureSettings())


MEANS = {  # measures that are ratios: summed over files (and mice) by their parts, then divided
    "speed_moving_cm_s": ("moving_distance_cm", "moving_s", 1.0),
    "sleep_bout_mean_s": ("sleep_bout_total_s", "sleep_bouts", 1.0),
    "sleep_bouts_per_h_asleep": ("sleep_bouts", "asleep_s", 3600.0),
}


def long_table(rows: list[dict]):  # noqa: ANN201
    """The rows as a pandas DataFrame (cage, mouse, day, ZT bin, measure, value). Rows of one bin from two files
    (or, for "all mice", from several mice) are summed; the ratio measures (``MEANS``: speed while moving, mean
    sleep bout, bouts per hour asleep) are computed again from their summed parts, which stay in the table. A
    sleep bout that runs over the end of one file into the next counts as two (files are measured one by one)."""
    import pandas as pd

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    keys = ["cage", "mouse", "day", "zt_bin_h", "measure"]
    sums = df[~df.measure.isin(list(MEANS))].groupby(keys, as_index=False)["value"].sum()
    wide = sums.pivot_table(index=keys[:-1], columns="measure", values="value", aggfunc="sum")
    extra = []
    for m, (num, den, scale) in MEANS.items():
        if num in wide and den in wide:
            with np.errstate(invalid="ignore", divide="ignore"):
                v = scale * wide[num] / wide[den].where(wide[den] > 0)
            extra.append(v.rename("value").reset_index().assign(measure=m))
    out = pd.concat([sums, *extra], ignore_index=True) if extra else sums
    return out.sort_values(keys, kind="stable").reset_index(drop=True)


def hourly_series(table, cage: str, mouse: str, measure: str = "distance_cm"):  # noqa: ANN001, ANN201
    """One mouse's measure per recorded hour, from ZT0 of its first day to the end of its last, per hour of
    recording (the hour's sum divided by its recorded hours; NaN where nothing was recorded): the series
    ``circadian`` takes."""
    import datetime as _dt

    t = table[(table.cage == cage) & (table.mouse == mouse)]
    if not len(t):
        return np.zeros(0)
    t = t.assign(hour=np.floor(t.zt_bin_h).astype(int))
    v = t[t.measure == measure].groupby(["day", "hour"])["value"].sum()
    rec = t[t.measure == "recorded_s"].groupby(["day", "hour"])["value"].sum() / 3600.0
    days = sorted(t.day.unique())
    d0 = _dt.date.fromisoformat(days[0])
    n_days = (_dt.date.fromisoformat(days[-1]) - d0).days + 1
    out = np.full(24 * n_days, np.nan)
    for (day, hour), x in v.items():
        r = rec.get((day, hour), 0.0)
        if r > 0:
            out[24 * (_dt.date.fromisoformat(day) - d0).days + hour] = x / r
    return out


# ------------------------------------------------------------------------------------------------ circadian
def circadian(hourly: np.ndarray, period: int = 24) -> dict[str, float]:
    """Non-parametric circadian measures of an hourly activity series that starts at ZT0 (Van Someren et al.
    1999); NaN hours (not recorded) are left out.

    IS (interdaily stability, 0-1): how alike the days are; IV (intradaily variability, about 0-2): how broken
    the rhythm is from hour to hour; M10 / L5: mean activity of the most active 10 and least active 5
    consecutive hours of the average day (circular), with their start (ZT hours); RA = (M10 - L5) / (M10 + L5)."""
    x = np.asarray(hourly, float)
    ok = np.isfinite(x)
    out = {k: float("nan") for k in ("IS", "IV", "M10", "M10_start_zt", "L5", "L5_start_zt", "RA")}
    if ok.sum() < period:
        return out
    mean = x[ok].mean()
    var = ((x[ok] - mean) ** 2).sum()
    profile = np.array([np.nanmean(x[h::period]) if np.isfinite(x[h::period]).any() else np.nan
                        for h in range(period)])
    if var > 0:
        hp = np.isfinite(profile)
        out["IS"] = float(ok.sum() * ((profile[hp] - mean) ** 2).sum() / (hp.sum() * var))
        pairs = ok[1:] & ok[:-1]
        if pairs.any():
            out["IV"] = float(ok.sum() * ((x[1:] - x[:-1])[pairs] ** 2).sum() / (pairs.sum() * var))
    if np.isfinite(profile).all():
        ext = np.r_[profile, profile]
        m10 = np.array([ext[h:h + 10].mean() for h in range(period)])
        l5 = np.array([ext[h:h + 5].mean() for h in range(period)])
        out["M10"], out["M10_start_zt"] = float(m10.max()), float(np.argmax(m10))
        out["L5"], out["L5_start_zt"] = float(l5.min()), float(np.argmin(l5))
        tot = out["M10"] + out["L5"]
        out["RA"] = float((out["M10"] - out["L5"]) / tot) if tot > 0 else float("nan")
    return out
