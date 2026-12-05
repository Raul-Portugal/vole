"""The daily quality line of a cage (docs/HOMECAGE.md, step H5): how much of each day was recorded and how much of it
can be trusted, in one line per cage-day, and a calendar of recorded hours.

Per file (``file_quality``, from its tracks and, if named, its cage names): mouse-seconds accounted for (a position,
or a member of a heap), names sure (``name_sure``, H3), contacts listed for review, cage changes, frames refused
(something reaching in), the frame step and the time it took. Names sure is a share of the mouse-frames with a
position (as on the Names tab), not of all mouse-frames: a mouse in a heap has no position and no name to check. Per day of the light cycle (``day_quality``): the
recorded hours of that day (from the cage's file series), the shares above weighted by recorded time, and plain
words for the line.
"""

from __future__ import annotations

import datetime as dt

import numpy as np

from .clock import LightSchedule
from .series import CageTimeline

HEAP_MIN = 3


def file_quality(tracks, heap_min: int = HEAP_MIN) -> dict:  # noqa: ANN001
    """What one tracked file holds (see the module)."""
    T, n = tracks.n_frames, tracks.n_individuals
    found = np.stack([tracks.found(a) for a in range(n)], 1) if T else np.zeros((0, n), bool)
    hs = tracks.signals.get("heap_size")
    heap = (hs >= heap_min) if hs is not None else np.zeros((T, n), bool)
    sure = tracks.signals.get("name_sure")
    contacts = tracks.attrs.get("contacts", [])
    seconds = float(tracks.time_s[-1] - tracks.time_s[0]) if T > 1 else 0.0
    foreign = tracks.layers.get("foreign_object")
    refused_s = float(np.sum(foreign.stop_s - foreign.start_s)) if foreign is not None and len(foreign.start_s) else 0.0
    return {
        "seconds": seconds,
        "accounted": float((found | heap).mean()) if T else 0.0,
        "in_heap": float(heap.mean()) if T else 0.0,
        "names_sure": float((sure > 0)[found].mean()) if sure is not None and found.any() else None,
        "contacts_listed": int(sum(bool(c.get("listed")) for c in contacts if c.get("kind") != "cage changed")),
        "cage_changes": int(sum(c.get("kind") == "cage changed" for c in contacts)),
        "refused_s": refused_s,
        "frame_step": int(tracks.attrs.get("frame_step", 1)),
        "seconds_to_track": tracks.attrs.get("seconds_to_track"),
    }


def _hours_of(start: dt.datetime, seconds: float, schedule: LightSchedule) -> dict[tuple[str, int], float]:
    """Seconds of a stretch falling in each (day of the light cycle, ZT hour)."""
    out: dict[tuple[str, int], float] = {}
    t, end = start, start + dt.timedelta(seconds=seconds)
    while t < end:
        zt = schedule.zt_hours(t)
        to_next = (np.floor(zt) + 1 - zt) * 3600.0
        nxt = min(end, t + dt.timedelta(seconds=max(to_next, 1e-3)))
        key = (schedule.zt_day(t).isoformat(), int(np.floor(zt)) % 24)
        out[key] = out.get(key, 0.0) + (nxt - t).total_seconds()
        t = nxt
    return out


def day_quality(timeline: CageTimeline, files: dict[str, dict], schedule: LightSchedule, cage: str = "") -> list[dict]:
    """One record per day of the light cycle: ``recorded_h``, the calendar ``hours`` (24 shares of each ZT hour
    recorded), ``tracked_h`` (recorded and tracked), the shares from ``file_quality`` weighted by tracked time,
    contacts to check, cage changes, and ``line``, the day in plain words. ``files``: ``file_quality`` per file
    name (a file not in it was recorded but not tracked yet)."""
    days: dict[str, dict] = {}
    covered = None  # the end of the recording so far: time two overlapping files share is counted once
    for f in sorted((f for f in timeline.files if f.start is not None and f.duration_s), key=lambda f: f.start):
        q = files.get(f.path.name)
        start, end = f.start, f.start + dt.timedelta(seconds=float(f.duration_s))
        if covered is not None and start < covered:
            start = min(covered, end)
        covered = end if covered is None else max(covered, end)
        for (day, h), sec in _hours_of(start, (end - start).total_seconds(), schedule).items():
            d = days.setdefault(day, {"hours": [0.0] * 24, "tracked_s": 0.0, "w": {}, "contacts": 0, "changes": 0,
                                      "files": set()})
            d["hours"][h] += sec / 3600.0
            if q is None:
                continue
            d["tracked_s"] += sec
            for k in ("accounted", "in_heap", "names_sure"):
                if q.get(k) is not None:
                    w = d["w"].setdefault(k, [0.0, 0.0])
                    w[0] += q[k] * sec
                    w[1] += sec
            if f.path.name not in d["files"]:  # counted once, on the day the file starts in
                d["files"].add(f.path.name)
                d["contacts"] += q["contacts_listed"]
                d["changes"] += q["cage_changes"]
    out = []
    for day in sorted(days):
        d = days[day]
        rec_h = float(sum(d["hours"]))
        shares = {k: (v[0] / v[1] if v[1] else None) for k, v in d["w"].items()}
        r = {"cage": cage, "day": day, "recorded_h": round(rec_h, 2), "tracked_h": round(d["tracked_s"] / 3600, 2),
             "hours": [round(min(h, 1.0), 3) for h in d["hours"]], "accounted": shares.get("accounted"),
             "in_heap": shares.get("in_heap"), "names_sure": shares.get("names_sure"),
             "contacts_to_check": d["contacts"], "cage_changes": d["changes"]}
        words = [f"{day}: {rec_h:.1f} of 24 h recorded"]
        if r["tracked_h"] < rec_h - 0.01:
            words.append(f"{r['tracked_h']:.1f} h tracked")
        if r["accounted"] is not None:
            words.append(f"mice accounted for {100 * r['accounted']:.0f}% of the time")
        if r["names_sure"] is not None:
            words.append(f"names sure on {100 * r['names_sure']:.0f}% of the mice seen")
        words.append(f"{r['contacts_to_check']} contact{'s' if r['contacts_to_check'] != 1 else ''} to check")
        if r["cage_changes"]:
            words.append(f"{r['cage_changes']} cage change{'s' if r['cage_changes'] > 1 else ''}")
        r["line"] = ", ".join(words)
        out.append(r)
    return out
