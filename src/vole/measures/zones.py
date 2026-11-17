"""Which zone the animal is in, frame by frame, and the visits that follow from it.

The rule for being "in" a zone is the main point on which labs and software disagree, so it is
explicit here and stored with every result:

* **Which part of the animal counts.** By default the body centre (tail excluded). Any tracked
  point can be used instead (``point="nose"``), or the share of the body outline inside the
  zone (``point="body_share"``, where 0.8 stands in for "all four paws").
* **How far in before it counts.** With a point, the animal changes zone only once that point
  is at least ``entry_depth_cm`` beyond the edge of the zone it is leaving. Without this, an
  animal sitting on a line generates entries with every twitch.
* **How long a visit must last.** Visits shorter than ``min_visit_s`` are not visits.
* **Short gaps.** If the animal is not found for up to ``max_gap_s`` it keeps its zone; longer
  than that and the time is reported as unknown, never guessed.
* **A zone the camera cannot see into** (``hidden_zone``, e.g. the covered dark compartment of a
  light/dark box). A longer gap is counted as time in that zone only when the animal was last
  seen, and is next seen, within ``hidden_door_cm`` of it (or the video ends while it is out of
  sight). No position is invented: only the zone is filled in, and only on that evidence.
  The frames just before the animal vanishes and just after it reappears, while it is beside
  that zone and less than half of its usual body area is visible, count as in that zone too:
  more than half the body is under the cover, which is what the body-centre rule means
  elsewhere (without this, about 0.35 s was lost per crossing on drawn videos).

Time is taken from frame timestamps: each frame stands for the interval until the next one, so
dropped frames lengthen the interval they fall in and no time is lost.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np

from vole.arena import Arena
from vole.tracks import Tracks

UNKNOWN = -1


@dataclass(frozen=True)
class ZoneRule:
    point: str = "body_centre"  # a tracked point name, or "body_share"
    entry_depth_cm: float = 2.0  # used with a point; needs a calibrated arena
    body_share: float = 0.8  # used with point="body_share"
    min_visit_s: float = 0.0
    max_gap_s: float = 0.5
    hidden_zone: str = ""  # a zone the animal can go into out of sight ("" = none)
    hidden_door_cm: float = 3.0  # how near that zone the animal must vanish and reappear

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Visit:
    zone: str
    start_s: float  # when the visit began
    stop_s: float  # when the animal was next somewhere else (or the track ended)
    first_frame: int  # row in the track
    last_frame: int

    @property
    def duration_s(self) -> float:
        return self.stop_s - self.start_s


@dataclass
class ZoneOccupancy:
    zone_names: list[str]
    zone: np.ndarray  # (T,) int: index into zone_names, or UNKNOWN
    dt: np.ndarray  # (T,) seconds each frame stands for
    time_s: np.ndarray  # (T,)
    visits: list[Visit]
    rule: ZoneRule

    def zone_name(self, i: int) -> str | None:
        z = int(self.zone[i])
        return self.zone_names[z] if z >= 0 else None


def frame_durations(time_s: np.ndarray) -> np.ndarray:
    """Seconds each frame stands for: the interval to the next frame (the last frame gets the
    typical interval)."""
    if len(time_s) == 0:
        return np.zeros(0)
    if len(time_s) == 1:
        return np.zeros(1)
    dt = np.diff(time_s)
    return np.concatenate([dt, [float(np.median(dt))]])


def _raw_zone_by_point(points: np.ndarray, arena: Arena) -> tuple[np.ndarray, np.ndarray]:
    """Zone holding each point (deepest inside wins; UNKNOWN if in none), and the signed
    distance to every zone, shape ``(T, Z)``."""
    names = arena.zone_names
    sd = np.stack([arena.signed_distance(n, points) for n in names], axis=1)
    inside = np.where(np.isfinite(sd), sd, -np.inf)
    if arena.background:  # the background only where no other zone holds the point
        b = names.index(arena.background)
        others = inside.copy()
        others[:, b] = -np.inf
        raw = np.where(others.max(axis=1) >= 0, others.argmax(axis=1), np.where(inside[:, b] >= 0, b, UNKNOWN))
        return raw, sd
    raw = np.where(inside.max(axis=1) >= 0, inside.argmax(axis=1), UNKNOWN)
    return raw, sd


def _raw_zone_by_share(tracks: Tracks, arena: Arena, share: float, individual: int) -> np.ndarray:
    """Zone holding at least ``share`` of the body outline, else UNKNOWN (straddling)."""
    names = arena.zone_names
    order = [z for z, n in enumerate(names) if n != arena.background]
    if arena.background:
        order.append(names.index(arena.background))  # the rest of the floor, checked last
    raw = np.full(tracks.n_frames, UNKNOWN)
    for t in range(tracks.n_frames):
        poly = tracks.outlines.get(t, individual)
        if len(poly) < 3:
            continue
        x0, y0 = np.floor(poly.min(axis=0)).astype(int) - 1
        x1, y1 = np.ceil(poly.max(axis=0)).astype(int) + 2
        body = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(body, [np.round(poly - [x0, y0]).astype(np.int32)], 1)
        total = int(body.sum())
        if total == 0:
            continue
        for z in order:
            name = names[z]
            zone = np.zeros_like(body)
            cv2.fillPoly(zone, [np.round(arena.zones[name] - [x0, y0]).astype(np.int32)], 1)
            if name == arena.background:
                for other in names:
                    if other != name:
                        cv2.fillPoly(zone, [np.round(arena.zones[other] - [x0, y0]).astype(np.int32)], 0)
            if int((body & zone).sum()) >= share * total:
                raw[t] = z
                break
    return raw


def assign_zones(tracks: Tracks, arena: Arena, rule: ZoneRule | None = None, individual: int = 0) -> ZoneOccupancy:
    """Decide the animal's zone on every frame and list its visits."""
    rule = rule or ZoneRule()
    names = arena.zone_names
    time_s = tracks.time_s
    n = tracks.n_frames
    by_share = rule.point == "body_share"
    if by_share:
        raw = _raw_zone_by_share(tracks, arena, rule.body_share, individual)
        have = tracks.found(individual)
        sd = None
        depth_px = 0.0
    else:
        points = tracks.point(rule.point, individual)
        have = np.isfinite(points).all(axis=1)
        raw, sd = _raw_zone_by_point(points, arena)
        depth_px = rule.entry_depth_cm * arena.px_per_cm if (rule.entry_depth_cm > 0 and arena.px_per_cm) else 0.0
        if rule.entry_depth_cm > 0 and not arena.px_per_cm:
            raise ValueError("an entry depth in centimetres needs a calibrated arena")

    zone = np.full(n, UNKNOWN)
    current = UNKNOWN
    last_seen = -np.inf
    for t in range(n):
        if not have[t]:
            # keep the zone across a short gap; beyond that the animal's whereabouts are unknown
            zone[t] = current if (time_s[t] - last_seen) <= rule.max_gap_s else UNKNOWN
            continue
        if (time_s[t] - last_seen) > rule.max_gap_s:
            current = UNKNOWN  # lost for too long: start afresh
        last_seen = time_s[t]
        r = int(raw[t])
        if r == UNKNOWN or r == current:
            pass  # outside every zone (leaning out, straddling): stays where it was
        elif current == UNKNOWN:
            current = r
        elif by_share or depth_px <= 0 or -sd[t, current] >= depth_px:
            current = r  # far enough past the edge of the zone it is leaving
        elif names[current] == arena.background and sd[t, r] >= depth_px:
            current = r  # from the rest of the floor: far enough into the zone it is entering
        zone[t] = current

    if rule.hidden_zone:
        zone = _fill_hidden(zone, have, tracks, arena, rule, individual)
    dt = frame_durations(time_s)
    zone = _drop_short_visits(zone, dt, rule.min_visit_s)
    return ZoneOccupancy(zone_names=names, zone=zone, dt=dt, time_s=time_s,
                         visits=_visits(zone, time_s, dt, names), rule=rule)


def _fill_hidden(zone: np.ndarray, have: np.ndarray, tracks: Tracks, arena: Arena, rule: ZoneRule,
                 individual: int) -> np.ndarray:
    """Give stretches out of sight to the hidden zone where the animal vanished and reappeared
    beside it (see the module notes)."""
    if rule.hidden_zone not in arena.zones:
        raise ValueError(f"the hidden zone {rule.hidden_zone!r} is not a zone of this arena")
    if not arena.px_per_cm:
        raise ValueError("a hidden zone needs a calibrated arena (its door distance is in centimetres)")
    hz = arena.zone_names.index(rule.hidden_zone)
    door_px = rule.hidden_door_cm * arena.px_per_cm
    centre = tracks.point("body_centre", individual)
    near = arena.signed_distance(rule.hidden_zone, centre) >= -door_px  # NaN compares False
    partly = _mostly_out_of_sight(tracks, individual)
    zone = zone.copy()
    n = len(zone)
    t = 0
    while t < n:
        if have[t]:
            t += 1
            continue
        a = t
        while t < n and not have[t]:
            t += 1
        b = t - 1  # frames a..b are out of sight
        if a == 0 or not near[a - 1]:
            continue
        back = tracks.time_s[b + 1] if b < n - 1 else tracks.time_s[b]
        if back - tracks.time_s[a - 1] <= rule.max_gap_s:
            continue  # a short gap keeps the zone the animal was in, as everywhere else
        if b == n - 1 or near[b + 1]:
            zone[a : b + 1] = hz
            for k in _partly_hidden(a - 1, -1, have, near, partly):
                zone[k] = hz
            if b < n - 1:
                for k in _partly_hidden(b + 1, 1, have, near, partly):
                    zone[k] = hz
    return zone


HIDDEN_BODY_SHARE = 0.5  # less than this share of the usual body area visible: mostly hidden


def _mostly_out_of_sight(tracks: Tracks, individual: int) -> np.ndarray:
    """Frames on which less than half of the animal's usual body area (the median over the
    frames it was found) is visible; all False if the tracks have no areas."""
    area = np.asarray(tracks.area[:, individual], float)
    ok = np.isfinite(area) & (area > 0)
    if ok.sum() < 10:
        return np.zeros(len(area), bool)
    usual = float(np.median(area[ok]))
    return ok & (area < HIDDEN_BODY_SHARE * usual)


def _partly_hidden(start: int, step: int, have: np.ndarray, near: np.ndarray, partly: np.ndarray):
    """Frames from ``start`` going ``step`` while the animal is seen, beside the hidden zone and
    mostly out of sight."""
    k = start
    while 0 <= k < len(have) and have[k] and near[k] and partly[k]:
        yield k
        k += step


def _runs(zone: np.ndarray) -> list[tuple[int, int, int]]:
    """Consecutive frames in the same zone, as ``(zone, first, last)``."""
    if len(zone) == 0:
        return []
    cuts = np.flatnonzero(np.diff(zone) != 0) + 1
    starts = np.concatenate([[0], cuts])
    stops = np.concatenate([cuts - 1, [len(zone) - 1]])
    return [(int(zone[a]), int(a), int(b)) for a, b in zip(starts, stops, strict=True)]


def _drop_short_visits(zone: np.ndarray, dt: np.ndarray, min_visit_s: float) -> np.ndarray:
    """Give visits shorter than ``min_visit_s`` back to the zone the animal came from."""
    if min_visit_s <= 0:
        return zone
    zone = zone.copy()
    while True:
        runs = _runs(zone)
        for k, (z, a, b) in enumerate(runs):
            if z != UNKNOWN and k > 0 and runs[k - 1][0] != UNKNOWN and dt[a : b + 1].sum() < min_visit_s:
                zone[a : b + 1] = runs[k - 1][0]
                break
        else:
            return zone


def _visits(zone: np.ndarray, time_s: np.ndarray, dt: np.ndarray, names: list[str]) -> list[Visit]:
    out = []
    for z, a, b in _runs(zone):
        if z != UNKNOWN:
            out.append(Visit(zone=names[z], start_s=float(time_s[a]), stop_s=float(time_s[b] + dt[b]),
                             first_frame=a, last_frame=b))
    return out
