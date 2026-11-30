"""Features that describe what an animal's body is doing, frame by frame, for behaviour detection.

Plan: `docs/PHENOTYPING.md` section 4.2. Rules that hold for every feature:

* **On a fixed time grid** (``rate_hz``, 30 per second by default), built from the frame
  timestamps: each grid moment takes the frame nearest in time, if one lies within
  ``max_gap_steps`` of the video's usual frame step. Dropped frames and different frame rates
  therefore do not change what a window of 1 s means.
* **In the animal's own units**: lengths in body lengths (the median outline length of this animal,
  or its median nose-to-tail-base distance), times in seconds, angles in radians. Nothing in pixels
  and no absolute position, so a classifier does not learn one set-up's picture. Distances to the
  floor's edge are separate, clearly named features.
* **Missing stays missing**: where the animal was not found, every feature is NaN.

Tiers, by what the track holds: ``outline`` (the fast tracker), ``pose`` (more points than
body centre, nose and tail base), ``pair`` (two or more animals) and ``picture`` (movement inside the animal's
own cut-out by region, ``vole.behaviour.picture``, when those signals were computed). With exactly two animals, pair
features are named ``<feature>:other``, so a classifier trained on one pair works on any other; with
three or four they carry the other animal's name. :data:`DEFINITIONS` gives each
base feature's unit and meaning; :func:`windowed` adds the mean, spread, minimum and maximum of
each over centred windows (offline analysis may look ahead).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.ndimage import maximum_filter1d, minimum_filter1d

from vole.tracks import FrameState, Tracks

FEATURE_VERSION = 1
WINDOWS_S = (0.1, 0.4, 1.0, 2.0)
STATS = ("mean", "sd", "min", "max")

# name -> (unit, plain definition). Pair features are named "<feature>:<other animal>".
DEFINITIONS: dict[str, tuple[str, str]] = {
    "speed": ("body lengths/s", "speed of the body centre"),
    "turning": ("rad/s", "how fast the body's heading turns (absolute)"),
    "length": ("body lengths", "length of the outline's long axis"),
    "width": ("body lengths", "width of the outline across the long axis"),
    "area": ("body lengths^2", "area of the outline (tail excluded)"),
    "elongation": ("ratio", "length divided by width"),
    "eccentricity": ("0-1", "eccentricity of the ellipse with the outline's second moments (0 round, 1 a line)"),
    "length_change": ("body lengths/s", "rate of change of the outline's length"),
    "area_change": ("body lengths^2/s", "rate of change of the outline's area"),
    "body_motion": ("share of body/s", "share of the body whose picture changed over 0.2 s, travel removed"),
    "nose_to_centre": ("body lengths", "distance from the body centre to the nose"),
    "tail_to_centre": ("body lengths", "distance from the body centre to the tail base"),
    "nose_speed_own": ("body lengths/s", "speed of the nose relative to the body centre"),
    "wall_distance": ("body lengths", "distance from the body centre to the floor's edge (negative: beyond it)"),
    "nose_beyond_floor": ("body lengths", "how far the nose reaches beyond the floor's edge (0 when on the floor)"),
    "head_angle": ("rad", "angle between the head (ear midpoint to nose) and the body (tail base to centre)"),
    "ear_spread": ("body lengths", "distance between the two ears"),
    "pair_distance": ("body lengths", "distance between the two body centres"),
    "nose_to_nose": ("body lengths", "distance between the two noses"),
    "nose_to_tail": ("body lengths", "distance from this animal's nose to the other's tail base"),
    "nose_to_body": ("body lengths", "distance from this animal's nose to the other's body centre"),
    "facing": ("rad", "angle between this animal's heading and the direction to the other's body centre"),
    "closing_speed": ("body lengths/s", "rate at which the distance between the body centres shrinks"),
    "relative_heading": ("rad", "angle between the two headings (0 same direction, pi opposite)"),
    "other_speed": ("body lengths/s", "speed of the other animal's body centre (in this animal's body lengths)"),
    "other_nose_to_tail": ("body lengths", "distance from the other's nose to this animal's tail base"),
}
# the picture tier (vole.behaviour.picture): movement inside the animal's own cut-out, by region
for _a in ("front", "middle", "rear"):
    for _b in ("left", "right"):
        DEFINITIONS[f"motion_{_a}_{_b}"] = (
            "x usual", f"grey-level change over 0.1 s in the {_a} third, {_b} half of the animal's own cut-out, "
                       "in units of its median change in this video")


@dataclass
class FeatureTable:
    """Features of one animal on a fixed time grid."""

    time_s: np.ndarray  # (G,) grid moments, seconds from the first video frame
    frame: np.ndarray  # (G,) row of the track used for each moment, -1 where none
    names: list[str]
    values: np.ndarray  # (G, F) float32, NaN where unknown
    individual: str
    body_length_px: float
    tiers: list[str]
    version: int = FEATURE_VERSION
    units: dict[str, str] = field(default_factory=dict)
    px_per_cm: float | None = None  # the scale, where known (for rules set in cm)

    def column(self, name: str) -> np.ndarray:
        return self.values[:, self.names.index(name)]

    @property
    def known(self) -> np.ndarray:
        """Grid moments with the animal found."""
        return self.frame >= 0


def time_grid(time_s: np.ndarray, rate_hz: float = 30.0, max_gap_steps: float = 1.5
              ) -> tuple[np.ndarray, np.ndarray]:
    """Grid moments from the first to the last frame and, for each, the nearest frame's row (or -1
    when the nearest frame is further than ``max_gap_steps`` usual frame steps away)."""
    time_s = np.asarray(time_s, float)
    if len(time_s) == 0:
        return np.zeros(0), np.zeros(0, int)
    grid = np.arange(time_s[0], time_s[-1] + 1e-9, 1.0 / rate_hz)
    j = np.clip(np.searchsorted(time_s, grid), 1, max(len(time_s) - 1, 1))
    if len(time_s) == 1:
        return grid, np.zeros(len(grid), int)
    left, right = time_s[j - 1], time_s[j]
    nearest = np.where(grid - left <= right - grid, j - 1, j)
    step = float(np.median(np.diff(time_s)))
    far = np.abs(time_s[nearest] - grid) > max_gap_steps * step
    nearest[far] = -1
    return grid, nearest


def _body_length(tracks: Tracks, i: int) -> float:
    found = tracks.found(i)
    if found.any():
        lengths = tracks.length[found, i]
        lengths = lengths[np.isfinite(lengths)]
        if len(lengths):
            return float(np.median(lengths))
    if "nose" in tracks.keypoints and "tail_base" in tracks.keypoints:
        d = np.linalg.norm(tracks.point("nose", i) - tracks.point("tail_base", i), axis=1)
        if np.isfinite(d).any():
            return float(np.nanmedian(d))
    raise ValueError(f"no body length can be measured for {tracks.individuals[i]}")


def _eccentricity(tracks: Tracks, i: int) -> np.ndarray:
    out = np.full(tracks.n_frames, np.nan, np.float32)
    for t in range(tracks.n_frames):
        poly = tracks.outlines.get(t, i) if tracks.outlines is not None else None
        if poly is None or len(poly) < 3:
            continue
        m = cv2.moments(poly.astype(np.float32))
        if m["m00"] <= 0:
            continue
        a, b, c = m["mu20"] / m["m00"], m["mu11"] / m["m00"], m["mu02"] / m["m00"]
        root = np.sqrt(max(((a - c) / 2) ** 2 + b * b, 0.0))
        big, small = (a + c) / 2 + root, (a + c) / 2 - root
        if big > 0:
            out[t] = np.sqrt(max(1.0 - max(small, 0.0) / big, 0.0))
    return out


def _signed_floor_distance(tracks: Tracks, arena) -> np.ndarray | None:  # noqa: ANN001
    video = tracks.attrs.get("video") or {}
    w, h = video.get("width"), video.get("height")
    if arena is None or not w or not h:
        return None
    floor = arena.floor_mask(int(w), int(h)).astype(np.uint8)
    inside = cv2.distanceTransform(floor, cv2.DIST_L2, 5)
    outside = cv2.distanceTransform(1 - floor, cv2.DIST_L2, 5)
    return inside - outside


def _sample(dist: np.ndarray, pts: np.ndarray) -> np.ndarray:
    out = np.full(len(pts), np.nan, np.float32)
    ok = np.isfinite(pts).all(axis=1)
    x = np.clip(np.round(pts[ok, 0]).astype(int), 0, dist.shape[1] - 1)
    y = np.clip(np.round(pts[ok, 1]).astype(int), 0, dist.shape[0] - 1)
    out[ok] = dist[y, x]
    return out


def _angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Unsigned angle between direction vectors (rows), NaN where either is missing or zero."""
    na, nb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = np.einsum("ij,ij->i", a, b) / (na * nb)
    return np.arccos(np.clip(cos, -1, 1))


def frame_features(tracks: Tracks, individual: int = 0, arena=None, rate_hz: float = 30.0  # noqa: ANN001
                   ) -> FeatureTable:
    """The base features (no windows) of one animal on the time grid."""
    i = individual
    grid, rows = time_grid(tracks.time_s, rate_hz)
    found = tracks.state[:, i] != FrameState.NOT_FOUND
    found &= np.isfinite(tracks.position[:, i, tracks.keypoint_index("body_centre")]).all(axis=1)
    rows = np.where((rows >= 0) & found[np.maximum(rows, 0)], rows, -1)
    body = _body_length(tracks, i)
    ok = rows >= 0
    dt = 1.0 / rate_hz

    def on_grid(per_frame: np.ndarray) -> np.ndarray:
        per_frame = np.asarray(per_frame, np.float32)
        out = np.full((len(grid),) + per_frame.shape[1:], np.nan, np.float32)
        out[ok] = per_frame[rows[ok]]
        return out

    def rate(x: np.ndarray) -> np.ndarray:
        """Central difference on the grid; NaN next to a gap."""
        d = np.full_like(x, np.nan)
        d[1:-1] = (x[2:] - x[:-2]) / (2 * dt)
        return d

    cols: dict[str, np.ndarray] = {}
    centre = on_grid(tracks.point("body_centre", i)) / body
    v = np.stack([rate(centre[:, 0]), rate(centre[:, 1])], axis=1)
    cols["speed"] = np.linalg.norm(v, axis=1)
    heading = on_grid(tracks.orientation[:, i])
    unwrapped = heading.copy()
    good = np.isfinite(heading)
    if good.any():
        unwrapped[good] = np.unwrap(heading[good])  # gaps are bridged; the rate next to them is NaN anyway
    cols["turning"] = np.abs(rate(unwrapped))
    cols["length"] = on_grid(tracks.length[:, i]) / body
    cols["width"] = on_grid(tracks.width[:, i]) / body
    cols["area"] = on_grid(tracks.area[:, i]) / body**2
    with np.errstate(invalid="ignore", divide="ignore"):
        cols["elongation"] = cols["length"] / cols["width"]
    cols["eccentricity"] = on_grid(_eccentricity(tracks, i))
    cols["length_change"] = rate(cols["length"])
    cols["area_change"] = rate(cols["area"])
    tiers = ["outline"]
    if "body_motion" in tracks.signals:
        cols["body_motion"] = on_grid(tracks.signals["body_motion"][:, i])
    picture = [k for k in tracks.signals if k.startswith("motion_") and k in DEFINITIONS]
    if picture:
        tiers.append("picture")
        for k in picture:
            cols[k] = on_grid(tracks.signals[k][:, i])
    nose = tail = None
    if "nose" in tracks.keypoints:
        nose = on_grid(tracks.point("nose", i)) / body
        cols["nose_to_centre"] = np.linalg.norm(nose - centre, axis=1)
        rel = nose - centre
        cols["nose_speed_own"] = np.linalg.norm(np.stack([rate(rel[:, 0]), rate(rel[:, 1])], axis=1), axis=1)
    if "tail_base" in tracks.keypoints:
        tail = on_grid(tracks.point("tail_base", i)) / body
        cols["tail_to_centre"] = np.linalg.norm(tail - centre, axis=1)
    dist = _signed_floor_distance(tracks, arena)
    if dist is not None:
        cols["wall_distance"] = on_grid(_sample(dist, tracks.point("body_centre", i))) / body
        if nose is not None:
            reach = -on_grid(_sample(dist, tracks.point("nose", i))) / body
            cols["nose_beyond_floor"] = np.where(np.isfinite(reach), np.maximum(reach, 0.0), np.nan)
    if {"left_ear", "right_ear"} <= set(tracks.keypoints) and nose is not None and tail is not None:
        tiers.append("pose")
        le = on_grid(tracks.point("left_ear", i)) / body
        re = on_grid(tracks.point("right_ear", i)) / body
        mid = (le + re) / 2
        cols["head_angle"] = _angle(nose - mid, centre - tail)
        cols["ear_spread"] = np.linalg.norm(le - re, axis=1)
    if tracks.n_individuals > 1 and nose is not None:
        tiers.append("pair")
        for j, other_name in enumerate(tracks.individuals):
            if j == i:
                continue
            other = "other" if tracks.n_individuals == 2 else other_name
            oc = on_grid(tracks.point("body_centre", j)) / body
            on = on_grid(tracks.point("nose", j)) / body
            d = np.linalg.norm(oc - centre, axis=1)
            cols[f"pair_distance:{other}"] = d
            cols[f"nose_to_nose:{other}"] = np.linalg.norm(on - nose, axis=1)
            cols[f"nose_to_body:{other}"] = np.linalg.norm(oc - nose, axis=1)
            if "tail_base" in tracks.keypoints:
                ot = on_grid(tracks.point("tail_base", j)) / body
                cols[f"nose_to_tail:{other}"] = np.linalg.norm(ot - nose, axis=1)
            own = np.stack([np.cos(heading), np.sin(heading)], axis=1)
            oh = on_grid(tracks.orientation[:, j])
            cols[f"facing:{other}"] = _angle(own, oc - centre)
            cols[f"relative_heading:{other}"] = _angle(own, np.stack([np.cos(oh), np.sin(oh)], axis=1))
            cols[f"closing_speed:{other}"] = -rate(d)
            cols[f"other_speed:{other}"] = np.linalg.norm(np.stack([rate(oc[:, 0]), rate(oc[:, 1])], axis=1), axis=1)
            if tail is not None:
                cols[f"other_nose_to_tail:{other}"] = np.linalg.norm(on - tail, axis=1)
    names = list(cols)
    values = np.stack([np.asarray(cols[k], np.float32) for k in names], axis=1)
    values[~ok] = np.nan
    units = {k: DEFINITIONS[k.split(":")[0]][0] for k in names}
    scale = arena.px_per_cm if arena is not None and arena.px_per_cm else tracks.attrs.get("px_per_cm")
    return FeatureTable(grid, rows, names, values, tracks.individuals[i], body, tiers, units=units,
                        px_per_cm=float(scale) if scale else None)


def _rolling(x: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Mean, SD, min and max over a centred window of ``n`` samples, ignoring NaN (NaN where the
    window holds fewer than half its samples)."""
    good = np.isfinite(x)
    z = np.where(good, x, 0.0).astype(np.float64)
    kernel = np.ones(n)
    cnt = np.convolve(good.astype(float), kernel, "same")
    s1 = np.convolve(z, kernel, "same")
    s2 = np.convolve(z * z, kernel, "same")
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = s1 / cnt
        sd = np.sqrt(np.maximum(s2 / cnt - mean**2, 0.0))
    lo = minimum_filter1d(np.where(good, x, np.inf), n, mode="nearest")
    hi = maximum_filter1d(np.where(good, x, -np.inf), n, mode="nearest")
    enough = cnt >= max(1, n / 2)
    return tuple(np.where(enough, a, np.nan).astype(np.float32) for a in (mean, sd, lo, hi))


def windowed(table: FeatureTable, windows_s: tuple[float, ...] = WINDOWS_S, rate_hz: float = 30.0
             ) -> FeatureTable:
    """The base features plus mean, SD, minimum and maximum of each over every window. Columns are
    named ``<feature>`` and ``<feature>@<window>s:<stat>``. Unknown moments stay NaN."""
    names = list(table.names)
    cols = [table.values]
    units = dict(table.units)
    for w in windows_s:
        n = max(1, int(round(w * rate_hz)))
        n += 1 - n % 2  # odd, so the window is centred
        for k, name in enumerate(table.names):
            stats = _rolling(table.values[:, k], n)
            for stat, arr in zip(STATS, stats, strict=True):
                col = f"{name}@{w:g}s:{stat}"
                names.append(col)
                cols.append(arr[:, None])
                units[col] = table.units.get(name, "")
    values = np.concatenate(cols, axis=1)
    values[~table.known] = np.nan
    return FeatureTable(table.time_s, table.frame, names, values, table.individual, table.body_length_px,
                        table.tiers, table.version, units, table.px_per_cm)
