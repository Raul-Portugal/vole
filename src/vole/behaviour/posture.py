"""Posture and gait from the general pose model's points, seen from above (docs/PARITY.md section 12, D5).

Posture, frame by frame (needs nose, neck, the model's body centre and tail base; sides or hips for the width):

* ``spine_bend``: the angle between the front half of the body (body centre to neck) and the back half (tail base
  to body centre), in degrees, 0 when straight; signed positive when the head is turned to the animal's left.
* ``body_stretch``: the length of the line nose - neck - body centre - tail base divided by this animal's median
  of it; above 1 the animal is stretched out (as in stretch-attend), below 1 bunched up (as in a hunched sit).
* ``body_width``: distance between the left and right mid-sides (or hips), in body lengths.

Gait, without paws (no open top-view paw labels exist; JABS, Sheppard et al. 2022, measures strides from the hind
paws): when a mouse walks, its nose and hips sway from side to side once per stride. During straight walking
(body centre faster than ``walk_speed`` body lengths per second, heading turning less than ``max_turn`` rad/s,
for at least 1.28 s), each 32-frame window's sideways sway of the nose and the fore-aft difference between the
hips are turned into a power spectrum; the animal's stride frequency is the peak, between 2 and 8 Hz, of its
walking spectrum divided by its resting spectrum (the same signals while still: tracking jitter, not stride).
Measured on Sturman et al.'s open field (the lab's DeepLabCut points): a clear peak near 4.3 Hz with a harmonic
near 9 Hz, which is not seen at rest. Stride length is walking speed divided by stride frequency.

Everything is in body lengths, seconds and degrees; cm where the scale is known. Nothing here claims accuracy
against paws or a treadmill.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vole.tracks import FrameState, Tracks

POSTURE_POINTS = ("nose", "neck", "mouse_center", "tail_base")
WINDOW = 32  # frames per spectral window (1.28 s at 25 frames per second)


@dataclass(frozen=True)
class GaitSettings:
    walk_speed: float = 1.5  # body lengths per second
    walk_speed_max: float = float("inf")  # for stride frequency within a band of speeds
    max_turn: float = 2.0  # rad/s
    rest_speed: float = 0.5
    min_confidence: float = 0.5
    band_hz: tuple[float, float] = (2.0, 8.0)
    min_walk_windows: int = 8  # fewer straight-walking windows: no stride frequency


def _point(tracks: Tracks, name: str, i: int) -> np.ndarray | None:
    for n in (name, f"pose_{name}"):
        if n in tracks.keypoints:
            p = tracks.point(n, i).astype(float)
            c = tracks.confidence[:, i, tracks.keypoint_index(n)]
            p[np.isfinite(c) & (c < 0.5)] = np.nan
            return p
    return None


def _angle_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Signed angle from vector ``b`` to vector ``a`` in degrees (image coordinates, y down: positive is the
    animal's left when ``b`` points along the body)."""
    cross = b[:, 0] * a[:, 1] - b[:, 1] * a[:, 0]
    dot = (a * b).sum(1)
    return -np.degrees(np.arctan2(cross, dot))


def posture_signals(tracks: Tracks, i: int = 0) -> dict[str, np.ndarray] | None:
    """Per frame of the track: ``spine_bend`` (degrees), ``body_stretch`` (ratio), ``body_width`` (body lengths);
    None without the four posture points."""
    pts = {n: _point(tracks, n, i) for n in POSTURE_POINTS}
    if any(v is None for v in pts.values()):
        return None
    nose, neck, cen, tail = (pts[n] for n in POSTURE_POINTS)
    bend = _angle_deg(neck - cen, cen - tail)
    path = (np.linalg.norm(nose - neck, axis=1) + np.linalg.norm(neck - cen, axis=1)
            + np.linalg.norm(cen - tail, axis=1))
    med = np.nanmedian(path) if np.isfinite(path).any() else np.nan
    length = np.nanmedian(np.linalg.norm(nose - tail, axis=1)) if np.isfinite(nose - tail).any() else np.nan
    width = np.full(len(nose), np.nan)
    for a, b in (("left_midside", "right_midside"), ("left_hip", "right_hip")):
        pa, pb = _point(tracks, a, i), _point(tracks, b, i)
        if pa is not None and pb is not None:
            w = np.linalg.norm(pa - pb, axis=1) / length
            width = np.where(np.isfinite(width), width, w)
    lost = tracks.state[:, i] == FrameState.NOT_FOUND
    out = {"spine_bend": bend, "body_stretch": path / med, "body_width": width}
    for v in out.values():
        v[lost] = np.nan
    return out


def _uniform(tracks: Tracks) -> tuple[np.ndarray, np.ndarray, float]:
    """A grid at the video's own frame rate and, per moment, the nearest frame (or -1 across a gap)."""
    t = tracks.time_s
    step = float(np.median(np.diff(t))) if len(t) > 1 else 1.0
    grid = np.arange(t[0], t[-1] + 1e-9, step) if len(t) else np.zeros(0)
    j = np.clip(np.searchsorted(t, grid), 0, max(len(t) - 1, 0))
    jm = np.clip(j - 1, 0, None)
    near = np.where(np.abs(t[jm] - grid) < np.abs(t[j] - grid), jm, j)
    near[np.abs(t[near] - grid) > 0.6 * step] = -1
    return grid, near, 1.0 / step


def _smooth(x: np.ndarray, n: int) -> np.ndarray:
    k = np.ones(n) / n
    if x.ndim == 1:
        return np.convolve(x, k, mode="same")
    return np.stack([np.convolve(x[:, j], k, mode="same") for j in range(x.shape[1])], 1)


def _runs(mask: np.ndarray, min_len: int) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    return [(a, b) for a, b in zip(edges[::2], edges[1::2], strict=True) if b - a >= min_len]


def gait(tracks: Tracks, i: int = 0, settings: GaitSettings | None = None,
         window_s: tuple[float, float] | None = None) -> dict:
    """Stride frequency (Hz), stride length (body lengths, and cm with a scale), walking speed, the share of time
    walking straight and the windows used; ``stride_hz`` is None when too little straight walking was seen."""
    s = settings or GaitSettings()
    nose, neck, tail = (_point(tracks, n, i) for n in ("nose", "neck", "tail_base"))
    cen = _point(tracks, "mouse_center", i)
    hl, hr = _point(tracks, "left_hip", i), _point(tracks, "right_hip", i)
    if cen is None or "body_centre" in tracks.keypoints:
        cen = tracks.point("body_centre", i).astype(float) if cen is None else cen
    out: dict = {"stride_hz": None, "stride_length_bl": None, "stride_length_cm": None, "walking_speed_bl_s": None,
                 "straight_walking_s": 0.0, "walk_windows": 0, "rest_windows": 0, "peak_contrast": None}
    if nose is None or tail is None or neck is None:
        out["why"] = "needs the pose model's nose, neck and tail base"
        return out
    grid, near, fps = _uniform(tracks)
    if len(grid) < 4 * WINDOW:
        out["why"] = "too short"
        return out

    def g(p: np.ndarray) -> np.ndarray:
        q = np.full((len(grid), 2), np.nan)
        ok = near >= 0
        q[ok] = p[near[ok]]
        return q

    nose, neck, tail, cen = g(nose), g(neck), g(tail), g(cen)
    hips = (g(hl), g(hr)) if hl is not None and hr is not None else None
    length = float(np.nanmedian(np.linalg.norm(nose - tail, axis=1)))
    v = np.gradient(_smooth(np.nan_to_num(cen), 5), axis=0) * fps / length
    speed = np.linalg.norm(v, axis=1)
    axis = _smooth(np.nan_to_num(neck - tail), 9)
    axis /= np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1e-9)
    turn = np.abs(np.gradient(np.unwrap(np.arctan2(axis[:, 1], axis[:, 0])))) * fps
    have = np.isfinite(nose).all(1) & np.isfinite(cen).all(1) & np.isfinite(neck).all(1) & np.isfinite(tail).all(1)
    if hips is not None:
        have &= np.isfinite(hips[0]).all(1) & np.isfinite(hips[1]).all(1)
    # moments next to a gap have smoothed speeds and headings that mix in the gap: not used
    from scipy.ndimage import binary_erosion

    if window_s is not None:  # only the analysis window (video timestamps)
        have &= (grid >= window_s[0]) & (grid < window_s[1])
    have = binary_erosion(have, np.ones(9, bool), border_value=0)
    nfft = 128
    freqs = np.fft.rfftfreq(nfft, 1 / fps)
    spectra: dict[str, list[np.ndarray]] = {"walk": [], "rest": []}
    walk_speeds = []
    t_win = np.arange(WINDOW)
    han = np.hanning(WINDOW)
    walking = (speed > s.walk_speed) & (speed <= s.walk_speed_max) & (turn < s.max_turn) & have
    for kind, mask in (("walk", walking),
                       ("rest", (speed < s.rest_speed) & have)):
        for a, b in _runs(mask, WINDOW):
            for w0 in range(a, b - WINDOW + 1, WINDOW // 2):
                sl = slice(w0, w0 + WINDOW)
                d = axis[sl]
                side = np.stack([-d[:, 1], d[:, 0]], 1)
                sigs = [((nose[sl] - cen[sl]) * side).sum(1) / length]
                if hips is not None:
                    sigs.append(((hips[0][sl] - hips[1][sl]) * d).sum(1) / length)
                ps_sum = np.zeros(len(freqs))
                for x in sigs:
                    x = x - np.polyval(np.polyfit(t_win, x, 2), t_win)
                    ps = np.abs(np.fft.rfft(x * han, nfft)) ** 2
                    ps_sum += ps / max(ps.sum(), 1e-12)
                spectra[kind].append(ps_sum)
                if kind == "walk":
                    walk_speeds.append(float(speed[sl].mean()))
    out["walk_windows"], out["rest_windows"] = len(spectra["walk"]), len(spectra["rest"])
    out["straight_walking_s"] = round(sum(b - a for a, b in _runs(walking, WINDOW)) / fps, 1)
    out["_windows"] = {"freqs": freqs, "walk": np.array(spectra["walk"]), "speeds": np.array(walk_speeds),
                       "rest": np.array(spectra["rest"])}  # for pooling over animals; not exported
    if len(spectra["walk"]) < s.min_walk_windows:
        out["why"] = f"only {len(spectra['walk'])} windows of straight walking (needs {s.min_walk_windows})"
        return out
    rest = np.mean(spectra["rest"], 0) if len(spectra["rest"]) >= s.min_walk_windows else None
    f_peak, contrast = stride_peak(freqs, np.mean(spectra["walk"], 0), rest, s.band_hz)
    walk_bl = float(np.median(walk_speeds))
    out.update({"stride_hz": round(f_peak, 2), "walking_speed_bl_s": round(walk_bl, 3),
                "stride_length_bl": round(walk_bl / f_peak, 3), "peak_contrast": round(contrast, 2)})
    scale = tracks.attrs.get("px_per_cm")
    if scale:
        out["stride_length_cm"] = round(walk_bl * length / float(scale) / f_peak, 2)
    return out


def stride_peak(freqs: np.ndarray, walk: np.ndarray, rest: np.ndarray | None,
                band_hz: tuple[float, float] = (2.0, 8.0)) -> tuple[float, float]:
    """The stride frequency: the peak, within ``band_hz``, of the walking spectrum over the resting one (or, without
    rest, over a straight line through the log spectrum: the tracking's own noise); and how far the peak stands
    above the band's median."""
    if rest is not None:
        ratio = walk / np.maximum(rest, 1e-12)
    else:
        fps2 = freqs[-1]
        band_all = (freqs > 1) & (freqs < fps2)
        fit = np.polyfit(np.log(freqs[band_all]), np.log(walk[band_all] + 1e-12), 1)
        ratio = walk / np.exp(np.polyval(fit, np.log(np.maximum(freqs, 1e-3))))
    band = (freqs >= band_hz[0]) & (freqs <= band_hz[1])
    k = int(np.flatnonzero(band)[np.argmax(ratio[band])])
    f_peak = float(freqs[k])
    if 0 < k < len(freqs) - 1:  # parabolic refinement on the log ratio
        y0, y1, y2 = np.log(ratio[k - 1:k + 2])
        den = y0 - 2 * y1 + y2
        if den < 0:
            f_peak += float(np.clip(0.5 * (y0 - y2) / den, -1, 1)) * (freqs[1] - freqs[0])
    return f_peak, float(ratio[k] / np.median(ratio[band]))


def posture_measures(tracks: Tracks, i: int = 0, gait_settings: GaitSettings | None = None,
                     window_s: tuple[float, float] | None = None) -> dict:
    """Per animal: posture medians (overall, still, walking), shares of time stretched and bunched, and gait; over
    ``window_s`` (video timestamps) when given."""
    sig = posture_signals(tracks, i)
    out: dict = {"available": sig is not None}
    if sig is None:
        out["why"] = "needs the pose model's nose, neck, body centre and tail base"
        return out
    from vole.behaviour.features import _body_length

    body = _body_length(tracks, i)
    c = tracks.point("body_centre", i).astype(float)
    dt = np.gradient(tracks.time_s)
    speed = np.linalg.norm(np.gradient(c, axis=0), axis=1) / np.maximum(dt, 1e-9) / body
    still, moving = speed < 0.5, speed > 1.5
    if window_s is not None:
        inside = (tracks.time_s >= window_s[0]) & (tracks.time_s < window_s[1])
        for v in sig.values():
            v[~inside] = np.nan

    def med(x: np.ndarray, m: np.ndarray | None = None) -> float | None:
        v = x if m is None else x[m]
        v = v[np.isfinite(v)]
        return round(float(np.median(v)), 3) if len(v) else None

    bend = np.abs(sig["spine_bend"])
    st = sig["body_stretch"]
    known = np.isfinite(st)
    out.update({
        "spine_bend_deg_median": med(bend), "spine_bend_deg_still": med(bend, still),
        "spine_bend_deg_walking": med(bend, moving),
        "body_stretch_median": med(st), "body_stretch_still": med(st, still),
        "stretched_share": round(float((st[known] > 1.1).mean()), 4) if known.any() else None,
        "bunched_share": round(float((st[known] < 0.85).mean()), 4) if known.any() else None,
        "body_width_bl_median": med(sig["body_width"]),
        "body_width_bl_still": med(sig["body_width"], still),
    })
    out["gait"] = {k: v for k, v in gait(tracks, i, gait_settings, window_s).items() if not k.startswith("_")}
    return out


# What the application shows and exports per animal: (key in posture_measures, or "gait.<key>"), label, unit, meaning
EXPORTED: list[tuple[str, str, str, str]] = [
    ("spine_bend_deg_median", "Spine bend", "degrees",
     "median angle between the front and back halves of the body (0 straight)"),
    ("spine_bend_deg_walking", "Spine bend while walking", "degrees", "the same while the body centre moves faster "
                                                                      "than 1.5 body lengths per second"),
    ("body_stretch_still", "Body stretch at rest", "ratio", "nose-neck-centre-tail base line over the animal's median "
                                                            "of it, while still (above 1 stretched out)"),
    ("stretched_share", "Time stretched out", "share", "share of moments with that line over 1.1 times its median"),
    ("bunched_share", "Time bunched up", "share", "share of moments with that line under 0.85 times its median"),
    ("body_width_bl_median", "Body width", "body lengths", "median distance between the two mid-sides (or hips)"),
    ("gait.stride_hz", "Stride frequency", "Hz", "the rhythm of the side-to-side sway of nose and hips during "
                                                 "straight walking (no paws are seen; not checked against paws)"),
    ("gait.stride_length_bl", "Stride length", "body lengths", "walking speed over stride frequency"),
    ("gait.walking_speed_bl_s", "Straight-walking speed", "body lengths/s", "median speed in the windows used for "
                                                                            "the stride"),
    ("gait.straight_walking_s", "Straight walking used", "s", "time of straight walking the stride was measured on"),
]


def exported_values(m: dict) -> dict[str, float | None]:
    """``EXPORTED``'s values from one ``posture_measures`` result, by key."""
    out = {}
    for key, *_ in EXPORTED:
        v = m.get("gait", {}).get(key[5:]) if key.startswith("gait.") else m.get(key)
        out[key] = float(v) if isinstance(v, (int, float)) and np.isfinite(v) else None
    return out
