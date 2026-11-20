"""Draw synthetic frames, encode the video, and write exact ground truth beside it."""

from __future__ import annotations

import json
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import NamedTuple

import av
import cv2
import numpy as np

from vole.tracks import CLASSICAL_KEYPOINTS, FrameState, Outlines, Tracks, save_tracks

from .arena import Arena, build_arena, wall_normals
from .body import (
    HALF_WIDTH,
    TAIL_SEGMENTS,
    U_HEAD,
    BodyGeometry,
    U,
    build_bodies,
    drag_tail,
    tail_polygon,
)
from .motion import simulate_group
from .scenario import Scenario, save_scenario

_SUB = 16  # sub-pixel steps used when filling polygons (shift = 4)
_EDGE_BLUR = 0.6  # pixels: softness of the animal's outline
_NOISE_BANK = 3
_NOISE_PAD = 16


class RenderedFrame(NamedTuple):
    image: np.ndarray  # (H, W) uint8 grey picture before encoding
    visible_fraction: np.ndarray  # (I,) share of each body not hidden by occluders or edge
    overlap: np.ndarray  # (I,) share of each body covered by another animal's body


@dataclass
class _Animal:
    name: str
    present: np.ndarray  # (T,) bool
    body: BodyGeometry
    tail: np.ndarray  # (T, n, 2) tail chain
    tail_root_px: float
    tail_tip_px: float
    grey: float | None
    contrast: float
    speed_cm_s: np.ndarray  # (T,)
    marks: tuple = ()
    width_px: float = 0.0


def _raster(polys: list[np.ndarray], pad: int, blur: float) -> tuple[np.ndarray, int, int]:
    """Anti-aliased coverage (0-1) of polygons in their own bounding box, which may extend
    beyond the frame. Returns the coverage and the box's top-left pixel."""
    allp = np.vstack(polys)
    x0, y0 = (np.floor(allp.min(0)).astype(int) - pad).tolist()
    x1, y1 = (np.ceil(allp.max(0)).astype(int) + pad).tolist()
    mask = np.zeros((y1 - y0 + 1, x1 - x0 + 1), np.uint8)
    off = np.array([x0, y0], np.float64)
    for p in polys:  # one call each: a single call would cut out the overlaps
        cv2.fillPoly(mask, [np.round((p - off) * _SUB).astype(np.int32)], 255,
                     lineType=cv2.LINE_AA, shift=4)
    alpha = mask.astype(np.float32) * (1 / 255)
    if blur > 0:
        cv2.GaussianBlur(alpha, (0, 0), blur, dst=alpha)
    return alpha, x0, y0


def _clip(shape: tuple[int, int], alpha: np.ndarray, x0: int, y0: int):
    """Frame window and matching coverage window, or None if they do not meet."""
    h, w = shape
    xs0, ys0 = max(x0, 0), max(y0, 0)
    xs1, ys1 = min(x0 + alpha.shape[1], w), min(y0 + alpha.shape[0], h)
    if xs0 >= xs1 or ys0 >= ys1:
        return None
    return (slice(ys0, ys1), slice(xs0, xs1)), alpha[ys0 - y0 : ys1 - y0, xs0 - x0 : xs1 - x0]


def _paint(img: np.ndarray, alpha: np.ndarray, x0: int, y0: int, value: float) -> None:
    c = _clip(img.shape, alpha, x0, y0)
    if c is not None:
        win, a = c
        region = img[win]
        region += a * (value - region)


def _darken(img: np.ndarray, alpha: np.ndarray, x0: int, y0: int, strength: float) -> None:
    c = _clip(img.shape, alpha, x0, y0)
    if c is not None:
        win, a = c
        img[win] *= 1 - strength * a


def _hand_polygons(tip: np.ndarray, base: np.ndarray, ppc: float) -> list[np.ndarray]:
    """Forearm from beyond the frame edge to a palm with four fingers."""
    d = (tip - base) / np.linalg.norm(tip - base)
    n = np.array([-d[1], d[0]])
    arm_w = 6.0 * ppc
    wrist = tip - d * 4.0 * ppc
    arm = np.array([base + n * arm_w / 2, wrist + n * arm_w / 2, wrist - n * arm_w / 2,
                    base - n * arm_w / 2])
    a = np.linspace(0, 2 * np.pi, 40, endpoint=False)[:, None]
    palm = tip - d * 1.0 * ppc + d * np.cos(a) * 4.5 * ppc + n * np.sin(a) * 4.0 * ppc
    fingers = [tip + d * 4.5 * ppc + n * off * ppc + d * np.cos(a) * 2.5 * ppc
               + n * np.sin(a) * 0.8 * ppc for off in (-2.7, -0.9, 0.9, 2.7)]
    return [arm, palm, *fingers]


class SceneRenderer:
    """Builds the whole scene once, then draws any nominal frame on demand.

    Frame ``k`` is the picture the camera would have captured at time ``k / fps``; whether it
    reaches the file is decided by :attr:`kept`. Drawing depends only on the scenario and ``k``,
    so the same scenario always gives the same pictures.
    """

    def __init__(self, scenario: Scenario) -> None:
        self.scenario = sc = scenario
        cond = sc.conditions
        seeds = np.random.SeedSequence(sc.seed).spawn(4 + len(sc.animals))
        rng_scene, rng_frames, rng_noise, rng_start = (np.random.default_rng(s) for s in seeds[:4])
        self.arena: Arena = build_arena(sc.arena, sc.width, sc.height, rng_scene)
        n = sc.n_nominal_frames
        self.times = np.arange(n) / sc.fps
        self.kept = rng_frames.random(n) >= cond.drop_probability
        self.kept[0] = True
        self.flicker = 1 + cond.flicker_sigma * np.clip(rng_frames.standard_normal(n), -3, 3)
        self.glare_amp = np.clip(1 + (cond.glare.flicker if cond.glare else 0)
                                 * rng_frames.uniform(-1, 1, n), 0, None)
        self.sway_phase = rng_frames.uniform(0, 2 * np.pi)
        self.noise_pick = np.stack([rng_frames.integers(0, _NOISE_BANK, n),
                                    rng_frames.integers(0, _NOISE_PAD, n),
                                    rng_frames.integers(0, _NOISE_PAD, n)], -1)
        self.noise = [cond.noise_sigma * rng_noise.standard_normal(
            (sc.height + _NOISE_PAD, sc.width + _NOISE_PAD), dtype=np.float32)
            for _ in range(_NOISE_BANK)] if cond.noise_sigma > 0 else []

        self.animals = self._build_animals(rng_start, seeds[4:])

        h, w = sc.height, sc.width
        self.gain_map = None
        if cond.gradient is not None:
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            a = np.radians(cond.gradient.angle_deg)
            ramp = (xx - (w - 1) / 2) * np.cos(a) + (yy - (h - 1) / 2) * np.sin(a)
            self.gain_map = 1 + cond.gradient.strength * ramp / np.abs(ramp).max()
        self.occ_alpha = np.zeros((h, w), np.float32)
        self.occ_layers = []
        for occ in cond.occluders:
            a, x0, y0 = _raster([np.asarray(occ.polygon)], 2, 0.0)
            self.occ_layers.append((a, x0, y0, occ.grey))
            c = _clip((h, w), a, x0, y0)
            if c is not None:
                np.maximum(self.occ_alpha[c[0]], c[1], out=self.occ_alpha[c[0]])
        self.glare_blob = None
        if cond.glare is not None:
            g = cond.glare
            r = int(np.ceil(2 * g.radius_px))
            cx, cy = g.centre_px
            x0, y0 = int(round(cx)) - r, int(round(cy)) - r
            yy, xx = np.mgrid[y0 : y0 + 2 * r + 1, x0 : x0 + 2 * r + 1]
            blob = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * (g.radius_px / 2) ** 2))
            self.glare_blob = (blob.astype(np.float32) * g.peak, x0, y0)
        self.walls = list(zip(self.arena.walls, wall_normals(self.arena), strict=True))
        if cond.reflection is not None and cond.reflection.line is not None:
            p0, p1 = (np.asarray(p, np.float64) for p in cond.reflection.line)
            d = (p1 - p0) / np.linalg.norm(p1 - p0)
            nrm = np.array([-d[1], d[0]])
            mid = (p0 + p1) / 2
            centre = np.mean(np.vstack(self.arena.floor), axis=0)
            self.walls = [((p0, p1), nrm if np.dot(centre - mid, nrm) < 0 else -nrm)]
        if cond.reflection is not None and not self.walls:
            raise ValueError("a reflection needs a wall line: give Reflection(line=...)")
        self.background_still = self._static_scene()

    # ------------------------------------------------------------------ set-up
    def _build_animals(self, rng_start: np.random.Generator, seeds) -> list[_Animal]:
        sc, arena = self.scenario, self.arena
        ppc = arena.px_per_cm
        names = sc.animal_names()
        animals = []
        starts: list[np.ndarray] = []
        rngs = []
        for spec, seed in zip(sc.animals, seeds, strict=True):
            rng = np.random.default_rng(seed)
            rngs.append(rng)
            width = spec.body_width_cm * ppc
            if spec.start_px is not None:
                start = np.asarray(spec.start_px, np.float64)
            else:
                ys, xs = np.nonzero(arena.clearance >= min(0.6 * width,
                                                           0.6 * arena.clearance.max()))
                for _ in range(50):
                    i = rng_start.integers(len(xs))
                    start = np.array([xs[i], ys[i]], np.float64)
                    if all(np.hypot(*(start - s)) > spec.length_cm * ppc for s in starts):
                        break
            starts.append(start)
        for i, spec in enumerate(sc.animals):
            if spec.follow is not None and not (0 <= spec.follow < len(sc.animals) and spec.follow != i):
                raise ValueError("an animal can only follow another animal of the scenario")
        trajectories = simulate_group(list(sc.animals), arena, self.times, sc.conditions.absent_s, starts, rngs)
        for spec, name, traj in zip(sc.animals, names, trajectories, strict=True):
            length, width = spec.length_cm * ppc, spec.body_width_cm * ppc
            idx = np.nonzero(traj.present)[0]
            bend, yaw = traj.bend[idx].copy(), traj.head_yaw[idx].copy()
            # The body centre must stay on the floor: straighten any body that would not.
            for _ in range(8):
                body = build_bodies(traj.anchor[idx], traj.heading[idx], bend, yaw, length,
                                    width)
                bad = np.array([not arena.on_floor(*c) for c in body.centre])
                if not bad.any():
                    break
                bend[bad] *= 0.5
                yaw[bad] *= 0.5
            else:
                bend[bad] = yaw[bad] = 0.0
                body = build_bodies(traj.anchor[idx], traj.heading[idx], bend, yaw, length,
                                    width)
            full = _expand(body, idx, len(self.times))
            back = full.midline[:, 0] - full.midline[:, 1]
            back /= np.maximum(np.hypot(back[:, 0], back[:, 1]), 1e-9)[:, None]
            tail = np.full((len(self.times), TAIL_SEGMENTS + 1, 2), np.nan)
            tail[idx] = drag_tail(full.midline[idx, 0], back[idx], spec.tail_ratio * length)
            speed = np.full(len(self.times), np.nan)
            if len(idx) > 1:
                c = full.centre[idx]
                speed[idx] = np.hypot(*np.gradient(c, self.times[idx], axis=0).T) / ppc
            animals.append(_Animal(
                name=name, present=traj.present, body=full, tail=tail,
                tail_root_px=0.14 * width, tail_tip_px=0.04 * width, grey=spec.grey,
                contrast=spec.contrast, speed_cm_s=speed, marks=spec.marks, width_px=width))
        return animals

    def _static_scene(self) -> np.ndarray:
        """The empty arena under the static conditions (uneven light, occluders), without
        noise, drift, flicker or glare: what an ideal empty-arena estimate would give."""
        img = self.arena.background.copy()
        self._occlude(img)
        if self.gain_map is not None:
            img *= self.gain_map
        return np.clip(np.rint(img), 0, 255).astype(np.uint8)

    def _occlude(self, img: np.ndarray) -> None:
        for a, x0, y0, grey in self.occ_layers:
            _paint(img, a, x0, y0, grey)

    # ------------------------------------------------------------------ drawing
    def render(self, k: int) -> RenderedFrame:
        """Draw nominal frame ``k``."""
        sc, cond = self.scenario, self.scenario.conditions
        ppc = self.arena.px_per_cm
        t = float(self.times[k])
        img = self.arena.background.copy()
        n_i = len(self.animals)
        visible = np.zeros(n_i)
        overlap = np.zeros(n_i)
        here = [a for a in self.animals if a.present[k]]

        if cond.hand is not None and not here and cond.absent_s > 0:
            self._draw_hand(img, t, cond.hand.grey)
        for a in here:
            polys = [a.body.outline[k], self._tail_poly(a, k)]
            if cond.shadow is not None:
                s = cond.shadow
                off = np.asarray(s.offset_cm) * ppc
                alpha, x0, y0 = _raster([p + off for p in polys], int(3 * s.blur_cm * ppc) + 2,
                                        s.blur_cm * ppc)
                _darken(img, alpha, x0, y0, s.strength)
            if cond.reflection is not None:
                self._draw_reflection(img, a, k, polys)
        bodies = []
        for i, a in enumerate(self.animals):
            if not a.present[k]:
                bodies.append(None)
                continue
            value = self._body_value(a, k)
            ta, tx, ty = _raster([self._tail_poly(a, k)], 2, _EDGE_BLUR)
            # the tail is a little paler than the body
            _paint(img, ta, tx, ty, value if a.grey is not None else value - 0.15 * a.contrast)
            ba, bx, by = _raster([a.body.outline[k]], 2, _EDGE_BLUR)
            _paint(img, ba, bx, by, value)
            if a.marks:
                self._draw_marks(img, a, k, value, ba, bx, by)
            bodies.append((ba, bx, by))
            c = _clip(img.shape, ba, bx, by)
            total = float(ba.sum())
            if c is not None and total > 0:
                visible[i] = float((c[1] * (1 - self.occ_alpha[c[0]])).sum()) / total
        if cond.tether is not None:
            for a in here:
                self._draw_tether(img, a, k, t)
        if n_i > 1:
            overlap = _overlaps(bodies)
        self._occlude(img)
        if self.gain_map is not None:
            img *= self.gain_map
        gain = float(self.flicker[k])
        if cond.drift is not None:
            gain *= 1 + cond.drift.amplitude * np.sin(2 * np.pi * t / cond.drift.period_s)
        if gain != 1.0:
            img *= gain
        if self.glare_blob is not None:
            blob, x0, y0 = self.glare_blob
            c = _clip(img.shape, blob, x0, y0)
            if c is not None:
                img[c[0]] += float(self.glare_amp[k]) * c[1]
        if self.noise:
            b, ox, oy = self.noise_pick[k]
            img += self.noise[b][oy : oy + sc.height, ox : ox + sc.width]
        np.clip(img, 0, 255, out=img)
        img += 0.5
        return RenderedFrame(img.astype(np.uint8), visible, overlap)

    def _draw_marks(self, img: np.ndarray, a: _Animal, k: int, value: float, ba: np.ndarray, bx: int,
                    by: int) -> None:
        """The animal's own faint marks, kept inside its body."""
        mid = a.body.midline[k]
        n = len(mid) - 1
        for u, v, radius, grey in a.marks:
            x = float(np.clip(u, 0, 1)) * n
            i0 = min(int(x), n - 1)
            p = mid[i0] + (x - i0) * (mid[i0 + 1] - mid[i0])
            d = mid[i0 + 1] - mid[i0]
            d = d / max(float(np.hypot(*d)), 1e-9)
            half = float(np.interp(u, U, HALF_WIDTH)) * a.width_px / 2
            c = p + np.array([-d[1], d[0]]) * v * half
            r = max(radius * a.width_px, 1.0)
            ang = np.linspace(0, 2 * np.pi, 16, endpoint=False)
            alpha, x0, y0 = _raster([c + r * np.c_[np.cos(ang), np.sin(ang)]], int(r) + 2, 0.4 * r)
            # within the body only
            h, w = alpha.shape
            sub = np.zeros_like(alpha)
            ys0, xs0 = max(y0 - by, 0), max(x0 - bx, 0)
            ys1, xs1 = min(y0 - by + h, ba.shape[0]), min(x0 - bx + w, ba.shape[1])
            if ys0 < ys1 and xs0 < xs1:
                sub[ys0 - (y0 - by):ys1 - (y0 - by), xs0 - (x0 - bx):xs1 - (x0 - bx)] = ba[ys0:ys1, xs0:xs1]
            _paint(img, alpha * sub, x0, y0, value + grey)

    def _tail_poly(self, a: _Animal, k: int) -> np.ndarray:
        return tail_polygon(a.tail[k], a.tail_root_px, a.tail_tip_px)

    def _body_value(self, a: _Animal, k: int) -> float:
        """Grey level of the body: absolute, or the mean floor under it plus the contrast."""
        if a.grey is not None:
            return float(a.grey)
        alpha, x0, y0 = _raster([a.body.outline[k]], 0, 0.0)
        c = _clip(self.arena.background.shape, alpha, x0, y0)
        if c is None:
            return float(np.mean(self.arena.background)) + a.contrast
        win, w = c
        return float((self.arena.background[win] * w).sum() / max(w.sum(), 1e-6)) + a.contrast

    def _draw_reflection(self, img: np.ndarray, a: _Animal, k: int, polys) -> None:
        r = self.scenario.conditions.reflection
        assert r is not None
        centre = a.body.centre[k]
        reach = r.max_distance_cm * self.arena.px_per_cm
        for (p0, p1), nrm in self.walls:
            seg = p1 - p0
            along = np.dot(centre - p0, seg) / np.dot(seg, seg)
            dist = -np.dot(centre - p0, nrm)
            if not (0 <= dist < reach and -0.1 < along < 1.1):
                continue
            mirrored = [p - 2 * ((p - p0) @ nrm)[:, None] * nrm for p in polys]
            alpha, x0, y0 = _raster(mirrored, 2, 1.0)
            yy, xx = np.mgrid[y0 : y0 + alpha.shape[0], x0 : x0 + alpha.shape[1]]
            alpha *= ((xx - p0[0]) * nrm[0] + (yy - p0[1]) * nrm[1]) > 0
            alpha *= r.strength * (1 - dist / reach)
            _paint(img, alpha, x0, y0, self._body_value(a, k))

    def _draw_tether(self, img: np.ndarray, a: _Animal, k: int, t: float) -> None:
        tt = self.scenario.conditions.tether
        assert tt is not None
        mid = a.body.midline[k]
        j = U_HEAD * (len(mid) - 1)
        head = mid[int(j)] + (j - int(j)) * (mid[int(j) + 1] - mid[int(j)])
        anchor = np.asarray(tt.anchor_px)
        d = anchor - head
        nrm = np.array([-d[1], d[0]]) / max(np.hypot(*d), 1e-6)
        sag = tt.sag_cm * self.arena.px_per_cm * (1 + 0.4 * np.sin(2 * np.pi * t / 2.3
                                                                     + self.sway_phase))
        ctrl = (head + anchor) / 2 + nrm * sag
        s = np.linspace(0, 1, 32)[:, None]
        curve = (1 - s) ** 2 * head + 2 * s * (1 - s) * ctrl + s**2 * anchor
        x0, y0 = (np.floor(curve.min(0)).astype(int) - tt.width_px - 2).tolist()
        x1, y1 = (np.ceil(curve.max(0)).astype(int) + tt.width_px + 2).tolist()
        mask = np.zeros((y1 - y0 + 1, x1 - x0 + 1), np.uint8)
        pts = np.round((curve - [x0, y0]) * _SUB).astype(np.int32)
        cv2.polylines(mask, [pts], False, 255, tt.width_px, cv2.LINE_AA, 4)
        _paint(img, mask.astype(np.float32) * (1 / 255), x0, y0, tt.grey)

    def _draw_hand(self, img: np.ndarray, t: float, grey: float) -> None:
        absent = self.scenario.conditions.absent_s
        t0, t1 = 0.15 * absent, 0.85 * absent
        if not t0 < t < t1:
            return
        reach = np.sin(np.pi * (t - t0) / (t1 - t0))
        target = np.mean(np.vstack(self.arena.floor), axis=0)
        base = np.array([target[0] + 0.1 * self.scenario.width, self.scenario.height + 80.0])
        tip = base + reach * (target - base)
        alpha, x0, y0 = _raster(_hand_polygons(tip, base, self.arena.px_per_cm), 3, 1.5)
        _paint(img, alpha, x0, y0, grey)


def _expand(body: BodyGeometry, idx: np.ndarray, n: int) -> BodyGeometry:
    """Spread per-present-frame geometry onto all nominal frames, NaN elsewhere."""
    def grow(x: np.ndarray) -> np.ndarray:
        out = np.full((n, *x.shape[1:]), np.nan)
        out[idx] = x
        return out

    return BodyGeometry(outline=grow(body.outline), midline=grow(body.midline),
                        centre=grow(body.centre), area=grow(body.area),
                        length=grow(body.length), width=grow(body.width))


def _overlaps(bodies: list) -> np.ndarray:
    """Share of each body's coverage that another body also covers."""
    out = np.zeros(len(bodies))
    for i, bi in enumerate(bodies):
        if bi is None:
            continue
        ai, xi, yi = bi
        shared = np.zeros_like(ai)
        for j, bj in enumerate(bodies):
            if j == i or bj is None:
                continue
            aj, xj, yj = bj
            xs0, ys0 = max(xi, xj), max(yi, yj)
            xs1 = min(xi + ai.shape[1], xj + aj.shape[1])
            ys1 = min(yi + ai.shape[0], yj + aj.shape[0])
            if xs0 >= xs1 or ys0 >= ys1:
                continue
            win = shared[ys0 - yi : ys1 - yi, xs0 - xi : xs1 - xi]
            np.maximum(win, aj[ys0 - yj : ys1 - yj, xs0 - xj : xs1 - xj], out=win)
        out[i] = float(np.minimum(ai, shared).sum() / max(ai.sum(), 1e-6))
    return out


# ---------------------------------------------------------------------- output
@dataclass
class SynthResult:
    """Everything written for one synthetic video."""

    video_path: Path
    truth_path: Path
    extras_path: Path
    scenario_path: Path
    background_path: Path  # empty arena under the static conditions, as a PNG
    truth: Tracks
    zones: dict[str, np.ndarray]  # name -> polygon in pixels; ``extras["zone"]`` indexes this
    px_per_cm: float
    extras: dict[str, np.ndarray]


def render_scenario(scenario: Scenario, out_dir: str | Path, quality: int = 2) -> SynthResult:
    """Render ``scenario`` to ``out_dir`` and write its ground truth.

    ``quality`` is the MPEG-4 quantiser, 1 (best, largest file) to 31. Frames are written with
    explicit timestamps on a 1/fps clock, so dropped frames leave real gaps; the truth's
    ``time_s`` is read back from the written file.
    """
    if not 1 <= quality <= 31:
        raise ValueError("quality must be between 1 and 31")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = scenario.name
    renderer = SceneRenderer(scenario)
    kept = np.nonzero(renderer.kept)[0]
    n_i = len(renderer.animals)
    visible = np.zeros((len(kept), n_i))
    overlap = np.zeros((len(kept), n_i))

    video_path = out_dir / f"{stem}.mp4"
    rate = Fraction(scenario.fps).limit_denominator(100000)
    with av.open(str(video_path), "w") as container:
        stream = container.add_stream("mpeg4", rate=rate)
        stream.width, stream.height = scenario.width, scenario.height
        stream.pix_fmt = "yuv420p"
        stream.time_base = 1 / rate
        cc = stream.codec_context
        cc.time_base = 1 / rate
        cc.max_b_frames = 0
        cc.qmin = cc.qmax = quality
        for row, k in enumerate(kept):
            fr = renderer.render(int(k))
            visible[row], overlap[row] = fr.visible_fraction, fr.overlap
            frame = av.VideoFrame.from_ndarray(fr.image, format="gray").reformat(
                format="yuv420p")
            frame.pts = int(k)
            frame.time_base = 1 / rate
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)

    with av.open(str(video_path)) as container:
        vs = container.streams.video[0]
        pts = sorted(p.pts for p in container.demux(vs) if p.pts is not None)
        tb = vs.time_base
    if len(pts) != len(kept):
        raise RuntimeError(f"wrote {len(kept)} frames but the file holds {len(pts)}")
    time_s = np.array([float((p - pts[0]) * tb) for p in pts])

    truth = _truth(renderer, kept, time_s)
    zones = renderer.arena.zones
    zone_index = np.full((len(kept), n_i), -1, np.int16)
    for i in range(n_i):
        for row, (x, y) in enumerate(truth.point("body_centre", i)):
            if np.isfinite(x):
                zone_index[row, i] = renderer.arena.zone_index(x, y)
    extras = {
        "visible_fraction": visible,
        "zone": zone_index,
        "speed_cm_s": np.stack([a.speed_cm_s[kept] for a in renderer.animals], -1),
        "overlap": overlap,
        "nominal_frame": kept,
        "zone_names": np.array(list(zones)),
    }
    truth_path = save_tracks(truth, out_dir / f"{stem}_truth.h5")
    extras_path = out_dir / f"{stem}_extras.npz"
    np.savez_compressed(extras_path, **extras)
    scenario_path = save_scenario(scenario, out_dir / f"{stem}_scenario.json")
    background_path = out_dir / f"{stem}_background.png"
    cv2.imwrite(str(background_path), renderer.background_still)
    (out_dir / f"{stem}_zones.json").write_text(
        json.dumps({k: v.tolist() for k, v in zones.items()}), encoding="utf-8")
    return SynthResult(video_path=video_path, truth_path=truth_path, extras_path=extras_path,
                       scenario_path=scenario_path, background_path=background_path,
                       truth=truth, zones=zones, px_per_cm=renderer.arena.px_per_cm,
                       extras=extras)


def _truth(renderer: SceneRenderer, kept: np.ndarray, time_s: np.ndarray) -> Tracks:
    sc = renderer.scenario
    truth = Tracks.empty(
        time_s, frame=np.arange(len(kept)), individuals=[a.name for a in renderer.animals],
        keypoints=CLASSICAL_KEYPOINTS,
        attrs={"source": "vole.synth", "scenario": sc.name, "px_per_cm": renderer.arena.px_per_cm,
               "nominal_fps": sc.fps, "seed": sc.seed},
    )
    polys: list[list[np.ndarray | None]] = [[None] * len(renderer.animals) for _ in kept]
    for i, a in enumerate(renderer.animals):
        here = a.present[kept]
        rows = np.nonzero(here)[0]
        ks = kept[here]
        b = a.body
        truth.position[rows, i, 0] = b.centre[ks]
        truth.position[rows, i, 1] = b.nose[ks]
        truth.position[rows, i, 2] = b.tail_base[ks]
        truth.confidence[rows, i] = 1.0
        truth.frame_confidence[rows, i] = 1.0
        truth.state[:, i] = FrameState.NOT_FOUND
        truth.state[rows, i] = FrameState.GOOD
        truth.area[rows, i] = b.area[ks]
        truth.orientation[rows, i] = b.orientation[ks]
        truth.length[rows, i] = b.length[ks]
        truth.width[rows, i] = b.width[ks]
        for r, k in zip(rows, ks, strict=True):
            polys[r][i] = b.outline[k]
    truth.outlines = Outlines.from_polygons(polys)
    truth.validate()
    return truth
