"""Drawn home-cage recordings with exact answers (docs/HOMECAGE.md, step H0).

Four mice in a standard cage seen from straight above through an 850 nm filter: pale bedding, the
cage wall, a side bay holding food behind a mesh window, a water spout, an infrared-transparent shelter,
a bright nest, and mice that sleep together in a heap for long stretches and are busy after lights-off.
Mice may carry bleached marks. A recording is a *series* of files on the room's clock, named like the
Raspberry Pi rig's (``cage01_YYYYMMDD_HHMMSS.mp4``), with short gaps between files; the mice live on
continuously across the gaps.

Independent of :mod:`vole.synth.render` (whose drawn videos are the harness's fixed test set and must not
change); it borrows only its polygon filling and the body shape of :mod:`vole.synth.body`.

The answers written per file: a :class:`vole.tracks.Tracks` with every mouse's body centre, nose, tail base
and outline on every frame (always exact, also inside a heap), and per frame and mouse what it was doing
(:data:`ACTIVITIES`), whether it was in a heap and with how many, in the shelter, at the food window or
the spout, plus the room clock (Zeitgeber time).
"""

from __future__ import annotations

import datetime as dt
import json
import math
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np

from vole.tracks import CLASSICAL_KEYPOINTS, FrameState, Outlines, Tracks, save_tracks

from .body import HALF_WIDTH, U, build_bodies, drag_tail, tail_polygon
from .render import _EDGE_BLUR, _paint, _raster

# what a mouse is doing (per frame, in the answers)
ACTIVITIES = ("absent", "heap", "rest", "walk", "pause", "groom", "eat", "drink", "shelter")
_A = {name: i for i, name in enumerate(ACTIVITIES)}

# bleached marks: (u along the midline from tail base 0 to nose 1, v across -1..1, radius as a share of the
# body width, grey levels added). Large patches that differ in place along the body (docs/HOMECAGE.md
# section 7, idea 4).
MARK_PRESETS: dict[str, tuple[tuple[float, float, float, float], ...]] = {
    "shoulders": ((0.68, 0.0, 0.55, 75.0),),
    "rump": ((0.24, 0.0, 0.55, 75.0),),
    "two_spots": ((0.45, -0.5, 0.3, 75.0), (0.45, 0.5, 0.3, 75.0)),
    "unmarked": (),
}


@dataclass(kw_only=True)
class HomeCageMouse:
    name: str
    marks: str = "unmarked"  # a key of MARK_PRESETS
    length_cm: float = 9.0
    grey: float = 48.0  # black fur under 850 nm light


@dataclass(kw_only=True)
class CageChange:
    """At ``at_s`` (seconds from the series start) the mice are lifted out for ``out_s`` seconds, the
    cage is replaced by a fresh one (new bedding, a fresh nestlet in a corner, the cage set down a few
    pixels from where it was), and the mice are put back. With ``empty_s`` > 0 the fresh cage is filmed
    empty that long before the mice go in (the 30-second empty-cage picture of docs/HOMECAGE.md)."""

    at_s: float
    out_s: float = 60.0
    empty_s: float = 0.0
    shift_px: tuple[float, float] = (4.0, -3.0)


@dataclass(kw_only=True)
class HomeCageSpec:
    """One cage recorded as a series of files."""

    cage: str = "cage01"
    seed: int = 0
    fps: float = 15.0
    px_per_cm: float = 14.0
    floor_cm: tuple[float, float] = (32.0, 18.0)  # inside of the cage floor, long side horizontal
    start: str = "2026-12-01T18:00:00"  # wall clock of the first frame of the first file
    lights_on: str = "07:00"  # ZT0; lights off 12 h later
    file_s: float = 3598.0  # each file's length
    period_s: float = 3600.0  # start to start (the rest is the gap while the camera restarts)
    n_files: int = 1
    # files drawn shorter than file_s (the first short_s seconds only), except those listed in full_files: a day of
    # a cage around one full hour without drawing the whole day
    short_s: float | None = None
    full_files: tuple[int, ...] = ()
    mice: tuple[HomeCageMouse, ...] = field(default_factory=lambda: (
        HomeCageMouse(name="shoulders", marks="shoulders"), HomeCageMouse(name="rump", marks="rump"),
        HomeCageMouse(name="two_spots", marks="two_spots"), HomeCageMouse(name="unmarked", marks="unmarked")))
    cage_changes: tuple[CageChange, ...] = ()
    nest_moves_s: tuple[float, ...] = ()  # the mice carry the nest elsewhere at these times (s from start)
    awake_scale: float = 1.0  # multiplies the chance of being awake (busier or sleepier cages)
    # bleached marks grow out: the share of each mark's brightening lost per day since the series start (0: none)
    mark_fade_per_day: float = 0.0
    noise_sigma: float = 2.0
    quality: int = 4  # MPEG-4 quantiser

    def __post_init__(self) -> None:
        self.mice = tuple(m if isinstance(m, HomeCageMouse) else HomeCageMouse(**m) for m in self.mice)
        self.cage_changes = tuple(c if isinstance(c, CageChange) else CageChange(**c) for c in self.cage_changes)
        self.floor_cm = (float(self.floor_cm[0]), float(self.floor_cm[1]))
        self.nest_moves_s = tuple(float(t) for t in self.nest_moves_s)
        self.full_files = tuple(int(f) for f in self.full_files)
        if not 1 <= len(self.mice) <= 4:
            raise ValueError("a home cage holds one to four mice here")
        if self.file_s > self.period_s:
            raise ValueError("file_s must not exceed period_s")
        for m in self.mice:
            if m.marks not in MARK_PRESETS:
                raise ValueError(f"unknown marks {m.marks!r}; choose from {sorted(MARK_PRESETS)}")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> HomeCageSpec:
        return cls(**d)

    # ------------------------------------------------------------ geometry (pixels)
    @property
    def margin_px(self) -> tuple[int, int, int, int]:
        """Left, top, right (incl. the side bay), bottom margins around the floor."""
        p = self.px_per_cm
        return int(round(2.5 * p)), int(round(2.5 * p)), int(round(9.0 * p)), int(round(2.5 * p))

    @property
    def size(self) -> tuple[int, int]:
        left, top, right, bottom = self.margin_px
        w = left + int(round(self.floor_cm[0] * self.px_per_cm)) + right
        h = top + int(round(self.floor_cm[1] * self.px_per_cm)) + bottom
        return w + (-w) % 8, h + (-h) % 8

    def start_time(self) -> dt.datetime:
        return dt.datetime.fromisoformat(self.start)

    def zt_hours(self, t_s: np.ndarray | float) -> np.ndarray:
        """Zeitgeber time (hours since lights-on, 0-24) of times in seconds from the series start."""
        h, m = (int(x) for x in self.lights_on.split(":"))
        s0 = self.start_time()
        since = (s0.hour - h) * 3600 + (s0.minute - m) * 60 + s0.second
        return ((np.asarray(t_s, float) + since) / 3600.0) % 24.0


class _Layout:
    """Where things are, in pixels, for one cage (shifted after a cage change)."""

    def __init__(self, spec: HomeCageSpec, shift: tuple[float, float] = (0.0, 0.0)) -> None:
        p = spec.px_per_cm
        left, top, _, _ = spec.margin_px
        self.p = p
        self.ox, self.oy = left + shift[0], top + shift[1]
        w, h = spec.floor_cm
        self.floor_cm = (w, h)
        self.floor = self.px(np.array([[0, 0], [w, 0], [w, h], [0, h]], float))
        self.window_cm = ((w, 6.5), (w, 11.5))  # mesh window in the right short wall
        self.feed_cm = (w - 0.25, 9.0)  # where a feeding nose is
        self.spout_cm = (w - 1.5, 14.0)  # tip of the sipper tube
        self.shelter_cm, self.shelter_r_cm = (5.5, 5.0), 4.2
        self.shelter_px = (self.px(np.array(self.shelter_cm)), self.shelter_r_cm * p)

    def px(self, cm: np.ndarray) -> np.ndarray:
        cm = np.asarray(cm, float)
        return np.stack([self.ox + cm[..., 0] * self.p, self.oy + cm[..., 1] * self.p], -1)

    def zones(self, nest_cm: tuple[float, float], nest_r_cm: float) -> dict:
        p = self.p
        w = self.floor_cm[0]
        return {
            "floor": self.floor.tolist(),
            "food_window": self.px(np.array([[w - 1.5, 6.5], [w, 6.5], [w, 11.5], [w - 1.5, 11.5]])).tolist(),
            "spout": self.px(np.array([[w - 2.6, 13.0], [w - 0.6, 13.0], [w - 0.6, 15.0], [w - 2.6, 15.0]])).tolist(),
            "shelter": {"centre": self.shelter_px[0].tolist(), "radius": self.shelter_px[1]},
            "nest": {"centre": self.px(np.array(nest_cm)).tolist(), "radius": nest_r_cm * p},
        }


def _bedding(spec: HomeCageSpec, seed: int, layout: _Layout) -> np.ndarray:
    """Static picture of the cage without mice or nest: bedding, wall, side bay, spout."""
    w, h = spec.size
    rng = np.random.default_rng(seed)
    img = np.full((h, w), 206.0, np.float32)  # white foam board around the cage
    p = layout.p
    # wall band (polycarbonate seen from above) and rim
    rim = layout.px(np.array([[-1.2, -1.2], [layout.floor_cm[0] + 1.2, -1.2],
                              [layout.floor_cm[0] + 1.2, layout.floor_cm[1] + 1.2],
                              [-1.2, layout.floor_cm[1] + 1.2]]))
    cv2.fillPoly(img, [np.round(rim).astype(np.int32)], 150.0, cv2.LINE_AA)
    inner = layout.px(np.array([[-0.5, -0.5], [layout.floor_cm[0] + 0.5, -0.5],
                                [layout.floor_cm[0] + 0.5, layout.floor_cm[1] + 0.5],
                                [-0.5, layout.floor_cm[1] + 0.5]]))
    cv2.fillPoly(img, [np.round(inner).astype(np.int32)], 128.0, cv2.LINE_AA)
    # bedding: pale chips, grainy, uneven
    floor = np.zeros((h, w), np.uint8)
    cv2.fillPoly(floor, [np.round(layout.floor).astype(np.int32)], 1)
    grain = rng.normal(0, 1, (h, w)).astype(np.float32)
    grain = cv2.GaussianBlur(grain, (0, 0), 0.9 * p / 14) * 22
    lumps = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 2.5 * p) * 120
    bed = 186 + grain + lumps
    img = np.where(floor > 0, bed, img).astype(np.float32)
    # side bay: a box outside the right wall, pellets heaped against the mesh
    fw = layout.floor_cm[0]
    bay = layout.px(np.array([[fw + 1.2, 5.5], [fw + 7.5, 5.5], [fw + 7.5, 12.5], [fw + 1.2, 12.5]]))
    cv2.fillPoly(img, [np.round(bay).astype(np.int32)], 175.0, cv2.LINE_AA)
    for _ in range(26):
        c = layout.px(np.array([fw + 1.5 + rng.gamma(1.5, 0.9), rng.uniform(6.2, 11.8)]))
        ax = (int(0.55 * p), int(0.35 * p))
        cv2.ellipse(img, (int(c[0]), int(c[1])), ax, float(rng.uniform(0, 180)), 0, 360, 95.0, -1, cv2.LINE_AA)
    # mesh window in the wall
    a, b = (layout.px(np.array(q)) for q in layout.window_cm)
    for y in np.arange(a[1], b[1], 0.45 * p):
        cv2.line(img, (int(a[0] - 0.5 * p), int(y)), (int(a[0] + 1.2 * p), int(y)), 70.0, 1, cv2.LINE_AA)
    for x in np.arange(a[0] - 0.5 * p, a[0] + 1.2 * p, 0.45 * p):
        cv2.line(img, (int(x), int(a[1])), (int(x), int(b[1])), 70.0, 1, cv2.LINE_AA)
    # water spout: tube through the wall, dark tip on the floor side
    tip = layout.px(np.array(layout.spout_cm))
    wall = layout.px(np.array([fw + 1.2, layout.spout_cm[1]]))
    cv2.line(img, (int(tip[0]), int(tip[1])), (int(wall[0]), int(wall[1])), 90.0, max(2, int(0.3 * p)), cv2.LINE_AA)
    cv2.circle(img, (int(tip[0]), int(tip[1])), max(2, int(0.25 * p)), 55.0, -1, cv2.LINE_AA)
    return img


def _nest_alpha(spec: HomeCageSpec, layout: _Layout, centre_cm: tuple[float, float], r_cm: float,
                seed: int, fresh: bool) -> np.ndarray:
    """Coverage (0-1) of the nest: a fluffy bright mass, or a compact fresh nestlet."""
    w, h = spec.size
    rng = np.random.default_rng(seed)
    a = np.zeros((h, w), np.float32)
    c = layout.px(np.array(centre_cm))
    p = layout.p
    if fresh:
        sq = np.array([[-1.2, -1.2], [1.2, -1.2], [1.2, 1.2], [-1.2, 1.2]]) * p + c
        cv2.fillPoly(a, [np.round(sq).astype(np.int32)], 1.0, cv2.LINE_AA)
        return cv2.GaussianBlur(a, (0, 0), 0.6)
    ang = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    rad = r_cm * p * (1 + 0.18 * np.sin(3 * ang + rng.uniform(0, 6)) + 0.1 * np.sin(5 * ang + rng.uniform(0, 6)))
    poly = c + np.c_[np.cos(ang), np.sin(ang)] * rad[:, None]
    cv2.fillPoly(a, [np.round(poly).astype(np.int32)], 1.0, cv2.LINE_AA)
    a = cv2.GaussianBlur(a, (0, 0), 0.5 * p)
    fluff = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 0.25 * p) * 2.0
    return np.clip(a * (0.75 + 0.25 * np.tanh(fluff)), 0, 1)


# ----------------------------------------------------------------------- behaviour
def awake_chance(zt: float, scale: float = 1.0) -> float:
    """Chance a mouse starts a waking spell at Zeitgeber hour ``zt``: mostly asleep in the light,
    busiest in the first hours after lights-off (ZT12-15), a dip in the middle of the night."""
    if zt < 12:
        p = 0.22
    elif zt < 15:
        p = 0.85
    elif zt < 19:
        p = 0.6
    elif zt < 22:
        p = 0.7
    else:
        p = 0.5
    return float(min(0.97, p * scale))


@dataclass
class _MouseState:
    p: np.ndarray  # body centre, cm
    heading: float
    awake: bool = True
    spell_end: float = 0.0
    act: str = "pause"
    act_end: float = 0.0
    target: np.ndarray | None = None
    then: str = "pause"  # what to do on arrival
    speed: float = 0.0
    yaw: float = 0.0
    bend: float = 0.0
    slot: int = -1
    heap_since: float = math.inf


class _Simulator:
    """Moves the mice through time; asked for one file's frames at a time (state carries over)."""

    def __init__(self, spec: HomeCageSpec) -> None:
        self.spec = spec
        self.rng = np.random.default_rng(spec.seed + 1)
        self.layout = _Layout(spec)
        self.n = len(spec.mice)
        self.len_cm = np.array([m.length_cm for m in spec.mice])
        w, h = spec.floor_cm
        self.nest_cm = (6.5, 13.5)
        self.nest_r = 3.4
        self.heap_turn = float(self.rng.uniform(0, 2 * np.pi))
        self.fresh_nest = False
        self.state = []
        for _ in range(self.n):
            self.state.append(_MouseState(p=np.array([self.rng.uniform(4, w - 4), self.rng.uniform(4, h - 4)]),
                                          heading=float(self.rng.uniform(-np.pi, np.pi))))
        self.present = np.ones(self.n, bool)
        self.out_until = -math.inf
        self.forced_awake_until = -math.inf
        self.change_i = 0
        self.move_i = 0
        self.shift = (0.0, 0.0)
        self.events: list[dict] = []
        self.version = 0  # bumps when the static scene changes (cage change, nest moved)
        self.scenes: dict[int, dict] = {}
        self._remember()

    def _remember(self) -> None:
        self.scenes[self.version] = {"shift": self.shift, "nest_cm": self.nest_cm, "nest_r": self.nest_r,
                                     "fresh": self.fresh_nest, "bedding": self.change_i,
                                     "zones": self.layout.zones(self.nest_cm, self.nest_r)}

    # -- decisions
    def _zt(self, t: float) -> float:
        return float(self.spec.zt_hours(t))

    def _new_spell(self, s: _MouseState, t: float) -> None:
        zt = self._zt(t)
        asleep_now = sum(1 for o in self.state if not o.awake)
        p = awake_chance(zt, self.spec.awake_scale)
        if asleep_now >= 2:
            p *= 0.75  # sleeping cage-mates draw the others in
        if t < self.forced_awake_until:
            p = 1.0
        s.awake = bool(self.rng.random() < p)
        dark = 12 <= zt
        mean = (6.0 if dark else 3.0) if s.awake else (8.0 if dark else 28.0)
        s.spell_end = t + 60.0 * float(self.rng.gamma(2.0, mean / 2.0))
        s.act_end = t  # choose an activity now
        if s.awake:
            s.slot = -1
            s.heap_since = math.inf

    def _free_slot(self) -> int:
        used = {o.slot for o in self.state if o.slot >= 0}
        for k in range(4):
            if k not in used:
                return k
        return 0

    def _slot_pose(self, k: int, i: int) -> tuple[np.ndarray, float]:
        # mice lie side by side, partly on each other, roughly the same way round, never in a neat ring
        rot = self.heap_turn
        local = np.array([(-0.16, -0.2), (0.16, 0.2), (-0.05, 0.42), (0.1, -0.4)][k]) * self.len_cm[i]
        c = np.array(self.nest_cm) + np.array([local[0] * np.cos(rot) - local[1] * np.sin(rot),
                                               local[0] * np.sin(rot) + local[1] * np.cos(rot)])
        head = rot + (0.0, np.pi, 0.5, np.pi - 0.6)[k]
        return self._clamp(c, i), float(head)

    def _clamp(self, c: np.ndarray, i: int) -> np.ndarray:
        w, h = self.spec.floor_cm
        m = 0.3 * self.len_cm[i]
        return np.array([np.clip(c[0], m, w - m), np.clip(c[1], m, h - m)])

    def _choose(self, i: int, t: float) -> None:
        s = self.state[i]
        rng = self.rng
        L = self.len_cm[i]
        w, h = self.spec.floor_cm
        if not s.awake:
            if s.slot < 0:
                if all(o.slot < 0 for o in self.state):
                    self.heap_turn = float(self.rng.uniform(0, 2 * np.pi))
                s.slot = self._free_slot()
            goal, _ = self._slot_pose(s.slot, i)
            if np.hypot(*(goal - s.p)) > 0.3:
                s.act, s.target, s.then = "walk", goal, "heap"
                s.act_end = t + 120
            else:
                s.act, s.act_end = "heap", s.spell_end
                if s.heap_since == math.inf:
                    s.heap_since = t
            return
        r = rng.random()
        lay = self.layout
        if r < 0.32:
            s.act, s.target, s.then = "walk", np.array([rng.uniform(0.3 * L, w - 0.3 * L), rng.uniform(0.3 * L, h - 0.3 * L)]), "pause"
        elif r < 0.47:
            nose = np.array(lay.feed_cm) + np.array([0, rng.uniform(-1.5, 1.5)])
            s.act, s.target, s.then = "walk", nose - np.array([0.45 * L, 0]), "eat"
        elif r < 0.56:
            s.act, s.target, s.then = "walk", np.array(lay.spout_cm) - np.array([0.5 * L, -0.3]), "drink"
        elif r < 0.66:
            s.act, s.act_end = "groom", t + float(rng.uniform(4, 30))
            return
        elif r < 0.74:
            s.act, s.act_end = "rest", t + float(rng.gamma(2.0, 30.0))
            return
        elif r < 0.84:
            j = int(rng.integers(self.n))
            if j != i and self.state[j].awake:
                s.act, s.target, s.then = "walk", self.state[j].p.copy(), "pause"
            else:
                s.act, s.act_end = "pause", t + float(rng.uniform(1, 6))
                return
        else:
            ang = rng.uniform(0, 2 * np.pi)
            c = np.array(lay.shelter_cm) + rng.uniform(0, 1.5) * np.array([np.cos(ang), np.sin(ang)])
            s.act, s.target, s.then = "walk", c, "shelter"
        s.target = self._clamp(s.target, i)
        s.act_end = t + 60

    def _arrive(self, i: int, t: float) -> None:
        s = self.state[i]
        rng = self.rng
        nxt = s.then
        s.target = None
        if nxt == "heap":
            s.act, s.act_end = "heap", s.spell_end
            s.heap_since = t
        elif nxt == "eat":
            s.act, s.act_end = "eat", t + float(rng.gamma(2.0, 15.0))
            s.heading = 0.0
        elif nxt == "drink":
            s.act, s.act_end = "drink", t + float(rng.gamma(2.0, 5.0))
            s.heading = 0.0
        elif nxt == "shelter":
            s.act, s.act_end = "shelter", t + float(rng.gamma(2.0, 20.0))
        else:
            s.act, s.act_end = "pause", t + float(rng.gamma(1.5, 2.0))

    # -- events
    def _events(self, t: float) -> None:
        spec = self.spec
        while self.change_i < len(spec.cage_changes) and t >= spec.cage_changes[self.change_i].at_s:
            c = spec.cage_changes[self.change_i]
            self.change_i += 1
            self.present[:] = False
            self.out_until = t + c.out_s
            self.empty_until = t + c.out_s - c.empty_s
            self.shift = (self.shift[0] + c.shift_px[0], self.shift[1] + c.shift_px[1])
            self.layout = _Layout(spec, self.shift)
            corner = [(4.0, 14.0), (28.0, 4.0), (27.0, 14.5), (5.0, 4.0)][self.change_i % 4]
            self.nest_cm, self.fresh_nest = corner, True
            self.version += 1
            self._remember()
            self.events.append({"kind": "cage_change", "t_s": c.at_s, "mice_back_s": c.at_s + c.out_s,
                                "empty_cage_s": [c.at_s + c.out_s - c.empty_s, c.at_s + c.out_s] if c.empty_s else None})
        while self.move_i < len(spec.nest_moves_s) and t >= spec.nest_moves_s[self.move_i]:
            self.move_i += 1
            w, h = spec.floor_cm
            options = [(6.5, 13.5), (26.0, 4.5), (25.5, 13.5), (16.0, 4.0)]
            self.nest_cm = options[self.move_i % len(options)]
            self.fresh_nest = False
            self.version += 1
            self._remember()
            self.events.append({"kind": "nest_moved", "t_s": t})
        if not self.present.any() and t >= self.out_until:
            self.present[:] = True
            w, h = spec.floor_cm
            for k, s in enumerate(self.state):
                s.p = np.array([w / 2 - 3 + 2 * k, h / 2 + (-1) ** k])
                s.awake, s.slot, s.heap_since = True, -1, math.inf
                s.spell_end = t + 1800  # busy after a cage change
                s.act_end = t
            self.forced_awake_until = t + 1800
            self.fresh_nest = False  # the mice start building straight away
            self.version += 1
            self._remember()

    # -- motion
    def step(self, t: float, dt_s: float) -> None:
        self._events(t)
        if not self.present.any():
            return
        rng = self.rng
        for i, s in enumerate(self.state):
            if t >= s.spell_end:
                self._new_spell(s, t)
            if s.act != "walk" and t >= s.act_end:
                self._choose(i, t)
            L = self.len_cm[i]
            if s.act == "walk":
                d = s.target - s.p
                dist = float(np.hypot(*d))
                if dist < 0.25 or t >= s.act_end:
                    self._arrive(i, t)
                else:
                    want = math.atan2(d[1], d[0])
                    turn = (want - s.heading + np.pi) % (2 * np.pi) - np.pi
                    max_turn = 5.0 * dt_s
                    dturn = float(np.clip(turn, -max_turn, max_turn))
                    s.heading += dturn
                    vmax = 14.0 if s.then != "heap" else 8.0
                    v_goal = min(vmax, 2.0 + 1.5 * dist) * (0.35 if abs(turn) > 1.2 else 1.0)
                    s.speed += np.clip(v_goal - s.speed, -60 * dt_s, 40 * dt_s)
                    step = s.speed * dt_s * np.array([math.cos(s.heading), math.sin(s.heading)])
                    # keep apart from awake cage-mates unless heading for the heap
                    for j, o in enumerate(self.state):
                        if j == i or o.act == "heap":
                            continue
                        dd = (s.p + step) - o.p
                        r = float(np.hypot(*dd))
                        lim = 0.42 * (L + self.len_cm[j]) / 2
                        if r < lim and s.then != "heap":
                            step = step * 0.2 + dd / max(r, 1e-6) * (lim - r) * 0.3
                    s.p = self._clamp(s.p + step, i)
                    s.bend = 0.85 * s.bend + 0.15 * float(np.clip(dturn / max(dt_s, 1e-6) * 0.18, -1.2, 1.2))
                    s.yaw *= 0.9
            else:
                s.speed = 0.0
                if s.act == "heap":
                    goal, head = self._slot_pose(s.slot if s.slot >= 0 else 0, i)
                    s.p = s.p + 0.05 * (goal - s.p)
                    s.heading += 0.05 * (((head - s.heading + np.pi) % (2 * np.pi)) - np.pi)
                    s.bend += 0.05 * (1.3 - s.bend)
                    s.yaw *= 0.95
                elif s.act == "groom":
                    s.yaw = 0.6 * math.sin(2 * np.pi * 1.5 * t + i)
                    s.bend += 0.1 * (0.8 - s.bend)
                elif s.act in ("pause", "shelter"):
                    s.yaw += float(rng.normal(0, 0.08)) - 0.05 * s.yaw
                    s.bend *= 0.95
                elif s.act in ("eat", "drink"):
                    s.yaw = 0.15 * math.sin(2 * np.pi * 0.7 * t + i)
                else:  # rest
                    s.bend += 0.02 * (0.6 - s.bend)
                    s.yaw *= 0.97

    def activity(self, i: int) -> str:
        if not self.present[i]:
            return "absent"
        return self.state[i].act if self.state[i].act != "walk" else "walk"


# ----------------------------------------------------------------------- one file
def _draw_mouse(img: np.ndarray, outline: np.ndarray, midline: np.ndarray, tail: np.ndarray, grey: float,
                width_px: float, marks) -> None:
    ta, tx, ty = _raster([tail_polygon(tail, 0.17 * width_px, 0.05 * width_px)], 2, _EDGE_BLUR)
    _paint(img, ta, tx, ty, grey + 12)
    ba, bx, by = _raster([outline], 2, _EDGE_BLUR)
    _paint(img, ba, bx, by, grey)
    n = len(midline) - 1
    for u, v, radius, add in marks:
        x = float(np.clip(u, 0, 1)) * n
        i0 = min(int(x), n - 1)
        p = midline[i0] + (x - i0) * (midline[i0 + 1] - midline[i0])
        d = midline[i0 + 1] - midline[i0]
        d = d / max(float(np.hypot(*d)), 1e-9)
        half = float(np.interp(u, U, HALF_WIDTH)) * width_px / 2
        c = p + np.array([-d[1], d[0]]) * v * half
        r = max(radius * width_px, 1.0)
        ang = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        alpha, x0, y0 = _raster([c + r * np.c_[np.cos(ang), np.sin(ang)]], int(r) + 2, 0.35 * r)
        h, w = alpha.shape
        sub = np.zeros_like(alpha)
        ys0, xs0 = max(y0 - by, 0), max(x0 - bx, 0)
        ys1, xs1 = min(y0 - by + h, ba.shape[0]), min(x0 - bx + w, ba.shape[1])
        if ys0 < ys1 and xs0 < xs1:
            sub[ys0 - (y0 - by):ys1 - (y0 - by), xs0 - (x0 - bx):xs1 - (x0 - bx)] = ba[ys0:ys1, xs0:xs1]
        _paint(img, alpha * sub, x0, y0, grey + add)


@dataclass
class HomeCageFile:
    video_path: Path
    truth_path: Path
    extras_path: Path
    start: str  # wall clock of its first frame
    t0_s: float  # its first frame, seconds from the series start


def render_homecage(spec: HomeCageSpec, out_dir: str | Path, files: list[int] | None = None) -> dict:
    """Render the series (or the listed file indices; earlier files are still simulated, not drawn) to
    ``out_dir`` and return the series description that is also written as ``<cage>_series.json``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sim = _Simulator(spec)
    w, h = spec.size
    dt_s = 1.0 / spec.fps
    rate = Fraction(spec.fps).limit_denominator(100000)
    yy, xx = np.mgrid[0:h, 0:w]
    vignette = (1.0 - 0.10 * (((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)).astype(np.float32)
    noise_rng = np.random.default_rng(spec.seed + 7)
    noise_bank = [noise_rng.normal(0, spec.noise_sigma, (h + 16, w + 16)).astype(np.float32) for _ in range(3)]
    wanted = set(range(spec.n_files)) if files is None else set(files)
    t = 0.0
    written: list[dict] = []
    static_version = -1
    static = shelter_a = None
    for f in range(spec.n_files):
        f0 = f * spec.period_s
        draw = f in wanted
        if not draw:  # a file not drawn: the mice live on, in coarser steps
            f0 = f0 + spec.file_s
        coarse = max(dt_s, 0.5)
        while t < f0 - 1e-9:  # the gap: simulate only
            step = min(coarse, f0 - t) if f0 - t > dt_s else dt_s
            sim.step(t, step)
            t += step
        if not draw:
            continue
        t = float(f * spec.period_s)
        length = spec.file_s if spec.short_s is None or f in spec.full_files else min(spec.short_s, spec.file_s)
        fade = max(0.0, 1.0 - spec.mark_fade_per_day * f * spec.period_s / 86400.0)
        marks = {k: tuple((u, v, r, add * fade) for u, v, r, add in pre) for k, pre in MARK_PRESETS.items()}
        n_frames = int(round(length * spec.fps))
        start = spec.start_time() + dt.timedelta(seconds=t)
        name = f"{spec.cage}_{start.strftime('%Y%m%d_%H%M%S')}"
        rows_p = np.zeros((n_frames, sim.n, 2))
        rows_h = np.zeros((n_frames, sim.n))
        rows_b = np.zeros((n_frames, sim.n))
        rows_y = np.zeros((n_frames, sim.n))
        act = np.zeros((n_frames, sim.n), np.int8)
        present = np.zeros((n_frames, sim.n), bool)
        version = np.zeros(n_frames, np.int32)
        times = np.zeros(n_frames)
        for k in range(n_frames):
            sim.step(t, dt_s)
            times[k] = t
            version[k] = sim.version
            for i, s in enumerate(sim.state):
                breath = 0.04 * math.sin(2 * np.pi * 2.5 * t + i) if s.act == "heap" else 0.0
                rows_p[k, i] = s.p + breath
                rows_h[k, i], rows_b[k, i], rows_y[k, i] = s.heading, s.bend, s.yaw
                act[k, i] = _A[sim.activity(i)]
                present[k, i] = sim.present[i]
            t += dt_s
        shift = np.array([sim.scenes[int(v)]["shift"] for v in version], float)
        base = _Layout(spec)
        bodies = []
        for i, m in enumerate(spec.mice):
            L = m.length_cm * spec.px_per_cm
            anchor = base.px(rows_p[:, i]) + shift
            b = build_bodies(anchor, rows_h[:, i], rows_b[:, i], rows_y[:, i], L, L / 3.0)
            back = b.midline[:, 0] - b.midline[:, 1]
            back /= np.maximum(np.hypot(back[:, 0], back[:, 1]), 1e-9)[:, None]
            tails = drag_tail(b.tail_base, back, 0.9 * L)
            bodies.append((b, tails, L / 3.0))
        in_heap, heap_size = _heaps(bodies, act)
        in_shelter = np.zeros((n_frames, sim.n), bool)
        for i in range(sim.n):
            c, r = base.shelter_px
            in_shelter[:, i] = np.hypot(*(bodies[i][0].centre - (c + shift)).T) < r - 0.2 * bodies[i][2]
        if draw:
            video_path = out_dir / f"{name}.mp4"
            with av.open(str(video_path), "w") as container:
                stream = container.add_stream("mpeg4", rate=rate)
                stream.width, stream.height = w, h
                stream.pix_fmt = "yuv420p"
                stream.time_base = 1 / rate
                cc = stream.codec_context
                cc.time_base = 1 / rate
                cc.max_b_frames = 0
                cc.qmin = cc.qmax = spec.quality
                for k in range(n_frames):
                    if version[k] != static_version:
                        static_version = int(version[k])
                        sc = sim.scenes[static_version]
                        z = sc["zones"]
                        lay = _Layout(spec, sc["shift"])
                        bed = _bedding(spec, spec.seed * 1000 + sc["bedding"], lay)
                        nest = _nest_alpha(spec, lay, sc["nest_cm"], sc["nest_r"], spec.seed + static_version,
                                           sc["fresh"])
                        static = bed * (1 - nest) + 234.0 * nest
                        shelter_a = np.zeros((h, w), np.float32)
                        c, r = z["shelter"]["centre"], z["shelter"]["radius"]
                        cv2.circle(shelter_a, (int(c[0]), int(c[1])), int(r), 1.0, -1, cv2.LINE_AA)
                        shelter_a = cv2.GaussianBlur(shelter_a, (0, 0), 1.0)
                        static = static * (1 - 0.3 * shelter_a) + 0.3 * shelter_a * 140.0
                        cv2.circle(static, (int(c[0]), int(c[1])), int(r), 105.0, max(2, int(0.25 * spec.px_per_cm)),
                                   cv2.LINE_AA)
                    img = static.copy()
                    for i, m in enumerate(spec.mice):
                        if not present[k, i]:
                            continue
                        b, tails, wid = bodies[i]
                        _draw_mouse(img, b.outline[k], b.midline[k], tails[k], m.grey, wid, marks[m.marks])
                    # the shelter's plastic dims what lies under it (drawn after the mice)
                    img = img * (1 - 0.3 * shelter_a) + 0.3 * shelter_a * 140.0
                    img *= vignette
                    nb = noise_bank[k % 3]
                    ox, oy = (k * 7) % 16, (k * 3) % 16
                    img += nb[oy:oy + h, ox:ox + w]
                    np.clip(img, 0, 255, out=img)
                    frame = av.VideoFrame.from_ndarray((img + 0.5).astype(np.uint8), format="gray").reformat(
                        format="yuv420p")
                    frame.pts = k
                    frame.time_base = 1 / rate
                    for packet in stream.encode(frame):
                        container.mux(packet)
                for packet in stream.encode():
                    container.mux(packet)
            truth = _truth(spec, bodies, present, times - times[0])
            truth.attrs.update({"source": "vole.synth.homecage", "cage": spec.cage, "file": name,
                                "start": start.isoformat(), "series_t0_s": float(times[0])})
            truth_path = save_tracks(truth, out_dir / f"{name}_truth.h5")
            extras_path = out_dir / f"{name}_extras.npz"
            np.savez_compressed(extras_path, activity=act, in_heap=in_heap, heap_size=heap_size,
                                in_shelter=in_shelter, present=present, zt_h=spec.zt_hours(times),
                                series_t_s=times, scene_version=version, activities=np.array(ACTIVITIES))
            written.append({"file": f"{name}.mp4", "index": f, "truth": truth_path.name, "extras": extras_path.name,
                            "start": start.isoformat(), "t0_s": float(times[0]),
                            "zones": {str(v): sim.scenes[int(v)]["zones"] for v in sorted(set(version.tolist()))}})
    series = {"spec": spec.to_dict(), "size": list(spec.size), "files": written, "events": sim.events,
              "activities": list(ACTIVITIES)}
    (out_dir / f"{spec.cage}_series.json").write_text(json.dumps(series, indent=1), encoding="utf-8")
    return series


def _heaps(bodies, act: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per frame and mouse: the heap it lies in (-1 none) and that heap's size. Mice lying still in the
    heap state whose body centres are within 0.7 body lengths are joined (chains count)."""
    n_t, n = act.shape
    in_heap = np.full((n_t, n), -1, np.int8)
    size = np.zeros((n_t, n), np.int8)
    cen = np.stack([b[0].centre for b in bodies], 1)  # (T, n, 2)
    L = np.array([b[2] * 3.0 for b in bodies])
    still = act == _A["heap"]
    for k in range(n_t):
        idx = np.nonzero(still[k])[0]
        if len(idx) < 2:
            continue
        parent = {i: i for i in idx}

        def find(a: int, parent: dict = parent) -> int:
            while parent[a] != a:
                a = parent[a]
            return a
        for a_ in idx:
            for b_ in idx:
                if a_ < b_ and np.hypot(*(cen[k, a_] - cen[k, b_])) < 0.7 * (L[a_] + L[b_]) / 2:
                    parent[find(b_)] = find(a_)
        groups: dict[int, list[int]] = {}
        for i in idx:
            groups.setdefault(find(i), []).append(i)
        g_id = 0
        for members in groups.values():
            if len(members) < 2:
                continue
            for i in members:
                in_heap[k, i], size[k, i] = g_id, len(members)
            g_id += 1
    return in_heap, size


def _truth(spec: HomeCageSpec, bodies, present: np.ndarray, time_s: np.ndarray) -> Tracks:
    n_t, n = present.shape
    tr = Tracks.empty(time_s, frame=np.arange(n_t), individuals=[m.name for m in spec.mice],
                      keypoints=CLASSICAL_KEYPOINTS,
                      attrs={"px_per_cm": spec.px_per_cm, "nominal_fps": spec.fps, "seed": spec.seed})
    polys: list[list[np.ndarray | None]] = [[None] * n for _ in range(n_t)]
    for i in range(n):
        b = bodies[i][0]
        rows = np.nonzero(present[:, i])[0]
        tr.position[rows, i, 0] = b.centre[rows]
        tr.position[rows, i, 1] = b.nose[rows]
        tr.position[rows, i, 2] = b.tail_base[rows]
        tr.confidence[rows, i] = 1.0
        tr.frame_confidence[rows, i] = 1.0
        tr.state[:, i] = FrameState.NOT_FOUND
        tr.state[rows, i] = FrameState.GOOD
        tr.area[rows, i] = b.area[rows]
        tr.orientation[rows, i] = b.orientation[rows]
        tr.length[rows, i] = b.length[rows]
        tr.width[rows, i] = b.width[rows]
        for r in rows:
            polys[r][i] = b.outline[r]
    tr.outlines = Outlines.from_polygons(polys)
    tr.validate()
    return tr
