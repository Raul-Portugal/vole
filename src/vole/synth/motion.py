"""How a synthetic animal moves: locomotion bouts between pauses, steered from point to point.

The animal walks towards a target it can see in a straight line across the floor, turning at a
limited rate (on the spot when the target is behind it) and slowing down when it is not facing
the target. A bout ends after a random time and is followed by a pause of seconds to tens of
seconds during which only the head moves. In a maze, targets visible from an arm lie along that
arm or in the centre, so the animal travels along arms and through the centre. A step that
would bring the animal too close to the floor's edge is refused, so it never leaves the floor.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .arena import Arena
from .scenario import MouseSpec

TURN_GAIN = 6.0  # 1/s: turn rate per radian of heading error
MAX_TURN = 5.0  # rad/s
MAX_TURN_ACCEL = 40.0  # rad/s^2
MAX_ACCEL_CM = 80.0  # cm/s^2
BEND_PER_TURN = 0.3  # s: trunk bend (rad) per unit turn rate (rad/s)
MAX_BEND = 1.4  # rad
BEND_TAU = 0.2  # s
HEAD_TAU = 0.8  # s
MAX_HEAD_YAW = 0.8  # rad
PAUSE_SIGMA = 0.9  # spread of log pause and bout durations


@dataclass
class Trajectory:
    """One animal's pose on every nominal frame."""

    present: np.ndarray  # (T,) bool
    anchor: np.ndarray  # (T, 2) pixels; NaN while absent
    heading: np.ndarray  # (T,) radians, unwrapped
    bend: np.ndarray  # (T,)
    head_yaw: np.ndarray  # (T,)


def _wrap(a: float) -> float:
    return (a + np.pi) % (2 * np.pi) - np.pi


def _lognormal(rng: np.random.Generator, mean: float) -> float:
    return float(rng.lognormal(np.log(mean) - PAUSE_SIGMA**2 / 2, PAUSE_SIGMA))


class _Walker:
    def __init__(self, spec: MouseSpec, arena: Arena, rng: np.random.Generator) -> None:
        self.spec, self.arena, self.rng = spec, arena, rng
        ppc = arena.px_per_cm
        self.length_px = spec.length_cm * ppc
        room = float(arena.clearance.max())
        self.target_margin = min(0.6 * spec.body_width_cm * ppc, 0.6 * room)
        self.move_margin = max(0.4 * self.target_margin, 1.5)
        ys, xs = np.nonzero(arena.clearance >= self.target_margin)
        if len(xs) == 0:
            raise ValueError("the floor is too narrow for this animal")
        self.cand = np.stack([xs, ys], -1).astype(np.float64)

    def clearance(self, p: np.ndarray) -> float:
        h, w = self.arena.clearance.shape
        x, y = int(round(p[0])), int(round(p[1]))
        if not (0 <= x < w and 0 <= y < h):
            return 0.0
        return float(self.arena.clearance[y, x])

    def random_point(self) -> np.ndarray:
        return self.cand[self.rng.integers(len(self.cand))] + self.rng.uniform(-0.4, 0.4, 2)

    def choose_target(self, p: np.ndarray, heading: float) -> np.ndarray | None:
        """A point in plain view, preferring long hops, the direction already faced and
        (in an open arena) the walls. With ``unstick``, an animal that stands too close to a
        wall for any path to clear it may take a path that keeps at least the room it has now."""
        target = self._choose_target(p, heading, 0.8 * self.target_margin)
        if target is None and self.spec.unstick:
            room = min(self.clearance(p), 0.8 * self.target_margin)
            if room >= self.move_margin:
                target = self._choose_target(p, heading, room)
        return target

    def _choose_target(self, p: np.ndarray, heading: float, room: float) -> np.ndarray | None:
        pts = self.cand[self.rng.integers(len(self.cand), size=40)]
        pts = pts + self.rng.uniform(-0.4, 0.4, pts.shape)
        d = pts - p
        dist = np.hypot(d[:, 0], d[:, 1])
        ok = dist >= 0.5 * self.length_px
        n_samples = np.maximum(dist / 2.0, 2).astype(int)
        for k in np.nonzero(ok)[0]:
            s = np.linspace(0, 1, n_samples[k])[:, None]
            line = np.round(p + s * d[k]).astype(int)
            ok[k] = bool(np.all(
                self.arena.clearance[line[:, 1], line[:, 0]] >= room
            ))
        if not ok.any():
            return None
        facing = np.cos(np.arctan2(d[:, 1], d[:, 0]) - heading)
        wall = np.exp(-self.arena.clearance[pts[:, 1].round().astype(int),
                                            pts[:, 0].round().astype(int)]
                      / (5.0 * self.arena.px_per_cm))
        weight = ok * np.sqrt(dist / self.length_px) * (0.25 + (1 + facing) / 2) * (0.3 + wall)
        return pts[self.rng.choice(len(pts), p=weight / weight.sum())]


def simulate(
    spec: MouseSpec, arena: Arena, times: np.ndarray, appear_s: float, start: np.ndarray,
    rng: np.random.Generator,
) -> Trajectory:
    """Simulate one animal on the nominal frame times; absent before ``appear_s``."""
    return simulate_group([spec], arena, times, appear_s, [start], [rng])[0]


def simulate_group(
    specs: list[MouseSpec], arena: Arena, times: np.ndarray, appear_s: float, starts: list[np.ndarray],
    rngs: list[np.random.Generator],
) -> list[Trajectory]:
    """Simulate several animals together, step by step, so that each can see where the others are.

    An animal with ``follow`` set heads for that animal on a share of its bouts; an animal with
    ``min_separation_lengths`` set does not step closer to another than that (bodies touch but do not
    pile up). Each animal draws from its own random generator in the same order as when simulated
    alone, so an animal without either setting moves exactly as it would alone."""
    n = len(times)
    out = [Trajectory(present=times >= appear_s, anchor=np.full((n, 2), np.nan), heading=np.zeros(n),
                      bend=np.zeros(n), head_yaw=np.zeros(n)) for _ in specs]
    where: list[np.ndarray | None] = [None] * len(specs)
    steppers = [_steps(i, spec, arena, times, appear_s, start, rng, out[i], where)
                for i, (spec, start, rng) in enumerate(zip(specs, starts, rngs, strict=True))]
    for _ in np.nonzero(times >= appear_s)[0]:
        for g in steppers:
            next(g)
    return out


def _steps(me: int, spec: MouseSpec, arena: Arena, times: np.ndarray, appear_s: float, start: np.ndarray,
           rng: np.random.Generator, out: Trajectory, where: list[np.ndarray | None]):
    """One animal's motion, one frame per ``next()``; ``where`` holds every animal's current position."""
    n = len(times)
    walker = _Walker(spec, arena, rng)
    ppc = arena.px_per_cm
    dt = float(times[1] - times[0]) if n > 1 else 1.0
    f = spec.motionless_fraction
    pause_mean = f / (1 - f) * spec.bout_mean_s
    still_dur = spec.long_still_fraction * float(times[-1] + dt)
    still_at = spec.long_still_start_s
    if still_at is None:
        still_at = appear_s + max(0.0, (float(times[-1] + dt) - appear_s - still_dur) / 2)
    still_pending = still_dur > 0

    p = np.asarray(start, np.float64).copy()
    where[me] = p
    heading = float(rng.uniform(-np.pi, np.pi))
    v = omega = bend = head_ou = 0.0
    mode, timer, pending_pause = "pause", float(rng.uniform(0.3, 2.0)), 0.0
    target: np.ndarray | None = None
    chasing = False
    contact_px = spec.contact_lengths * walker.length_px
    keep_apart = (spec.min_separation_lengths or 0.0) * walker.length_px
    cruise = bout_left = 0.0
    pause_bend = 0.0

    def other(j: int | None) -> np.ndarray | None:
        return where[j] if j is not None and j != me and where[j] is not None else None

    for k in np.nonzero(out.present)[0]:
        t = float(times[k])
        out.anchor[k], out.heading[k], out.bend[k] = p, heading, bend
        out.head_yaw[k] = np.clip(head_ou + 0.12 * omega, -MAX_HEAD_YAW, MAX_HEAD_YAW)
        leader = other(spec.follow)

        if still_pending and t >= still_at:
            still_pending = False
            mode, pending_pause = ("stopping", still_dur) if mode != "pause" else (mode, 0.0)
            if mode == "pause":
                timer = still_dur
        omega_want = 0.0
        if mode == "pause":
            v = 0.0
            timer -= dt
            if timer <= 0:
                chasing = (leader is not None and rng.random() < spec.follow_share
                           and np.hypot(*(leader - p)) > 1.5 * contact_px)
                target = leader.copy() if chasing else walker.choose_target(p, heading)
                lo, hi = spec.speed_cm_s
                cruise = float(rng.uniform(lo, hi)) * ppc
                bout_left = _lognormal(rng, spec.bout_mean_s)
                mode = "move" if target is not None else "pause"
                timer = 0.5
        else:
            if mode == "move" and chasing:
                if leader is not None:
                    target = leader.copy()
                if target is None or np.hypot(*(target - p)) < contact_px:
                    chasing, target = False, None  # touching: stop and stay a while
                else:
                    bout_left = max(bout_left, dt)  # a chase lasts until it reaches the other
            if mode == "move":
                bout_left -= dt
                if bout_left <= 0 or target is None:
                    mode, pending_pause = "stopping", (
                        _lognormal(rng, pause_mean) if pause_mean > 0 else 0.0)
            v_want = 0.0
            if mode == "move" and target is not None:
                d = target - p
                dist = float(np.hypot(*d))
                err = _wrap(float(np.arctan2(d[1], d[0])) - heading)
                omega_want = float(np.clip(TURN_GAIN * err, -MAX_TURN, MAX_TURN))
                v_want = cruise * max(np.cos(err), 0.0) ** 2 * min(
                    1.0, dist / walker.length_px + 0.25)
            dv = MAX_ACCEL_CM * ppc * dt
            v = float(np.clip(v_want, v - dv, v + dv))
            if mode == "stopping" and v <= 0:
                v, mode, timer = 0.0, "pause", pending_pause
                pause_bend = float(rng.normal(0, 0.3))
        dw = MAX_TURN_ACCEL * dt
        omega = float(np.clip(omega_want, omega - dw, omega + dw))
        heading += omega * dt
        new_p = p + v * dt * np.array([np.cos(heading), np.sin(heading)])
        crowded = keep_apart > 0 and any(
            q is not None and j != me and np.hypot(*(new_p - q)) < keep_apart
            and np.hypot(*(new_p - q)) < np.hypot(*(p - q)) for j, q in enumerate(where))
        if walker.clearance(new_p) < walker.move_margin or crowded:
            v = 0.0
            if crowded and chasing:
                chasing, target = False, None  # reached the other: stop beside it
            elif not chasing:
                target = walker.choose_target(p, heading) if mode == "move" else None
        else:
            p = new_p
        where[me] = p
        if mode == "move" and not chasing and target is not None and np.hypot(*(target - p)) < max(
            0.15 * walker.length_px, 2.0
        ):
            target = walker.choose_target(p, heading)

        bend_want = (np.clip(BEND_PER_TURN * omega, -MAX_BEND, MAX_BEND)
                     if mode != "pause" else pause_bend)
        bend += (bend_want - bend) * min(1.0, dt / BEND_TAU)
        sigma = 0.25 if mode == "pause" else 0.12
        head_ou += -head_ou * dt / HEAD_TAU + sigma * np.sqrt(2 * dt / HEAD_TAU) * rng.normal()
        yield
