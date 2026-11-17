"""Turn an :class:`ArenaSpec` into pixels: background picture, floor, zones and walls."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .scenario import ArenaSpec


@dataclass
class Arena:
    """An arena ready for drawing and for moving animals around in it."""

    background: np.ndarray  # (H, W) float32 grey levels, the empty arena under even light
    floor: list[np.ndarray]  # polygons (n, 2) float64 pixels; the floor is their union
    zones: dict[str, np.ndarray]  # name -> polygon (n, 2) float64 pixels
    walls: list[tuple[np.ndarray, np.ndarray]]  # inner wall edges as (start, end) points
    px_per_cm: float
    floor_mask: np.ndarray  # (H, W) uint8, 1 on the floor
    clearance: np.ndarray  # (H, W) float32, distance in pixels to the edge of the floor

    def on_floor(self, x: float, y: float) -> bool:
        """True if the point lies inside (or on the edge of) any floor polygon."""
        pt = (float(x), float(y))
        return any(
            cv2.pointPolygonTest(p.astype(np.float32), pt, False) >= 0 for p in self.floor
        )

    def zone_index(self, x: float, y: float) -> int:
        """Index into ``list(zones)`` of the first zone holding the point, or -1."""
        pt = (float(x), float(y))
        for k, poly in enumerate(self.zones.values()):
            if cv2.pointPolygonTest(poly.astype(np.float32), pt, False) >= 0:
                return k
        return -1


def _rect(start: np.ndarray, direction: np.ndarray, length: float, width: float) -> np.ndarray:
    """Rectangle whose short side is centred on ``start`` and which extends along
    ``direction`` (a unit vector) for ``length``."""
    n = np.array([-direction[1], direction[0]]) * width / 2
    end = start + direction * length
    return np.array([start + n, end + n, end - n, start - n])


def _fill(img: np.ndarray, polys: list[np.ndarray], value: float) -> None:
    for p in polys:  # one call each: a single call would cut out the overlaps
        cv2.fillPoly(img, [np.round(p * 16).astype(np.int32)], float(value),
                     lineType=cv2.LINE_AA, shift=4)


def _texture(rng: np.random.Generator, h: int, w: int, amplitude: float) -> np.ndarray:
    """Soft blotches plus fine grain, so the floor is not perfectly flat."""
    coarse = rng.standard_normal((h // 16 + 2, w // 16 + 2)).astype(np.float32)
    coarse = cv2.resize(coarse, (w, h), interpolation=cv2.INTER_CUBIC)
    fine = cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), 0.8)
    return amplitude * coarse + 0.5 * amplitude * fine


def _wall_band(p0: np.ndarray, p1: np.ndarray, outward: np.ndarray, t: float) -> np.ndarray:
    """Quad covering a wall of apparent thickness ``t`` beyond the edge p0-p1."""
    d = (p1 - p0) / np.linalg.norm(p1 - p0)
    a, b = p0 - d * t, p1 + d * t
    return np.array([a, b, b + outward * t, a + outward * t])


def _outward(p0: np.ndarray, p1: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Unit normal of the edge p0-p1 pointing away from the floor."""
    d = (p1 - p0) / np.linalg.norm(p1 - p0)
    n = np.array([-d[1], d[0]])
    probe = (p0 + p1) / 2 + 2.0 * n
    h, w = mask.shape
    x, y = int(round(probe[0])), int(round(probe[1]))
    inside = 0 <= x < w and 0 <= y < h and mask[y, x] > 0
    return -n if inside else n


def _layout(spec: ArenaSpec) -> tuple[list, list, dict, list, dict]:
    """Preset geometry in pixels around the origin.

    Returns floor polygons, their grey levels, zones, wall edges and the surround/wall greys.
    """
    s = spec.px_per_cm
    if spec.kind == "open_field":
        h = spec.size_cm * s / 2
        c = h * spec.centre_fraction
        outer = np.array([[-h, -h], [h, -h], [h, h], [-h, h]])
        inner = np.array([[-c, -c], [c, -c], [c, c], [-c, c]])
        periphery = _keyhole(outer, inner)
        walls = [(outer[i], outer[(i + 1) % 4]) for i in range(4)]
        return [outer], [195.0], {"centre": inner, "periphery": periphery}, walls, {
            "surround": 55.0, "wall": 140.0}

    if spec.kind == "zero_maze":
        return _zero_maze_layout(spec)
    if spec.kind == "water_maze":
        return _water_maze_layout(spec)
    if spec.kind == "barnes_maze":
        return _barnes_layout(spec)
    if spec.kind == "place_preference":
        a, b = spec.size_cm * s / 2, spec.arm_width_cm * s / 2
        c1, c2 = -a + 0.4 * 2 * a, -a + 0.6 * 2 * a
        parts = {"left": np.array([[-a, -b], [c1, -b], [c1, b], [-a, b]]),
                 "centre": np.array([[c1, -b], [c2, -b], [c2, b], [c1, b]]),
                 "right": np.array([[c2, -b], [a, -b], [a, b], [c2, b]])}
        outer = np.array([[-a, -b], [a, -b], [a, b], [-a, b]])
        walls = [(outer[i], outer[(i + 1) % 4]) for i in range(4)]
        return list(parts.values()), [210.0, 160.0, 120.0], dict(parts), walls, {"surround": 50.0, "wall": 85.0}
    if spec.kind == "light_dark":
        a, b = spec.size_cm * s / 2, spec.arm_width_cm * s / 2
        cut = a - 2 * a / 3  # the dark compartment is the right third
        light = np.array([[-a, -b], [cut, -b], [cut, b], [-a, b]])
        dark = np.array([[cut, -b], [a, -b], [a, b], [cut, b]])
        outer = np.array([[-a, -b], [a, -b], [a, b], [-a, b]])
        walls = [(outer[i], outer[(i + 1) % 4]) for i in range(4)]
        return [light, dark], [205.0, 70.0], {"light": light, "dark": dark}, walls, {
            "surround": 50.0, "wall": 120.0}

    w, length = spec.arm_width_cm * s, spec.arm_length_cm * s
    if spec.kind == "plus_maze":
        hw = w / 2
        centre = np.array([[-hw, -hw], [hw, -hw], [hw, hw], [-hw, hw]])
        arms = {
            "open_north": _rect(np.array([0.0, -hw]), np.array([0.0, -1.0]), length, w),
            "open_south": _rect(np.array([0.0, hw]), np.array([0.0, 1.0]), length, w),
            "closed_east": _rect(np.array([hw, 0.0]), np.array([1.0, 0.0]), length, w),
            "closed_west": _rect(np.array([-hw, 0.0]), np.array([-1.0, 0.0]), length, w),
        }
        walls = []
        for name in ("closed_east", "closed_west"):
            r = arms[name]  # corners: start+n, end+n, end-n, start-n
            walls += [(r[0], r[1]), (r[1], r[2]), (r[2], r[3])]
        greys = [205.0, 205.0, 140.0, 140.0, 205.0]
        zones = dict(arms)
        zones["centre"] = centre
        return list(arms.values()) + [centre], greys, zones, walls, {
            "surround": 45.0, "wall": 105.0}

    if spec.kind == "t_maze":
        hw = w / 2
        centre = np.array([[-hw, -hw], [hw, -hw], [hw, hw], [-hw, hw]])
        arms = {"arm_l": _rect(np.array([-hw, 0.0]), np.array([-1.0, 0.0]), length, w),
                "arm_r": _rect(np.array([hw, 0.0]), np.array([1.0, 0.0]), length, w),
                "start": _rect(np.array([0.0, hw]), np.array([0.0, 1.0]), length, w)}
        walls = [(centre[0], centre[1])]  # the junction's far side, opposite the start arm
        for r in arms.values():  # corners: start+n, end+n, end-n, start-n
            walls += [(r[0], r[1]), (r[1], r[2]), (r[2], r[3])]
        zones = dict(arms)
        zones["centre"] = centre
        return list(arms.values()) + [centre], [180.0] * 4, zones, walls, {"surround": 45.0, "wall": 105.0}

    # y maze: equilateral centre triangle of side w, one arm on each side
    r_c = w / np.sqrt(3)
    vert = np.array([[r_c * np.cos(a), r_c * np.sin(a)] for a in np.radians([-30, 90, 210])])
    zones = {}
    walls = []
    for name, ang, (i, j) in (("arm_a", -90, (2, 0)), ("arm_b", 30, (0, 1)),
                              ("arm_c", 150, (1, 2))):
        d = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))])
        r = _rect((vert[i] + vert[j]) / 2, d, length, w)
        zones[name] = r
        walls += [(r[0], r[1]), (r[1], r[2]), (r[2], r[3])]
    zones["centre"] = vert
    return list(zones.values()), [175.0] * 4, zones, walls, {"surround": 50.0, "wall": 95.0}


def _zero_maze_layout(spec: ArenaSpec) -> tuple[list, list, dict, list, dict]:
    """A ring in four quarters centred on the right, bottom, left and top (open, closed, open,
    closed); the closed quarters have walls along both edges."""
    s = spec.px_per_cm
    r_out = spec.size_cm * s / 2
    r_in = r_out - spec.arm_width_cm * s
    names = ("open_1", "closed_1", "open_2", "closed_2")
    zones: dict[str, np.ndarray] = {}
    walls: list[tuple[np.ndarray, np.ndarray]] = []
    for q, name in enumerate(names):
        a = np.radians(np.linspace(90.0 * q - 45.0, 90.0 * q + 45.0, 25))
        outer = np.stack([np.cos(a), np.sin(a)], axis=1) * r_out
        inner = (np.stack([np.cos(a), np.sin(a)], axis=1) * r_in)[::-1]
        zones[name] = np.vstack([outer, inner])
        if name.startswith("closed"):
            walls += [(outer[i], outer[i + 1]) for i in range(len(outer) - 1)]
            walls += [(inner[i], inner[i + 1]) for i in range(len(inner) - 1)]
    greys = [200.0, 150.0, 200.0, 150.0]
    return list(zones.values()), greys, zones, walls, {"surround": 45.0, "wall": 100.0}


def _water_maze_layout(spec: ArenaSpec) -> tuple[list, list, dict, list, dict]:
    """A round pool; zones are the four quadrants with the target on the right."""
    from vole.arena import water_maze

    r = spec.size_cm * spec.px_per_cm / 2
    pool = water_maze((0.0, 0.0), r, (r / 2, 0.0), spec.size_cm)
    a = np.linspace(0.0, 2.0 * np.pi, 144, endpoint=False)
    rim = np.stack([np.cos(a), np.sin(a)], axis=1) * r
    walls = [(rim[i], rim[(i + 1) % len(rim)]) for i in range(len(rim))]
    return [rim], [205.0], dict(pool.zones), walls, {"surround": 60.0, "wall": 125.0}


BARNES_HOLES = 40
BARNES_HOLE_CM = 5.0


def barnes_hole_centres(spec: ArenaSpec) -> np.ndarray:
    """The holes' centres around the edge of a drawn Barnes maze (centred on the origin), the first
    one, the target, on the right."""
    s = spec.px_per_cm
    ring = spec.size_cm * s / 2 - 1.2 * BARNES_HOLE_CM * s
    a = np.linspace(0.0, 2.0 * np.pi, BARNES_HOLES, endpoint=False)
    return np.stack([np.cos(a), np.sin(a)], axis=1) * ring


def _barnes_layout(spec: ArenaSpec) -> tuple[list, list, dict, list, dict]:
    """A light round table with dark holes near its edge; zones are the four quadrants with the
    target hole on the right. The holes are drawn as darker floor (the animal walks over them)."""
    from vole.arena import barnes_maze

    r = spec.size_cm * spec.px_per_cm / 2
    holes = barnes_hole_centres(spec)
    table = barnes_maze((0.0, 0.0), r, tuple(holes[0]), spec.size_cm)
    a = np.linspace(0.0, 2.0 * np.pi, 144, endpoint=False)
    rim = np.stack([np.cos(a), np.sin(a)], axis=1) * r
    hr = BARNES_HOLE_CM * spec.px_per_cm / 2
    b = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)
    circles = [np.stack([np.cos(b), np.sin(b)], axis=1) * hr + h for h in holes]
    return [rim, *circles], [200.0] + [45.0] * len(circles), dict(table.zones), [], {"surround": 60.0, "wall": 60.0}


def _keyhole(outer: np.ndarray, inner: np.ndarray) -> np.ndarray:
    """One polygon for ``outer`` with the hole ``inner`` cut out, joined by a zero-width cut.

    The hole is traversed the other way round, so both the even-odd and the winding-number
    point-in-polygon rules treat it as outside."""
    return np.vstack([outer, outer[:1], inner[:1], inner[::-1]])


def build_arena(spec: ArenaSpec, width: int, height: int, rng: np.random.Generator) -> Arena:
    """Draw the arena for a ``width`` x ``height`` frame."""
    if spec.kind == "custom":
        bg = spec.background
        if isinstance(bg, str):
            img = cv2.imread(bg, cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise FileNotFoundError(f"cannot read background picture {bg}")
            bg = img
        bg = np.asarray(bg)
        if bg.ndim == 3:
            bg = cv2.cvtColor(bg.astype(np.uint8), cv2.COLOR_BGR2GRAY)
        if bg.shape != (height, width):
            raise ValueError(f"background is {bg.shape[::-1]} pixels, the video {width}x{height}")
        floor = [np.asarray(p, np.float64) for p in spec.floor]
        zones = {k: np.asarray(v, np.float64) for k, v in spec.zones.items()}
        walls = [(np.asarray(a, np.float64), np.asarray(b, np.float64)) for a, b in spec.walls]
        background = bg.astype(np.float32)
    else:
        floor, greys, zones, walls, look = _layout(spec)
        lo = np.min(np.vstack(floor), axis=0)
        hi = np.max(np.vstack(floor), axis=0)
        shift = np.array([(width - 1) / 2, (height - 1) / 2]) - (lo + hi) / 2
        floor = [p + shift for p in floor]
        zones = {k: v + shift for k, v in zones.items()}
        walls = [(a + shift, b + shift) for a, b in walls]
        background = np.full((height, width), look["surround"], np.float32)
        background += _texture(rng, height, width, 4.0)
        mask0 = np.zeros((height, width), np.uint8)
        _fill(mask0, floor, 1)
        t = spec.wall_cm * spec.px_per_cm
        if spec.kind in ("open_field", "light_dark", "place_preference"):
            lo, hi = np.min(np.vstack(floor), axis=0), np.max(np.vstack(floor), axis=0)
            o = np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]])
            _fill(background, [o + np.sign(o - o.mean(axis=0)) * t], look["wall"])
        else:
            bands = [_wall_band(a, b, _outward(a, b, mask0), t) for a, b in walls]
            _fill(background, bands, look["wall"])
        if spec.floor_grey is not None:
            greys = [spec.floor_grey] * len(floor)
        floor_tex = _texture(rng, height, width, 2.0)
        for poly, grey in zip(floor, greys, strict=True):
            layer = np.zeros((height, width), np.float32)
            _fill(layer, [poly], 1.0)
            background += layer * (grey + floor_tex - background)

    mask = np.zeros((height, width), np.uint8)
    for p in floor:
        cv2.fillPoly(mask, [np.round(p * 16).astype(np.int32)], 1, shift=4)
    clearance = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    return Arena(background=background, floor=floor, zones=zones, walls=walls,
                 px_per_cm=spec.px_per_cm, floor_mask=mask, clearance=clearance)


def wall_normals(arena: Arena) -> list[np.ndarray]:
    """Unit normal of each wall edge pointing away from the floor."""
    return [_outward(a, b, arena.floor_mask) for a, b in arena.walls]
