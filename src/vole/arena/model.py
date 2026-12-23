"""An arena: named zones on the floor, and the scale that turns pixels into centimetres.

Zones are polygons in picture pixels, drawn on the floor (not on wall tops). An arena is plain
data: it can be saved as JSON, shared between labs, and stored with every result.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

ARENA_FORMAT_VERSION = 1


@dataclass
class Arena:
    name: str
    zones: dict[str, np.ndarray]  # zone name -> (n, 2) polygon in picture pixels
    px_per_cm: float | None = None  # None until calibrated
    groups: dict[str, list[str]] = field(default_factory=dict)  # e.g. "open" -> two arm zones
    kind: str = "custom"  # which template it came from, e.g. "plus_maze"
    notes: str = ""
    # Further divisions of the same floor that may overlap the zones above, each a complete set of
    # zones of its own: a water maze's platform (and the water away from it), or a band along its
    # wall, cut across the four quadrants. The animal is in one zone of every layer at once.
    layers: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)
    # Names the test gives to zones for this one animal, which may differ between animals of one
    # study: a place-preference box's drug-paired side. A role may name no zone (not given yet, or
    # a two-compartment box has no centre); measures of an empty role are then left empty.
    roles: dict[str, list[str]] = field(default_factory=dict)
    # A zone that holds whatever the other zones do not: its polygon is the whole floor, and the
    # animal is in it only when it is in no other zone (the rest of an open box around two objects
    # a user has drawn). "" when the zones cover the floor between them, as in every template.
    background: str = ""
    # The four corners of a floor laid out by perspective (top-left, top-right, bottom-right, bottom-left), so
    # that how much the scale differs across it is known; None for the arenas made of arms, rings and drawn zones.
    floor: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.zones = {k: np.asarray(v, float).reshape(-1, 2) for k, v in self.zones.items()}
        for name, poly in self.zones.items():
            if len(poly) < 3:
                raise ValueError(f"zone {name!r} needs at least three corners")
        for group, members in self.groups.items():
            missing = [m for m in members if m not in self.zones]
            if missing:
                raise ValueError(f"group {group!r} names zones that do not exist: {missing}")
        if self.floor is not None:
            self.floor = np.asarray(self.floor, float).reshape(4, 2)
        if self.background and self.background not in self.zones:
            raise ValueError(f"the background zone {self.background!r} is not a zone of this arena")
        self.roles = {k: list(v) for k, v in self.roles.items()}
        for role, members in self.roles.items():
            in_layers = {z for zs in self.layers.values() for z in zs} if "layers" in self.__dict__ else set()
            missing = [m for m in members if m not in self.zones and m not in in_layers]
            if missing:
                raise ValueError(f"role {role!r} names zones that do not exist: {missing}")
            if role in self.zones or role in self.groups:
                raise ValueError(f"role {role!r} has the name of a zone or group")
        self.layers = {layer: {k: np.asarray(v, float).reshape(-1, 2) for k, v in zones.items()}
                       for layer, zones in self.layers.items()}
        seen = set(self.zones) | set(self.groups)
        for layer, zones in self.layers.items():
            for name, poly in zones.items():
                if name in seen:
                    raise ValueError(f"zone {name!r} of layer {layer!r} has the name of another zone or group")
                if len(poly) < 3:
                    raise ValueError(f"zone {name!r} needs at least three corners")
                seen.add(name)

    def layer_arena(self, layer: str) -> Arena:
        """One layer as an arena of its own (same scale), for working out which of its zones the
        animal is in."""
        return Arena(name=f"{self.name}: {layer}", zones=self.layers[layer], px_per_cm=self.px_per_cm,
                     kind=f"{self.kind}:{layer}")

    def layer_of(self, name: str) -> str | None:
        """The layer a zone belongs to, or None for a zone or group of the arena itself."""
        for layer, zones in self.layers.items():
            if name in zones:
                return layer
        return None

    # ------------------------------------------------------------------ geometry
    @property
    def zone_names(self) -> list[str]:
        return list(self.zones)

    def outlines(self, name: str) -> list[np.ndarray]:
        """The closed lines to draw for a zone. Usually its polygon; for a band made by
        :func:`_band` (an open field's walls) only its outer edge, because the inner edge is the
        centre's outline and the cut joining them is not a real edge."""
        poly = self.zones[name]
        if self.kind in ("open_field", "object_box", "hole_board") and name == "wall" and len(poly) == 10:
            return [poly[:4]]
        return [poly]

    def floor_mask(self, width: int, height: int) -> np.ndarray:
        """Boolean picture of everywhere that belongs to some zone."""
        mask = np.zeros((height, width), np.uint8)
        for poly in self.zones.values():
            cv2.fillPoly(mask, [np.round(poly).astype(np.int32)], 1)
        return mask > 0

    def zone_mask(self, name: str, width: int, height: int) -> np.ndarray:
        """Where a zone is in the picture; for the background zone, the floor less the other zones."""
        mask = np.zeros((height, width), np.uint8)
        cv2.fillPoly(mask, [np.round(self.zones[name]).astype(np.int32)], 1)
        if name == self.background:
            for other, poly in self.zones.items():
                if other != name:
                    cv2.fillPoly(mask, [np.round(poly).astype(np.int32)], 0)
        return mask > 0

    def signed_distance(self, name: str, points: np.ndarray) -> np.ndarray:
        """Distance in pixels from each point to the edge of a zone: positive inside, negative
        outside. ``points`` is ``(n, 2)``; NaN points give NaN."""
        poly = self.zones[name].astype(np.float32).reshape(-1, 1, 2)
        out = np.full(len(points), np.nan)
        for i, (x, y) in enumerate(np.asarray(points, float)):
            if np.isfinite(x) and np.isfinite(y):
                out[i] = cv2.pointPolygonTest(poly, (float(x), float(y)), True)
        return out

    def cm(self, pixels: float | np.ndarray) -> float | np.ndarray:
        """Convert a length in pixels to centimetres."""
        if not self.px_per_cm:
            raise ValueError("this arena has no scale yet: enter one real dimension to calibrate it")
        return pixels / self.px_per_cm

    def scale_spread(self) -> float:
        """How many times more pixels a centimetre takes where the floor is nearest the camera than where it is
        farthest (at the middles of the floor's four edges); 1 for a camera straight above, or when the floor's
        corners are not known. Zones follow the perspective; distances use one scale for the whole floor."""
        if self.floor is None:
            return 1.0
        h = _unit_square_to(self.floor)
        h = h / h[2, 2]
        size = [abs(np.linalg.det(h)) / abs(h[2] @ [u, v, 1.0]) ** 3 for u, v in ((0.5, 0), (1, 0.5), (0.5, 1), (0, 0.5))]
        return float(np.sqrt(max(size) / min(size)))

    def calibrate(self, pixel_length: float, real_cm: float) -> None:
        """Set the scale from one known length, e.g. an arm measured in the picture and in life."""
        if pixel_length <= 0 or real_cm <= 0:
            raise ValueError("both lengths must be positive")
        self.px_per_cm = pixel_length / real_cm

    # ------------------------------------------------------------------ storage
    def to_dict(self) -> dict[str, Any]:
        return {
            "format": "vole-arena",
            "format_version": ARENA_FORMAT_VERSION,
            "name": self.name,
            "kind": self.kind,
            "px_per_cm": self.px_per_cm,
            "zones": {k: np.round(v, 2).tolist() for k, v in self.zones.items()},
            "groups": {k: list(v) for k, v in self.groups.items()},
            "notes": self.notes,
            **({"layers": {layer: {k: np.round(v, 2).tolist() for k, v in zones.items()}
                           for layer, zones in self.layers.items()}} if self.layers else {}),
            **({"roles": {k: list(v) for k, v in self.roles.items()}} if self.roles else {}),
            **({"background": self.background} if self.background else {}),
            **({"floor": np.round(self.floor, 2).tolist()} if self.floor is not None else {}),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Arena:
        if data.get("format") != "vole-arena":
            raise ValueError("this is not an arena file")
        if int(data.get("format_version", 1)) > ARENA_FORMAT_VERSION:
            raise ValueError("this arena file was written by a newer version of the software")
        return cls(
            name=data["name"], zones=data["zones"], px_per_cm=data.get("px_per_cm"),
            groups=data.get("groups", {}), kind=data.get("kind", "custom"), notes=data.get("notes", ""),
            layers=data.get("layers", {}), roles=data.get("roles", {}), background=data.get("background", ""),
            floor=data.get("floor"),
        )


def _rotated(points: np.ndarray, centre: np.ndarray, angle_deg: float) -> np.ndarray:
    a = np.radians(angle_deg)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return (np.asarray(points, float) - centre) @ rot.T + centre


def plus_maze(
    centre: tuple[float, float],
    arm_length_px: float,
    arm_width_px: float,
    rotation_deg: float = 0.0,
    open_axis: str = "horizontal",
    arm_length_cm: float | None = None,
    name: str = "Elevated plus maze",
    arm_lengths_px: dict[str, float] | None = None,
) -> Arena:
    """An elevated plus maze: four arms and a centre square.

    ``arm_length_px`` is measured from the edge of the centre square to the end of an arm.
    ``open_axis`` says which pair of arms is open before rotation: ``"horizontal"`` (left and
    right) or ``"vertical"`` (up and down). Give ``arm_length_cm`` to calibrate in the same step.
    Zones: ``open_1``, ``open_2``, ``closed_1``, ``closed_2``, ``centre``; groups ``open``,
    ``closed``.

    ``arm_lengths_px`` gives individual arms their own length, keyed ``"left"``, ``"right"``,
    ``"up"``, ``"down"`` (before rotation); arms not named use ``arm_length_px``. A camera that is
    not exactly overhead makes walled arms look longer than open ones, so this is the normal
    case for a real video. The scale is then set from the mean length of the two *open* arms,
    whose floor ends are visible.
    """
    if open_axis not in ("horizontal", "vertical"):
        raise ValueError("open_axis must be 'horizontal' or 'vertical'")
    c = np.asarray(centre, float)
    h = arm_width_px / 2.0
    lengths = {k: float(arm_length_px) for k in ("left", "right", "up", "down")}
    for k, v in (arm_lengths_px or {}).items():
        if k not in lengths:
            raise ValueError("arm_lengths_px keys must be 'left', 'right', 'up' or 'down'")
        lengths[k] = float(v)
    if min(lengths.values()) <= 0 or arm_width_px <= 0:
        raise ValueError("arm lengths and width must be positive")
    square = np.array([[-h, -h], [h, -h], [h, h], [-h, h]])

    def rightward(length: float) -> np.ndarray:
        far = h + length
        return np.array([[h, -h], [far, -h], [far, h], [h, h]])

    arms = {"right": rightward(lengths["right"]), "left": -rightward(lengths["left"]),
            "down": rightward(lengths["down"])[:, ::-1], "up": -rightward(lengths["up"])[:, ::-1]}
    horizontal, vertical = ("left", "right"), ("up", "down")
    open_pair, closed_pair = (horizontal, vertical) if open_axis == "horizontal" else (vertical, horizontal)
    zones = {
        "open_1": arms[open_pair[0]], "open_2": arms[open_pair[1]],
        "closed_1": arms[closed_pair[0]], "closed_2": arms[closed_pair[1]],
        "centre": square,
    }
    zones = {k: _rotated(v + c, c, rotation_deg) for k, v in zones.items()}
    arena = Arena(
        name=name, zones=zones, kind="plus_maze",
        groups={"open": ["open_1", "open_2"], "closed": ["closed_1", "closed_2"], "centre": ["centre"]},
    )
    if arm_length_cm:
        arena.calibrate((lengths[open_pair[0]] + lengths[open_pair[1]]) / 2.0, arm_length_cm)
    return arena


T_ARMS = ("left", "right", "down")  # the goal arms and the start arm (stem) before rotation


def t_maze(
    centre: tuple[float, float],
    arm_lengths_px: dict[str, float],
    arm_width_px: float,
    rotation_deg: float = 0.0,
    arm_length_cm: float | None = None,
    name: str = "T-maze",
) -> Arena:
    """A T-maze: a choice square at the junction, a start arm (stem) and two goal arms.

    ``arm_lengths_px`` gives each arm's length from the edge of the choice square, keyed
    ``"left"``, ``"right"`` (the goal arms) and ``"down"`` (the start arm), before rotation; with
    no rotation the stem points down the picture. Zones ``arm_l``, ``arm_r`` (written L and R in a
    sequence), ``start`` and ``centre``; groups ``left``, ``right``, ``start``, ``centre``. Give
    ``arm_length_cm``, the real length of a goal arm, to set the scale from the two goal arms."""
    missing = [a for a in T_ARMS if a not in arm_lengths_px]
    if missing:
        raise ValueError(f"the T-maze needs the length of every arm: {missing}")
    lengths = {k: float(arm_lengths_px[k]) for k in T_ARMS}
    if min(lengths.values()) <= 0 or arm_width_px <= 0:
        raise ValueError("arm lengths and width must be positive")
    c = np.asarray(centre, float)
    h = arm_width_px / 2.0
    square = np.array([[-h, -h], [h, -h], [h, h], [-h, h]])

    def rightward(length: float) -> np.ndarray:
        far = h + length
        return np.array([[h, -h], [far, -h], [far, h], [h, h]])

    zones = {"arm_l": -rightward(lengths["left"]), "arm_r": rightward(lengths["right"]),
             "start": rightward(lengths["down"])[:, ::-1], "centre": square}
    zones = {k: _rotated(v + c, c, rotation_deg) for k, v in zones.items()}
    arena = Arena(name=name, zones=zones, kind="t_maze",
                  groups={"left": ["arm_l"], "right": ["arm_r"], "start": ["start"], "centre": ["centre"]})
    if arm_length_cm:
        arena.calibrate((lengths["left"] + lengths["right"]) / 2.0, arm_length_cm)
    return arena


def _unit_square_to(corners: np.ndarray) -> np.ndarray:
    """Perspective transform taking the unit square (0,0)-(1,1) to four picture corners given
    as top-left, top-right, bottom-right, bottom-left of the floor."""
    c = np.asarray(corners, np.float32).reshape(4, 2)
    if abs(cv2.contourArea(c)) < 1.0:
        raise ValueError("the four corners must enclose an area")
    src = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)
    return cv2.getPerspectiveTransform(src, c)


def _map(h: np.ndarray, unit_points: np.ndarray) -> np.ndarray:
    pts = np.asarray(unit_points, np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, h).reshape(-1, 2)


def _band(outer: np.ndarray, inner: np.ndarray) -> np.ndarray:
    """A ring between two polygons as one simple polygon: round the outer one, along a cut of no
    width to the inner one, round that the other way and back along the cut. Every point of the
    ring is inside it and every point of the hole outside, which is all the zone rules need."""
    outer = np.asarray(outer, float)
    inner = np.asarray(inner, float)
    return np.vstack([outer, outer[:1], inner[:1], inner[::-1], ])


def open_field(
    corners: np.ndarray | list,
    centre_share: float = 0.5,
    side_cm: float | None = None,
    name: str = "Open field",
) -> Arena:
    """A square or rectangular open field from the four corners of its floor in the picture
    (top-left, top-right, bottom-right, bottom-left). A camera that is not overhead makes the
    floor a general four-sided shape; the zones are laid out on the real floor and carried into
    the picture by the perspective that maps the floor's corners, so ``centre_share`` is a share
    of the real floor area, not of the picture.

    Zones: ``centre`` (a square in the middle holding ``centre_share`` of the floor area; 0.5 is
    the TSE convention used by Sturman et al. 2020, 0.25 is also common) and ``wall`` (the rest
    of the floor, the band along the walls). Give ``side_cm``, the length of the floor's top
    edge, to set the scale (from the mean of the top and bottom edges in the picture).
    """
    if not 0.0 < centre_share < 1.0:
        raise ValueError("the centre must hold more than 0 and less than all of the floor")
    corners = np.asarray(corners, float).reshape(4, 2)
    h = _unit_square_to(corners)
    m = (1.0 - np.sqrt(centre_share)) / 2.0
    inner = _map(h, np.array([[m, m], [1 - m, m], [1 - m, 1 - m], [m, 1 - m]]))
    arena = Arena(name=name, zones={"centre": inner, "wall": _band(corners, inner)}, kind="open_field", floor=corners,
                  groups={"centre": ["centre"], "wall": ["wall"]},
                  notes=f"centre_share={centre_share:g}")
    if side_cm:
        top = np.hypot(*(corners[1] - corners[0]))
        bottom = np.hypot(*(corners[2] - corners[3]))
        arena.calibrate((top + bottom) / 2.0, side_cm)
    return arena


def light_dark_box(
    corners: np.ndarray | list,
    dark_share: float = 1.0 / 3.0,
    dark_side: str = "right",
    length_cm: float | None = None,
    name: str = "Light/dark box",
) -> Arena:
    """A light/dark box from the four corners of the whole floor in the picture (top-left,
    top-right, bottom-right, bottom-left). The dark compartment takes ``dark_share`` of the
    floor's length (one third in Bourin & Hascoët 2003) on ``dark_side`` (``"left"`` or
    ``"right"`` of the picture). Zones ``light`` and ``dark``. The dark compartment is often
    covered, so the animal cannot be seen in it; the assay's zone rule then counts time out of
    sight after going through the door as time in the dark (see ``ZoneRule.hidden_zone``).
    Give ``length_cm``, the real length of the whole floor, to set the scale."""
    if not 0.0 < dark_share < 1.0:
        raise ValueError("the dark compartment must take more than 0 and less than all of the floor")
    if dark_side not in ("left", "right"):
        raise ValueError("dark_side must be 'left' or 'right'")
    corners = np.asarray(corners, float).reshape(4, 2)
    h = _unit_square_to(corners)
    cut = 1.0 - dark_share if dark_side == "right" else dark_share
    left = _map(h, np.array([[0, 0], [cut, 0], [cut, 1], [0, 1]]))
    right = _map(h, np.array([[cut, 0], [1, 0], [1, 1], [cut, 1]]))
    light, dark = (left, right) if dark_side == "right" else (right, left)
    arena = Arena(name=name, zones={"light": light, "dark": dark}, kind="light_dark", floor=corners,
                  groups={"light": ["light"], "dark": ["dark"]},
                  notes=f"dark_share={dark_share:g}; dark_side={dark_side}")
    if length_cm:
        top = np.hypot(*(corners[1] - corners[0]))
        bottom = np.hypot(*(corners[2] - corners[3]))
        arena.calibrate((top + bottom) / 2.0, length_cm)
    return arena


CPP_SIDES = ("left", "right")


def place_preference(
    corners: np.ndarray | list,
    cuts: tuple[float, float] = (0.4, 0.6),
    length_cm: float | None = None,
    paired_side: str | None = None,
    name: str = "Place-preference box",
) -> Arena:
    """A conditioned place-preference box from the four corners of the whole floor in the
    picture (top-left, top-right, bottom-right, bottom-left). ``cuts`` are where the walls between
    compartments stand, as shares of the floor's length from the left: two different cuts make a
    three-compartment box (``left``, ``centre``, ``right``), two equal cuts a two-compartment box
    (``left``, ``right``). ``paired_side`` (``"left"`` or ``"right"``, or None if not given) is
    the side paired with the drug for this animal; it sets the roles ``paired`` and ``unpaired``.
    The role ``neutral`` is the centre, and names no zone in a two-compartment box. Give
    ``length_cm``, the real length of the whole floor, to set the scale."""
    a, b = (float(cuts[0]), float(cuts[1]))
    if not 0.0 < a <= b < 1.0:
        raise ValueError("the walls between compartments must stand inside the box, left one first")
    if paired_side not in (None, "", *CPP_SIDES):
        raise ValueError("paired_side must be 'left', 'right' or None")
    corners = np.asarray(corners, float).reshape(4, 2)
    h = _unit_square_to(corners)
    zones = {"left": _map(h, np.array([[0, 0], [a, 0], [a, 1], [0, 1]]))}
    three = b - a > 1e-6
    if three:
        zones["centre"] = _map(h, np.array([[a, 0], [b, 0], [b, 1], [a, 1]]))
    zones["right"] = _map(h, np.array([[b, 0], [1, 0], [1, 1], [b, 1]]))
    paired = [paired_side] if paired_side else []
    unpaired = [s for s in CPP_SIDES if s != paired_side] if paired_side else []
    arena = Arena(name=name, zones=zones, kind="place_preference", groups={z: [z] for z in zones}, floor=corners,
                  roles={"paired": paired, "unpaired": unpaired, "neutral": ["centre"] if three else []},
                  notes=f"cuts={a:g},{b:g}; compartments={3 if three else 2}; paired_side={paired_side or 'not given'}")
    if length_cm:
        top = np.hypot(*(corners[1] - corners[0]))
        bottom = np.hypot(*(corners[2] - corners[3]))
        arena.calibrate((top + bottom) / 2.0, length_cm)
    return arena


def zero_maze(
    centre: tuple[float, float],
    outer_radius_px: float,
    track_width_px: float,
    rotation_deg: float = 0.0,
    y_scale: float = 1.0,
    outer_diameter_cm: float | None = None,
    name: str = "Elevated zero maze",
    points_per_quarter: int = 24,
) -> Arena:
    """An elevated zero maze: a ring track in four quarters, open and closed alternating.

    With ``rotation_deg`` 0 the quarters are centred on the right, bottom, left and top of the
    ring (``open_1``, ``closed_1``, ``open_2``, ``closed_2`` going clockwise on screen), so the
    boundaries lie on the diagonals; a positive rotation turns the maze clockwise. ``y_scale``
    squashes the ring vertically for a camera that is a little off overhead. Zones ``open_1``,
    ``open_2``, ``closed_1``, ``closed_2``; groups ``open`` and ``closed``. There is no centre.
    Give ``outer_diameter_cm`` to set the scale from the ring's outer diameter."""
    if outer_radius_px <= 0 or not 0 < track_width_px < outer_radius_px:
        raise ValueError("the track must be narrower than the ring's radius")
    c = np.asarray(centre, float)
    r_out, r_in = float(outer_radius_px), float(outer_radius_px - track_width_px)
    names = ("open_1", "closed_1", "open_2", "closed_2")
    zones: dict[str, np.ndarray] = {}
    for q, zname in enumerate(names):
        mid = rotation_deg + 90.0 * q  # degrees clockwise on screen from the right
        a = np.radians(np.linspace(mid - 45.0, mid + 45.0, points_per_quarter + 1))
        outer = np.stack([np.cos(a) * r_out, np.sin(a) * r_out * y_scale], axis=1)
        inner = np.stack([np.cos(a) * r_in, np.sin(a) * r_in * y_scale], axis=1)[::-1]
        zones[zname] = np.vstack([outer, inner]) + c
    arena = Arena(name=name, zones=zones, kind="zero_maze",
                  groups={"open": ["open_1", "open_2"], "closed": ["closed_1", "closed_2"]})
    if outer_diameter_cm:
        arena.calibrate(2.0 * r_out, outer_diameter_cm)
    return arena


def _circle(centre: np.ndarray, radius: float, n: int) -> np.ndarray:
    a = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    return np.stack([np.cos(a), np.sin(a)], axis=1) * radius + centre


def _inside_pool(points: np.ndarray, centre: np.ndarray, radius: float) -> np.ndarray:
    """Points beyond the pool's edge moved onto it (towards the centre): a disc around a platform
    near the wall, cut to the water."""
    d = points - centre
    r = np.hypot(d[:, 0], d[:, 1])
    k = np.minimum(1.0, radius / np.maximum(r, 1e-9))
    return centre + d * k[:, None]


WATER_MAZE_QUADRANTS = ("target", "adjacent_1", "opposite", "adjacent_2")


def water_maze(
    centre: tuple[float, float],
    radius_px: float,
    platform: tuple[float, float],
    pool_diameter_cm: float,
    platform_diameter_cm: float = 10.0,
    near_platform_cm: float = 20.0,
    wall_band_cm: float = 15.0,
    name: str = "Water maze",
    points: int = 144,
) -> Arena:
    """A Morris water maze from the pool's centre and radius in the picture (the water's edge) and
    the platform's centre (where it is, or was before a probe trial).

    Zones: four quadrants, each a quarter of the pool, the target quadrant centred on the platform
    (Maei et al. 2009): ``target``, ``adjacent_1`` (next clockwise on screen), ``opposite``,
    ``adjacent_2``; groups ``target``, ``adjacent`` (both) and ``opposite``. Layers that overlap the quadrants:

    * ``platform``: zones ``platform`` (the platform's own area, ``platform_diameter_cm``) and
      ``away_from_platform``; reaching it ends an acquisition trial, crossing it counts in a probe.
    * ``near_platform``: ``near_platform`` (within ``near_platform_cm`` of the platform's centre,
      cut to the pool; the largest of Maei et al.'s zones) and ``far_from_platform``.
    * ``wall``: ``wall_band`` (within ``wall_band_cm`` of the edge, where a mouse swims along the
      wall; 15 cm is Pathfinder's default, Cooke et al. 2020) and ``open_water``.

    The real pool diameter sets the scale; the sizes in cm need it.
    """
    c = np.asarray(centre, float)
    pf = np.asarray(platform, float)
    r = float(radius_px)
    if r <= 0 or pool_diameter_cm <= 0:
        raise ValueError("the pool needs a size in the picture and a real diameter")
    if np.hypot(*(pf - c)) >= r:
        raise ValueError("the platform must be inside the pool")
    px_per_cm = 2.0 * r / pool_diameter_cm
    if wall_band_cm * px_per_cm >= r:
        raise ValueError("the band along the wall must be narrower than the pool's radius")
    target = np.degrees(np.arctan2(pf[1] - c[1], pf[0] - c[0]))  # clockwise on screen from the right
    zones: dict[str, np.ndarray] = {}
    n = max(8, points // 4)
    for q, zname in enumerate(WATER_MAZE_QUADRANTS):
        mid = target + 90.0 * q
        a = np.radians(np.linspace(mid - 45.0, mid + 45.0, n + 1))
        zones[zname] = np.vstack([c, np.stack([np.cos(a), np.sin(a)], axis=1) * r + c])
    pool = _circle(c, r, points)
    disc = _inside_pool(_circle(pf, platform_diameter_cm / 2.0 * px_per_cm, 48), c, r)
    near = _inside_pool(_circle(pf, near_platform_cm * px_per_cm, 96), c, r)
    inner = _circle(c, r - wall_band_cm * px_per_cm, points)
    return Arena(
        name=name, zones=zones, px_per_cm=px_per_cm, kind="water_maze",
        groups={"target": ["target"], "adjacent": ["adjacent_1", "adjacent_2"], "opposite": ["opposite"]},
        layers={"platform": {"platform": disc, "away_from_platform": _band(pool, disc)},
                "near_platform": {"near_platform": near, "far_from_platform": _band(pool, near)},
                "wall": {"wall_band": _band(pool, inner), "open_water": inner}},
        notes=(f"platform_diameter_cm={platform_diameter_cm:g}; near_platform_cm={near_platform_cm:g}; "
               f"wall_band_cm={wall_band_cm:g}"))


def barnes_maze(
    centre: tuple[float, float],
    radius_px: float,
    target: tuple[float, float],
    diameter_cm: float,
    target_zone_cm: float = 5.0,
    name: str = "Barnes maze",
    points: int = 144,
    holes: int = 0,
    hole_diameter_cm: float = 5.0,
) -> Arena:
    """A Barnes maze from the table's centre and radius in the picture (its outer edge) and the
    centre of the target hole, the one with the escape tunnel under it (or where it was, for a
    probe trial).

    Zones: four quadrants, each a quarter of the table, the target quadrant centred on the target
    hole: ``target``, ``adjacent_1``, ``opposite``, ``adjacent_2``; groups ``target``, ``adjacent``
    and ``opposite``. Layer ``target_hole``: zones ``target_hole`` (within ``target_zone_cm`` of the
    hole's centre, cut to the table; the circle drawn around the target hole in Pitts 2018) and
    ``away_from_target``. The animal is usually not seen inside the tunnel: the assay's zone rule
    treats the target hole as a zone it can go into out of sight. The real diameter sets the scale.

    With ``holes`` (20 or 40 on common tables), layer ``holes`` holds every hole as a circle of
    ``hole_diameter_cm``, evenly spaced on the circle through the target hole: ``hole_1`` is the target,
    then ``hole_2`` ... going round the table (clockwise on screen); role ``all_holes`` names them all.
    Nose visits to the holes (errors) are measured from this layer."""
    c = np.asarray(centre, float)
    tg = np.asarray(target, float)
    r = float(radius_px)
    if r <= 0 or diameter_cm <= 0:
        raise ValueError("the table needs a size in the picture and a real diameter")
    if np.hypot(*(tg - c)) >= r:
        raise ValueError("the target hole must be on the table")
    px_per_cm = 2.0 * r / diameter_cm
    if not 0 < target_zone_cm * px_per_cm < r:
        raise ValueError("the zone around the target hole must be smaller than the table")
    angle = np.degrees(np.arctan2(tg[1] - c[1], tg[0] - c[0]))
    zones: dict[str, np.ndarray] = {}
    n = max(8, points // 4)
    for q, zname in enumerate(WATER_MAZE_QUADRANTS):
        mid = angle + 90.0 * q
        a = np.radians(np.linspace(mid - 45.0, mid + 45.0, n + 1))
        zones[zname] = np.vstack([c, np.stack([np.cos(a), np.sin(a)], axis=1) * r + c])
    table = _circle(c, r, points)
    hole = _inside_pool(_circle(tg, target_zone_cm * px_per_cm, 48), c, r)
    layers = {"target_hole": {"target_hole": hole, "away_from_target": _band(table, hole)}}
    roles: dict[str, list[str]] = {"all_holes": []}  # empty until the holes are laid out
    if holes:
        if not 4 <= int(holes) <= 100:
            raise ValueError("a Barnes table here has 4 to 100 holes")
        ring = float(np.hypot(*(tg - c)))
        hr = hole_diameter_cm * px_per_cm / 2.0
        if not 0 < hr < ring * np.pi / int(holes):
            raise ValueError("the holes are too large for that many around the table")
        a0 = np.arctan2(tg[1] - c[1], tg[0] - c[0])
        layers["holes"] = {f"hole_{k + 1}": _circle(c + ring * np.array([np.cos(a0 + 2 * np.pi * k / holes),
                                                                         np.sin(a0 + 2 * np.pi * k / holes)]),
                                                     hr, 24)
                           for k in range(int(holes))}
        roles["all_holes"] = list(layers["holes"])
    return Arena(
        name=name, zones=zones, px_per_cm=px_per_cm, kind="barnes_maze",
        groups={"target": ["target"], "adjacent": ["adjacent_1", "adjacent_2"], "opposite": ["opposite"]},
        layers=layers, roles=roles,
        notes=f"target_zone_cm={target_zone_cm:g}" + (f"; holes={int(holes)}, {hole_diameter_cm:g} cm" if holes else ""))


Y_ARMS = ("a", "b", "c")


def y_maze(
    centre: tuple[float, float],
    arm_length_px: float,
    arm_width_px: float,
    rotation_deg: float = 0.0,
    clockwise: bool = True,
    arm_length_cm: float | None = None,
    name: str = "Y-maze",
    arm_lengths_px: dict[str, float] | None = None,
    arm_angles_deg: dict[str, float] | None = None,
) -> Arena:
    """A Y-maze: three arms and the triangle where they meet.

    ``centre`` is the middle of that triangle. With ``rotation_deg`` 0, arm A points straight up
    in the picture; a positive rotation turns the whole maze clockwise as seen on screen. Arms B
    and C follow A clockwise (``clockwise=True``) or anticlockwise, 120 degrees apart, so the
    template can be made to match the letters written beside a real maze. ``arm_length_px`` is
    measured from the edge of the centre triangle to the end of an arm; ``arm_lengths_px`` gives
    individual arms (keys ``"a"``, ``"b"``, ``"c"``) their own length, and ``arm_angles_deg``
    turns individual arms a few degrees away from the ideal 120, because a camera that is not
    exactly overhead shows neither equal lengths nor equal angles. Give ``arm_length_cm`` to set
    the scale from the mean arm length. Zones: ``arm_a``, ``arm_b``, ``arm_c``, ``centre``;
    group ``arms``.
    """
    c = np.asarray(centre, float)
    h = arm_width_px / 2.0
    lengths = {k: float(arm_length_px) for k in Y_ARMS}
    for k, v in (arm_lengths_px or {}).items():
        if k not in lengths:
            raise ValueError("arm_lengths_px keys must be 'a', 'b' or 'c'")
        lengths[k] = float(v)
    extra = {k: 0.0 for k in Y_ARMS}
    for k, v in (arm_angles_deg or {}).items():
        if k not in extra:
            raise ValueError("arm_angles_deg keys must be 'a', 'b' or 'c'")
        extra[k] = float(v)
    if min(lengths.values()) <= 0 or arm_width_px <= 0:
        raise ValueError("arm lengths and width must be positive")
    if max(abs(v) for v in extra.values()) >= 30:
        raise ValueError("an arm can be turned by less than 30 degrees from its ideal direction")
    step = 120.0 if clockwise else -120.0
    inner = h / np.sqrt(3.0)  # from the middle of the triangle to the middle of each of its sides
    zones: dict[str, np.ndarray] = {}
    corners: list[tuple[float, np.ndarray]] = []
    for i, k in enumerate(Y_ARMS):
        angle = np.radians(rotation_deg + i * step + extra[k])  # clockwise on screen from straight up
        d = np.array([np.sin(angle), -np.cos(angle)])
        n = np.array([-d[1], d[0]])
        near, far = c + inner * d, c + (inner + lengths[k]) * d
        zones[f"arm_{k}"] = np.array([near + h * n, far + h * n, far - h * n, near - h * n])
        for p in (near + h * n, near - h * n):
            corners.append((float(np.arctan2(p[1] - c[1], p[0] - c[0])), p))
    corners.sort(key=lambda t: t[0])
    ring: list[np.ndarray] = []
    for _, p in corners:  # the arms' inner corners, in order round the middle; coincident ones once
        if not ring or np.hypot(*(p - ring[-1])) > 1e-6:
            ring.append(p)
    if len(ring) > 3 and np.hypot(*(ring[0] - ring[-1])) <= 1e-6:
        ring.pop()
    zones["centre"] = np.array(ring)
    arena = Arena(name=name, zones=zones, kind="y_maze",
                  groups={"arms": ["arm_a", "arm_b", "arm_c"], "centre": ["centre"]})
    if arm_length_cm:
        arena.calibrate(sum(lengths.values()) / 3.0, arm_length_cm)
    return arena


OBJECT_ROLES = {"novel_object": ("novel", "familiar"), "object_location": ("moved", "unmoved")}


def object_box(
    corners: np.ndarray | list,
    objects: dict[str, tuple[tuple[float, float], float]] | dict[str, np.ndarray],
    side_cm: float | None = None,
    roles: dict[str, list[str]] | None = None,
    centre_share: float = 0.5,
    name: str = "Object box",
) -> Arena:
    """An open box holding objects (novel object, object location). The floor is an open field
    from its four corners (``centre`` and ``wall`` zones); the objects form the layer ``objects``,
    each given as ``(centre, radius_px)`` (drawn as a circle) or as a polygon. ``roles`` name the
    objects for this animal, e.g. ``{"novel": ["object_2"], "familiar": ["object_1"]}``; until
    given, the roles of both tests exist and name nothing."""
    arena = open_field(corners, centre_share=centre_share, side_cm=side_cm, name=name)
    layer = {}
    for oname, spec in objects.items():
        if isinstance(spec, tuple) and len(spec) == 2 and np.ndim(spec[1]) == 0:
            layer[oname] = _circle(np.asarray(spec[0], float), float(spec[1]), 32)
        else:
            layer[oname] = np.asarray(spec, float).reshape(-1, 2)
    all_roles = {r: [] for pair in OBJECT_ROLES.values() for r in pair}
    all_roles.update(roles or {})
    return Arena(name=name, zones=arena.zones, px_per_cm=arena.px_per_cm, groups=arena.groups, floor=arena.floor,
                 kind="object_box", notes=arena.notes + f"; objects={len(layer)}",
                 layers={"objects": layer}, roles=all_roles)


def three_chamber(
    corners: np.ndarray | list,
    cup_radius_frac: float = 0.12,
    length_cm: float | None = None,
    stranger_side: str | None = None,
    name: str = "Three-chamber box",
    cups_at: tuple[tuple[float, float], tuple[float, float]] = ((1 / 6, 0.5), (5 / 6, 0.5)),
) -> Arena:
    """A three-chamber social box from the four corners of the whole floor (top-left, top-right,
    bottom-right, bottom-left): chambers ``left``, ``centre``, ``right`` (thirds of the length) and
    the layer ``cups`` with a wire cup in each side chamber (``cup_left``, ``cup_right``; radius as a
    share of the floor's width; ``cups_at`` their middles as shares of length and width, by default the
    middle of each side chamber). ``stranger_side`` (``left``, ``right``
    or None) sets the roles ``stranger``/``empty`` (cups) and ``stranger_chamber``/``empty_chamber``.
    For the social-novelty phase the stranger is the new mouse and the "empty" cup holds the
    familiar one. Give ``length_cm`` (the whole floor) to set the scale."""
    if stranger_side not in (None, "", "left", "right"):
        raise ValueError("stranger_side must be 'left', 'right' or None")
    corners = np.asarray(corners, float).reshape(4, 2)
    h = _unit_square_to(corners)
    a, b = 1 / 3, 2 / 3
    zones = {"left": _map(h, np.array([[0, 0], [a, 0], [a, 1], [0, 1]])),
             "centre": _map(h, np.array([[a, 0], [b, 0], [b, 1], [a, 1]])),
             "right": _map(h, np.array([[b, 0], [1, 0], [1, 1], [b, 1]]))}
    ang = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    width = float(np.hypot(*(corners[3] - corners[0]) ) + np.hypot(*(corners[2] - corners[1]))) / 2
    length = float(np.hypot(*(corners[1] - corners[0])) + np.hypot(*(corners[2] - corners[3]))) / 2
    rx, ry = cup_radius_frac * width / length, cup_radius_frac

    def cup(cx: float, cy: float) -> np.ndarray:
        return _map(h, np.stack([cx + rx * np.cos(ang), cy + ry * np.sin(ang)], 1))

    cups = {"cup_left": cup(*cups_at[0]), "cup_right": cup(*cups_at[1])}
    other = {"left": "right", "right": "left"}
    roles = {"stranger": [f"cup_{stranger_side}"] if stranger_side else [],
             "empty": [f"cup_{other[stranger_side]}"] if stranger_side else [],
             "stranger_chamber": [stranger_side] if stranger_side else [],
             "empty_chamber": [other[stranger_side]] if stranger_side else []}
    arena = Arena(name=name, zones=zones, kind="three_chamber", groups={z: [z] for z in zones}, floor=corners,
                  layers={"cups": cups}, roles=roles,
                  notes=f"stranger_side={stranger_side or 'not given'}")
    if length_cm:
        arena.calibrate(length, length_cm)
    return arena


def hole_board(
    corners: np.ndarray | list,
    holes: int = 4,
    hole_diameter_frac: float = 0.06,
    side_cm: float | None = None,
    name: str = "Hole-board",
) -> Arena:
    """A hole-board from the four corners of its floor: an open field (``centre``, ``wall``) and
    the layer ``holes`` with ``holes`` x ``holes`` evenly spaced holes (``hole_1`` ... numbered
    row by row from the top left; diameter as a share of the floor's side)."""
    arena = open_field(corners, side_cm=side_cm, name=name)
    h = _unit_square_to(np.asarray(corners, float).reshape(4, 2))
    ang = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    r = hole_diameter_frac / 2
    layer = {}
    k = 1
    for row in range(holes):
        for col in range(holes):
            cx, cy = (col + 0.5) / holes, (row + 0.5) / holes
            layer[f"hole_{k}"] = _map(h, np.stack([cx + r * np.cos(ang), cy + r * np.sin(ang)], 1))
            k += 1
    return Arena(name=name, zones=arena.zones, px_per_cm=arena.px_per_cm, groups=arena.groups, floor=arena.floor,
                 kind="hole_board", notes=arena.notes + f"; holes={holes}x{holes}",
                 layers={"holes": layer}, roles={"all_holes": list(layer)})

