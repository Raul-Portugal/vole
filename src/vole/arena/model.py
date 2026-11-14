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

    def __post_init__(self) -> None:
        self.zones = {k: np.asarray(v, float).reshape(-1, 2) for k, v in self.zones.items()}
        for name, poly in self.zones.items():
            if len(poly) < 3:
                raise ValueError(f"zone {name!r} needs at least three corners")
        for group, members in self.groups.items():
            missing = [m for m in members if m not in self.zones]
            if missing:
                raise ValueError(f"group {group!r} names zones that do not exist: {missing}")

    # ------------------------------------------------------------------ geometry
    @property
    def zone_names(self) -> list[str]:
        return list(self.zones)

    def floor_mask(self, width: int, height: int) -> np.ndarray:
        """Boolean picture of everywhere that belongs to some zone."""
        mask = np.zeros((height, width), np.uint8)
        for poly in self.zones.values():
            cv2.fillPoly(mask, [np.round(poly).astype(np.int32)], 1)
        return mask > 0

    def zone_mask(self, name: str, width: int, height: int) -> np.ndarray:
        mask = np.zeros((height, width), np.uint8)
        cv2.fillPoly(mask, [np.round(self.zones[name]).astype(np.int32)], 1)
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
