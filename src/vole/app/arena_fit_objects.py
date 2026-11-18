"""Fits for the tests explored with the nose: an open box with two objects (novel object, object
location), a three-chamber box with two cups, and a hole-board. No Qt.

All three start from the floor's four corners (``_FloorFit``: a camera not quite overhead is
followed). Objects and cups are dragged by their middles and sized by a handle on their right edge.
Which object is the novel (or moved) one, and which side holds the stranger, is said per video, not
here (``Session.set_paired_side``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, ClassVar

import cv2
import numpy as np

from vole.arena import Arena, hole_board, object_box, three_chamber
from vole.arena.model import _map, _unit_square_to

from . import arena_fit as _af
from .arena_fit import F_HANDLES, _corners, _FloorFit

OB_FIT_FORMAT = "vole-object-box-fit"
TC_FIT_FORMAT = "vole-three-chamber-fit"
HB_FIT_FORMAT = "vole-hole-board-fit"
OBJECTS = ("object_1", "object_2")
MIN_RADIUS_PX = 3.0


def _to_unit(corners: list[tuple[float, float]], x: float, y: float) -> tuple[float, float]:
    inv = np.linalg.inv(_unit_square_to(np.asarray(corners, float)))
    u, v = cv2.perspectiveTransform(np.array([[[float(x), float(y)]]], np.float64), inv)[0, 0]
    return float(u), float(v)


@dataclass
class ObjectBoxFit(_FloorFit):
    """An open box with two objects: the floor's corners, each object's middle and radius in the
    picture, and the real length of the top edge, which sets the scale."""

    kind: ClassVar[str] = "object_box"

    objects: list[tuple[float, float, float]] = field(default_factory=list)  # (x, y, radius) in pixels
    side_cm: float | None = None
    centre_share: float = 0.5

    def __post_init__(self) -> None:
        self.corners = _corners(self.corners)
        if not self.objects:
            u = [(0.3, 0.3), (0.7, 0.7)]
            r = 0.06 * self.edge_px
            self.objects = [(*_map(_unit_square_to(np.asarray(self.corners, float)), [p])[0], r) for p in u]
        if len(self.objects) != 2:
            raise ValueError("an object box has two objects")
        self.objects = [(float(x), float(y), max(float(r), MIN_RADIUS_PX)) for x, y, r in self.objects]

    @property
    def handle_names(self) -> tuple[str, ...]:  # type: ignore[override]
        return (*F_HANDLES, "object_1", "object_2", "object_1_size", "object_2_size")

    @classmethod
    def default_for(cls, width: int, height: int) -> ObjectBoxFit:
        side = 0.8 * min(width, height)
        return cls(corners=cls._rectangle(width, height, side, side))

    @property
    def px_per_cm(self) -> float | None:
        return self.edge_px / self.side_cm if self.side_cm and self.side_cm > 0 else None

    def handles(self) -> dict[str, tuple[float, float]]:
        out = super().handles()
        for name, (x, y, r) in zip(OBJECTS, self.objects, strict=True):
            out[name] = (x, y)
            out[f"{name}_size"] = (x + r, y)
        return out

    def drag(self, handle: str, x: float, y: float) -> None:
        if handle == "centre":  # objects move with the box
            cx, cy = self.centre
            dx, dy = float(x) - cx, float(y) - cy
            self.objects = [(ox + dx, oy + dy, r) for ox, oy, r in self.objects]
            super().drag(handle, x, y)
            return
        for k, name in enumerate(OBJECTS):
            ox, oy, r = self.objects[k]
            if handle == name:
                self.objects[k] = (float(x), float(y), r)
                return
            if handle == f"{name}_size":
                self.objects[k] = (ox, oy, max(math.hypot(float(x) - ox, float(y) - oy), MIN_RADIUS_PX))
                return
        super().drag(handle, x, y)

    def to_arena(self, name: str = "Object box", chosen: str | None = None) -> Arena:
        """``chosen``: the object that is novel (or moved) for this animal, or None if not given."""
        roles: dict[str, list[str]] = {}
        if chosen in OBJECTS:
            other = OBJECTS[1 - OBJECTS.index(chosen)]
            roles = {"novel": [chosen], "familiar": [other], "moved": [chosen], "unmoved": [other]}
        return object_box(self.corners, {n: ((x, y), r) for n, (x, y, r) in zip(OBJECTS, self.objects, strict=True)},
                          side_cm=self.side_cm or None, roles=roles, centre_share=self.centre_share, name=name)

    def to_dict(self) -> dict[str, Any]:
        return {"format": OB_FIT_FORMAT, "format_version": 1, "kind": self.kind,
                "corners": [list(c) for c in self.corners], "objects": [list(o) for o in self.objects],
                "side_cm": self.side_cm, "centre_share": self.centre_share}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ObjectBoxFit:
        if data.get("format") != OB_FIT_FORMAT:
            raise ValueError("this file is not a saved object-box fit")
        return cls(corners=data["corners"], objects=[tuple(o) for o in data["objects"]],
                   side_cm=data.get("side_cm"), centre_share=float(data.get("centre_share", 0.5)))


@dataclass
class ThreeChamberFit(_FloorFit):
    """A three-chamber box: the whole floor's corners (chambers are its thirds), each cup's middle
    as shares of the floor's length and width, the cups' radius as a share of the width, and the
    real length of the whole floor."""

    kind: ClassVar[str] = "three_chamber"

    cups: list[tuple[float, float]] = field(default_factory=lambda: [(1 / 6, 0.5), (5 / 6, 0.5)])
    cup_radius_frac: float = 0.12
    length_cm: float | None = None

    def __post_init__(self) -> None:
        self.corners = _corners(self.corners)
        if len(self.cups) != 2:
            raise ValueError("a three-chamber box has two cups")
        self.cups = [(min(max(float(u), 0.02), 0.98), min(max(float(v), 0.02), 0.98)) for u, v in self.cups]
        self.cup_radius_frac = min(max(float(self.cup_radius_frac), 0.02), 0.45)

    @property
    def handle_names(self) -> tuple[str, ...]:  # type: ignore[override]
        return (*F_HANDLES, "cup_left", "cup_right", "cup_size")

    @classmethod
    def default_for(cls, width: int, height: int) -> ThreeChamberFit:
        long_side = 0.85 * width
        return cls(corners=cls._rectangle(width, height, long_side, min(long_side / 1.6, 0.8 * height)))

    @property
    def px_per_cm(self) -> float | None:
        return self.edge_px / self.length_cm if self.length_cm and self.length_cm > 0 else None

    def _at(self, u: float, v: float) -> tuple[float, float]:
        x, y = _map(_unit_square_to(np.asarray(self.corners, float)), [[u, v]])[0]
        return float(x), float(y)

    def wall_lines(self) -> list[tuple[tuple[float, float], tuple[float, float]]]:
        return [(self._at(c, 0.0), self._at(c, 1.0)) for c in (1 / 3, 2 / 3)]

    def handles(self) -> dict[str, tuple[float, float]]:
        out = super().handles()
        out["cup_left"] = self._at(*self.cups[0])
        out["cup_right"] = self._at(*self.cups[1])
        out["cup_size"] = self._at(self.cups[1][0], self.cups[1][1] + self.cup_radius_frac)
        return out

    def drag(self, handle: str, x: float, y: float) -> None:
        if handle in ("cup_left", "cup_right"):
            u, v = _to_unit(self.corners, x, y)
            k = 0 if handle == "cup_left" else 1
            lo, hi = (0.02, 1 / 3 - 0.02) if k == 0 else (2 / 3 + 0.02, 0.98)  # a cup stays in its chamber
            self.cups[k] = (min(max(u, lo), hi), min(max(v, 0.02), 0.98))
            return
        if handle == "cup_size":
            _, v = _to_unit(self.corners, x, y)
            self.cup_radius_frac = min(max(abs(v - self.cups[1][1]), 0.02), 0.45)
            return
        super().drag(handle, x, y)

    def to_arena(self, name: str = "Three-chamber box", chosen: str | None = None) -> Arena:
        """``chosen``: the side of the stranger (``left``, ``right``), or None if not given."""
        return three_chamber(self.corners, cup_radius_frac=self.cup_radius_frac, length_cm=self.length_cm or None,
                             stranger_side=chosen if chosen in ("left", "right") else None, name=name,
                             cups_at=(self.cups[0], self.cups[1]))

    def to_dict(self) -> dict[str, Any]:
        return {"format": TC_FIT_FORMAT, "format_version": 1, "kind": self.kind,
                "corners": [list(c) for c in self.corners], "cups": [list(c) for c in self.cups],
                "cup_radius_frac": self.cup_radius_frac, "length_cm": self.length_cm}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ThreeChamberFit:
        if data.get("format") != TC_FIT_FORMAT:
            raise ValueError("this file is not a saved three-chamber fit")
        return cls(corners=data["corners"], cups=[tuple(c) for c in data.get("cups", [(1 / 6, 0.5), (5 / 6, 0.5)])],
                   cup_radius_frac=float(data.get("cup_radius_frac", 0.12)), length_cm=data.get("length_cm"))


@dataclass
class HoleBoardFit(_FloorFit):
    """A hole-board: the floor's corners, holes in a ``holes`` x ``holes`` grid evenly spaced, their
    diameter as a share of the side, and the real length of the top edge."""

    kind: ClassVar[str] = "hole_board"

    holes: int = 4
    hole_diameter_frac: float = 0.06
    side_cm: float | None = None

    def __post_init__(self) -> None:
        self.corners = _corners(self.corners)
        if not 1 <= int(self.holes) <= 8:
            raise ValueError("a hole-board here has 1 to 8 holes a side")
        self.holes = int(self.holes)
        self.hole_diameter_frac = min(max(float(self.hole_diameter_frac), 0.01), 0.9 / self.holes)

    @classmethod
    def default_for(cls, width: int, height: int) -> HoleBoardFit:
        side = 0.8 * min(width, height)
        return cls(corners=cls._rectangle(width, height, side, side))

    @property
    def px_per_cm(self) -> float | None:
        return self.edge_px / self.side_cm if self.side_cm and self.side_cm > 0 else None

    def to_arena(self, name: str = "Hole-board", chosen: str | None = None) -> Arena:  # noqa: ARG002
        return hole_board(self.corners, holes=self.holes, hole_diameter_frac=self.hole_diameter_frac,
                          side_cm=self.side_cm or None, name=name)

    def to_dict(self) -> dict[str, Any]:
        return {"format": HB_FIT_FORMAT, "format_version": 1, "kind": self.kind,
                "corners": [list(c) for c in self.corners], "holes": self.holes,
                "hole_diameter_frac": self.hole_diameter_frac, "side_cm": self.side_cm}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HoleBoardFit:
        if data.get("format") != HB_FIT_FORMAT:
            raise ValueError("this file is not a saved hole-board fit")
        return cls(corners=data["corners"], holes=int(data.get("holes", 4)),
                   hole_diameter_frac=float(data.get("hole_diameter_frac", 0.06)), side_cm=data.get("side_cm"))


_af.FIT_CLASSES.update({"object_box": ObjectBoxFit, "three_chamber": ThreeChamberFit, "hole_board": HoleBoardFit})
_af.FIT_FORMATS.update({OB_FIT_FORMAT: "object_box", TC_FIT_FORMAT: "three_chamber", HB_FIT_FORMAT: "hole_board"})
_af.MAZE_WORDS.update({"object_box": "object-box", "three_chamber": "three-chamber", "hole_board": "hole-board"})
_af.TEST_WORDS.update({"object_box": "object test (novel object or object location)",
                       "three_chamber": "three-chamber test", "hole_board": "hole-board"})
_af.REAL_SIZE_FIELD.update({"object_box": "side_cm", "three_chamber": "length_cm", "hole_board": "side_cm"})

