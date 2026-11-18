"""The maze fit the user drags on screen: a few numbers that turn into an ``Arena``.

Templates: :class:`PlusMazeFit` (elevated plus maze), :class:`YMazeFit` (Y-maze),
:class:`CompartmentsFit` (equal compartments side by side, for tail suspension),
:class:`OpenFieldFit` and :class:`LightDarkFit` (four floor corners) and :class:`ZeroMazeFit` (a ring). All are plain data with no Qt, so they can be tested, saved as JSON and reused for other videos.
Picture coordinates have ``y`` pointing down, so a positive rotation turns the maze clockwise on
screen. For the plus maze, directions ``left``, ``right``, ``up`` and ``down`` are before rotation.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, ClassVar

from vole.arena import (
    Arena,
    barnes_maze,
    light_dark_box,
    open_field,
    place_preference,
    plus_maze,
    t_maze,
    water_maze,
    y_maze,
    zero_maze,
)

ARMS = ("left", "right", "up", "down")
_DIRECTION = {"left": (-1.0, 0.0), "right": (1.0, 0.0), "up": (0.0, -1.0), "down": (0.0, 1.0)}
FIT_FORMAT = "vole-plus-maze-fit"
MIN_ARM_PX = 5.0
MIN_WIDTH_PX = 4.0

HANDLES = ("centre", "left", "right", "up", "down", "width", "rotation")


@dataclass
class PlusMazeFit:
    """A plus maze laid over the picture: centre, four arm lengths, arm width, rotation."""

    kind: ClassVar[str] = "plus_maze"
    handle_names: ClassVar[tuple[str, ...]] = HANDLES

    centre: tuple[float, float]
    arm_width_px: float
    arm_lengths_px: dict[str, float] = field(default_factory=dict)  # keys: ARMS
    rotation_deg: float = 0.0
    open_axis: str = "horizontal"  # which pair of arms is open: "horizontal" (left/right) or "vertical"
    arm_length_cm: float | None = None  # the real length of an arm; sets the scale

    def __post_init__(self) -> None:
        self.centre = (float(self.centre[0]), float(self.centre[1]))
        lengths = {k: float(v) for k, v in self.arm_lengths_px.items()}
        missing = [a for a in ARMS if a not in lengths]
        if missing:
            fallback = sum(lengths.values()) / len(lengths) if lengths else 100.0
            for a in missing:
                lengths[a] = fallback
        self.arm_lengths_px = {a: lengths[a] for a in ARMS}
        if self.open_axis not in ("horizontal", "vertical"):
            raise ValueError("open_axis must be 'horizontal' or 'vertical'")

    # ------------------------------------------------------------------ construction
    @classmethod
    def default_for(cls, width: int, height: int) -> PlusMazeFit:
        """A starting guess that sits in the middle of a picture of this size."""
        side = min(width, height)
        return cls(centre=(width / 2.0, height / 2.0), arm_width_px=round(side * 0.07),
                   arm_lengths_px={a: round(side * 0.36) for a in ARMS}, arm_length_cm=None)

    # ------------------------------------------------------------------ conversion
    @property
    def open_arms(self) -> tuple[str, str]:
        return ("left", "right") if self.open_axis == "horizontal" else ("up", "down")

    @property
    def scale_arm_px(self) -> float:
        """The arm length in pixels the scale is taken from: the mean of the two open arms,
        whose ends are on the floor and so not stretched by perspective."""
        a, b = self.open_arms
        return (self.arm_lengths_px[a] + self.arm_lengths_px[b]) / 2.0

    @property
    def px_per_cm(self) -> float | None:
        if not self.arm_length_cm or self.arm_length_cm <= 0:
            return None
        return self.scale_arm_px / self.arm_length_cm

    def to_arena(self, name: str = "Elevated plus maze") -> Arena:
        return plus_maze(
            self.centre, arm_length_px=self.scale_arm_px, arm_width_px=self.arm_width_px,
            rotation_deg=self.rotation_deg, open_axis=self.open_axis,
            arm_length_cm=self.arm_length_cm or None, name=name,
            arm_lengths_px=dict(self.arm_lengths_px),
        )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["centre"] = list(self.centre)
        return {"format": FIT_FORMAT, "format_version": 1, "kind": self.kind, **d}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PlusMazeFit:
        if data.get("format") == Y_FIT_FORMAT:
            raise ValueError("this file is a saved Y-maze fit, not a saved plus-maze fit")
        if data.get("format") != FIT_FORMAT:
            raise ValueError("this file is not a saved plus-maze fit")
        return cls(
            centre=tuple(data["centre"]), arm_width_px=float(data["arm_width_px"]),
            arm_lengths_px=dict(data["arm_lengths_px"]), rotation_deg=float(data.get("rotation_deg", 0.0)),
            open_axis=data.get("open_axis", "horizontal"), arm_length_cm=data.get("arm_length_cm"),
        )

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.write_text(json.dumps(self.to_dict(), indent=1), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> PlusMazeFit:
        return cls.from_dict(_read_json(path))

    # ------------------------------------------------------------------ handles
    def _rot(self, x: float, y: float) -> tuple[float, float]:
        a = math.radians(self.rotation_deg)
        return x * math.cos(a) - y * math.sin(a), x * math.sin(a) + y * math.cos(a)

    def _unrot(self, x: float, y: float) -> tuple[float, float]:
        a = math.radians(-self.rotation_deg)
        return x * math.cos(a) - y * math.sin(a), x * math.sin(a) + y * math.cos(a)

    def _to_picture(self, x: float, y: float) -> tuple[float, float]:
        rx, ry = self._rot(x, y)
        return self.centre[0] + rx, self.centre[1] + ry

    @property
    def _rotation_radius(self) -> float:
        return self.arm_width_px / 2.0 + 0.45 * min(self.arm_lengths_px["right"], self.arm_lengths_px["up"])

    def handles(self) -> dict[str, tuple[float, float]]:
        """Where each drag handle sits, in picture pixels."""
        h = self.arm_width_px / 2.0
        out = {"centre": self.centre}
        for arm in ARMS:
            dx, dy = _DIRECTION[arm]
            reach = h + self.arm_lengths_px[arm]
            out[arm] = self._to_picture(dx * reach, dy * reach)
        out["width"] = self._to_picture(h + 0.5 * self.arm_lengths_px["right"], h)
        r = self._rotation_radius / math.sqrt(2.0)
        out["rotation"] = self._to_picture(r, -r)  # between the right and upper arms
        return out

    def drag(self, handle: str, x: float, y: float) -> None:
        """Move ``handle`` to picture point ``(x, y)``, changing only the parameter it controls."""
        if handle == "centre":
            self.centre = (float(x), float(y))
            return
        lx, ly = self._unrot(x - self.centre[0], y - self.centre[1])
        h = self.arm_width_px / 2.0
        if handle in ARMS:
            dx, dy = _DIRECTION[handle]
            along = lx * dx + ly * dy
            self.arm_lengths_px[handle] = max(along - h, MIN_ARM_PX)
        elif handle == "width":
            self.arm_width_px = max(2.0 * abs(ly), MIN_WIDTH_PX)
        elif handle == "rotation":
            angle = math.degrees(math.atan2(y - self.centre[1], x - self.centre[0])) + 45.0
            self.rotation_deg = (angle + 180.0) % 360.0 - 180.0
        else:
            raise ValueError(f"unknown handle {handle!r}")


def _read_json(path: str | Path) -> dict[str, Any]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ValueError(f"The file could not be read as a saved maze fit ({e}).") from e
    if not isinstance(data, dict):
        raise ValueError("this file is not a saved maze fit")
    return data


# ---------------------------------------------------------------------------- Y-maze
Y_ARMS = ("a", "b", "c")
Y_FIT_FORMAT = "vole-y-maze-fit"
Y_HANDLES = ("centre", "a", "b", "c", "width", "rotation")


@dataclass
class YMazeFit:
    """A Y-maze laid over the picture: the middle of the centre triangle, three arm lengths, the
    arm width, the rotation, and which way round the letters run.

    With rotation 0 arm A points straight up; B and C follow 120 degrees apart, clockwise on
    screen or anticlockwise. Arm lengths are measured from the edge of the centre triangle to the
    end of the arm, as in :func:`vole.arena.y_maze`.
    """

    kind: ClassVar[str] = "y_maze"
    handle_names: ClassVar[tuple[str, ...]] = Y_HANDLES

    centre: tuple[float, float]
    arm_width_px: float
    arm_lengths_px: dict[str, float] = field(default_factory=dict)  # keys: Y_ARMS
    rotation_deg: float = 0.0
    clockwise: bool = True
    arm_length_cm: float | None = None  # the real length of an arm; sets the scale

    def __post_init__(self) -> None:
        self.centre = (float(self.centre[0]), float(self.centre[1]))
        lengths = {k: float(v) for k, v in self.arm_lengths_px.items()}
        unknown = [k for k in lengths if k not in Y_ARMS]
        if unknown:
            raise ValueError("arm_lengths_px keys must be 'a', 'b' or 'c'")
        fallback = sum(lengths.values()) / len(lengths) if lengths else 100.0
        self.arm_lengths_px = {a: lengths.get(a, fallback) for a in Y_ARMS}
        self.clockwise = bool(self.clockwise)

    # ------------------------------------------------------------------ construction
    @classmethod
    def default_for(cls, width: int, height: int) -> YMazeFit:
        """A starting guess that sits in the middle of a picture of this size (arm A up)."""
        side = min(width, height)
        # arm A reaches up by about the arm length, B and C down by half of it: shift the middle
        # down a little so the whole Y is in the picture
        return cls(centre=(width / 2.0, height / 2.0 + side * 0.08), arm_width_px=round(side * 0.09),
                   arm_lengths_px={a: round(side * 0.34) for a in Y_ARMS}, arm_length_cm=None)

    # ------------------------------------------------------------------ conversion
    @property
    def scale_arm_px(self) -> float:
        """The arm length in pixels the scale is taken from: the mean of the three arms."""
        return sum(self.arm_lengths_px.values()) / 3.0

    @property
    def px_per_cm(self) -> float | None:
        if not self.arm_length_cm or self.arm_length_cm <= 0:
            return None
        return self.scale_arm_px / self.arm_length_cm

    def to_arena(self, name: str = "Y-maze") -> Arena:
        return y_maze(
            self.centre, arm_length_px=self.scale_arm_px, arm_width_px=self.arm_width_px,
            rotation_deg=self.rotation_deg, clockwise=self.clockwise,
            arm_length_cm=self.arm_length_cm or None, name=name, arm_lengths_px=dict(self.arm_lengths_px),
        )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["centre"] = list(self.centre)
        return {"format": Y_FIT_FORMAT, "format_version": 1, "kind": self.kind, **d}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> YMazeFit:
        if data.get("format") == FIT_FORMAT:
            raise ValueError("this file is a saved plus-maze fit, not a saved Y-maze fit")
        if data.get("format") != Y_FIT_FORMAT:
            raise ValueError("this file is not a saved Y-maze fit")
        return cls(
            centre=tuple(data["centre"]), arm_width_px=float(data["arm_width_px"]),
            arm_lengths_px=dict(data["arm_lengths_px"]), rotation_deg=float(data.get("rotation_deg", 0.0)),
            clockwise=bool(data.get("clockwise", True)), arm_length_cm=data.get("arm_length_cm"),
        )

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.write_text(json.dumps(self.to_dict(), indent=1), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> YMazeFit:
        return cls.from_dict(_read_json(path))

    # ------------------------------------------------------------------ the letters
    @property
    def _step(self) -> float:
        return 120.0 if self.clockwise else -120.0

    def move_letters(self) -> None:
        """Move each letter on to the next arm (A goes where B was, B where C was, C where A
        was). The outline does not move."""
        old = dict(self.arm_lengths_px)
        self.rotation_deg = _wrap(self.rotation_deg + self._step)
        self.arm_lengths_px = {"a": old["b"], "b": old["c"], "c": old["a"]}

    def reverse_letters(self) -> None:
        """Let the letters run the other way round: A stays, B and C swap arms. The outline does
        not move."""
        old = dict(self.arm_lengths_px)
        self.clockwise = not self.clockwise
        self.arm_lengths_px = {"a": old["a"], "b": old["c"], "c": old["b"]}

    # ------------------------------------------------------------------ geometry
    @property
    def _inner(self) -> float:
        """From the middle of the centre triangle to the middle of each of its sides."""
        return self.arm_width_px / 2.0 / math.sqrt(3.0)

    def direction(self, arm: str) -> tuple[float, float]:
        """Unit vector along an arm, outwards, in picture coordinates."""
        a = math.radians(self.rotation_deg + Y_ARMS.index(arm) * self._step)
        return math.sin(a), -math.cos(a)

    def arm_point(self, arm: str, along: float, across: float = 0.0) -> tuple[float, float]:
        """A point ``along`` pixels from the middle along an arm's axis and ``across`` to its side."""
        dx, dy = self.direction(arm)
        nx, ny = -dy, dx
        return (self.centre[0] + along * dx + across * nx, self.centre[1] + along * dy + across * ny)

    def letter_points(self) -> dict[str, tuple[float, float]]:
        """Where to write each arm's letter: on the arm's axis, a little beyond its middle."""
        return {k: self.arm_point(k, self._inner + 0.6 * self.arm_lengths_px[k]) for k in Y_ARMS}

    @property
    def _rotation_radius(self) -> float:
        return self.arm_width_px / 2.0 + 0.45 * min(self.arm_lengths_px.values())

    def handles(self) -> dict[str, tuple[float, float]]:
        """Where each drag handle sits, in picture pixels."""
        h = self.arm_width_px / 2.0
        out = {"centre": self.centre}
        for k in Y_ARMS:
            out[k] = self.arm_point(k, self._inner + self.arm_lengths_px[k])
        out["width"] = self.arm_point("a", self._inner + 0.5 * self.arm_lengths_px["a"], h)
        a = math.radians(self.rotation_deg + self._step / 2.0)  # between arms A and B
        r = self._rotation_radius
        out["rotation"] = (self.centre[0] + r * math.sin(a), self.centre[1] - r * math.cos(a))
        return out

    def drag(self, handle: str, x: float, y: float) -> None:
        """Move ``handle`` to picture point ``(x, y)``, changing only the parameter it controls."""
        if handle == "centre":
            self.centre = (float(x), float(y))
            return
        vx, vy = x - self.centre[0], y - self.centre[1]
        if handle in Y_ARMS:
            dx, dy = self.direction(handle)
            self.arm_lengths_px[handle] = max(vx * dx + vy * dy - self._inner, MIN_ARM_PX)
        elif handle == "width":
            dx, dy = self.direction("a")
            self.arm_width_px = max(2.0 * abs(vx * -dy + vy * dx), MIN_WIDTH_PX)
        elif handle == "rotation":
            angle = math.degrees(math.atan2(vx, -vy))  # clockwise on screen from straight up
            self.rotation_deg = _wrap(angle - self._step / 2.0)
        else:
            raise ValueError(f"unknown handle {handle!r}")


def _wrap(angle: float) -> float:
    return (angle + 180.0) % 360.0 - 180.0


# ---------------------------------------------------------------------------- compartments
C_FIT_FORMAT = "vole-compartments-fit"
C_HANDLES = ("centre", "top_left", "bottom_right", "gap")
MIN_COMPARTMENT_PX = 10.0
MAX_COMPARTMENTS = 8


@dataclass
class CompartmentsFit:
    """Equal compartments side by side (tail suspension: one mouse in each): the outer box,
    how many compartments, and the gap between neighbours (the walls). Each compartment should
    hold its mouse and nothing of the next one; its top and bottom do not matter much, but leave
    out the labels below the compartments."""

    kind: ClassVar[str] = "compartments"
    handle_names: ClassVar[tuple[str, ...]] = C_HANDLES

    left: float
    top: float
    right: float
    bottom: float
    n: int = 4
    gap_px: float = 10.0

    def __post_init__(self) -> None:
        self.left, self.right = sorted((float(self.left), float(self.right)))
        self.top, self.bottom = sorted((float(self.top), float(self.bottom)))
        self.n = int(min(max(int(self.n), 1), MAX_COMPARTMENTS))
        self.gap_px = float(max(self.gap_px, 0.0))
        self._limit_gap()

    def _limit_gap(self) -> None:
        if self.n > 1:
            most = (self.right - self.left - self.n * MIN_COMPARTMENT_PX) / (self.n - 1)
            self.gap_px = float(min(self.gap_px, max(most, 0.0)))

    @classmethod
    def default_for(cls, width: int, height: int) -> CompartmentsFit:
        return cls(left=0.15 * width, top=0.03 * height, right=0.85 * width, bottom=0.85 * height,
                   n=4, gap_px=round(0.015 * width))

    @property
    def px_per_cm(self) -> float | None:
        return None  # no scale is needed: immobility is measured in shares of the animal

    @property
    def width_px(self) -> float:
        return (self.right - self.left - self.gap_px * (self.n - 1)) / self.n

    def set_count(self, n: int) -> None:
        self.n = int(min(max(int(n), 1), MAX_COMPARTMENTS))
        self._limit_gap()

    def to_arena(self, name: str = "Compartments") -> Arena:
        from vole.tracking.compartments import even_compartments

        arena = even_compartments(self.left, self.top, self.right, self.bottom, self.n, gap=self.gap_px)
        arena.name = name
        return arena

    def to_dict(self) -> dict[str, Any]:
        return {"format": C_FIT_FORMAT, "format_version": 1, "kind": self.kind, **asdict(self)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CompartmentsFit:
        if data.get("format") != C_FIT_FORMAT:
            raise ValueError("this file is not a saved compartments fit")
        return cls(left=float(data["left"]), top=float(data["top"]), right=float(data["right"]),
                   bottom=float(data["bottom"]), n=int(data["n"]), gap_px=float(data.get("gap_px", 0.0)))

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.write_text(json.dumps(self.to_dict(), indent=1), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> CompartmentsFit:
        return cls.from_dict(_read_json(path))

    def handles(self) -> dict[str, tuple[float, float]]:
        mid_y = (self.top + self.bottom) / 2.0
        first_wall = self.left + self.width_px + self.gap_px  # right edge of the first gap
        return {"centre": ((self.left + self.right) / 2.0, mid_y), "top_left": (self.left, self.top),
                "bottom_right": (self.right, self.bottom), "gap": (first_wall, mid_y)}

    def drag(self, handle: str, x: float, y: float) -> None:
        if handle == "centre":
            cx, cy = (self.left + self.right) / 2.0, (self.top + self.bottom) / 2.0
            dx, dy = float(x) - cx, float(y) - cy
            self.left, self.right, self.top, self.bottom = (self.left + dx, self.right + dx,
                                                            self.top + dy, self.bottom + dy)
        elif handle == "top_left":
            self.left = min(float(x), self.right - self.n * MIN_COMPARTMENT_PX)
            self.top = min(float(y), self.bottom - MIN_COMPARTMENT_PX)
        elif handle == "bottom_right":
            self.right = max(float(x), self.left + self.n * MIN_COMPARTMENT_PX)
            self.bottom = max(float(y), self.top + MIN_COMPARTMENT_PX)
        elif handle == "gap":
            if self.n > 1:  # the handle sits at the right edge of the first gap
                # x = left + w + gap with n * w + (n - 1) * gap = right - left, so
                # gap = n * (x - left) - (right - left)
                self.gap_px = max(self.n * (float(x) - self.left) - (self.right - self.left), 0.0)
        else:
            raise ValueError(f"unknown handle {handle!r}")
        self._limit_gap()



# ---------------------------------------------------------------------------- four floor corners
F_HANDLES = ("centre", "tl", "tr", "br", "bl")
OF_FIT_FORMAT = "vole-open-field-fit"
LD_FIT_FORMAT = "vole-light-dark-fit"
CORNER_WORDS = {"tl": "top left", "tr": "top right", "br": "bottom right", "bl": "bottom left"}
MIN_FLOOR_AREA_PX = 400.0


def _corners(points: Any) -> list[tuple[float, float]]:
    pts = [(float(x), float(y)) for x, y in points]
    if len(pts) != 4:
        raise ValueError("a floor needs four corners")
    return pts


def _convex(pts: list[tuple[float, float]]) -> bool:
    """True if four points in this order make a convex four-sided shape of some size, going
    round clockwise on screen (top left, top right, bottom right, bottom left; y points down)."""
    crosses = []
    for i in range(4):
        (ax, ay), (bx, by), (cx, cy) = pts[i], pts[(i + 1) % 4], pts[(i + 2) % 4]
        crosses.append((bx - ax) * (cy - by) - (by - ay) * (cx - bx))
    area = 0.5 * sum(pts[i][0] * pts[(i + 1) % 4][1] - pts[(i + 1) % 4][0] * pts[i][1] for i in range(4))
    return all(c > 0 for c in crosses) and area > MIN_FLOOR_AREA_PX


@dataclass
class _FloorFit:
    """A floor given by its four corners in the picture (top left, top right, bottom right,
    bottom left of the floor), each dragged on its own so that a camera that is not straight
    overhead is followed; zones are laid out on the real floor (see :func:`vole.arena.open_field`)."""

    handle_names: ClassVar[tuple[str, ...]] = F_HANDLES

    corners: list[tuple[float, float]]

    @property
    def centre(self) -> tuple[float, float]:
        xs, ys = zip(*self.corners, strict=True)
        return sum(xs) / 4.0, sum(ys) / 4.0

    @property
    def edge_px(self) -> float:
        """The mean of the top and bottom edges in the picture, which the scale is taken from."""
        (x0, y0), (x1, y1), (x2, y2), (x3, y3) = self.corners
        return (math.hypot(x1 - x0, y1 - y0) + math.hypot(x2 - x3, y2 - y3)) / 2.0

    @staticmethod
    def _rectangle(width: int, height: int, w: float, h: float) -> list[tuple[float, float]]:
        cx, cy = width / 2.0, height / 2.0
        a, b = w / 2.0, h / 2.0
        return [(cx - a, cy - b), (cx + a, cy - b), (cx + a, cy + b), (cx - a, cy + b)]

    def handles(self) -> dict[str, tuple[float, float]]:
        return {"centre": self.centre, **dict(zip(("tl", "tr", "br", "bl"), self.corners, strict=True))}

    def drag(self, handle: str, x: float, y: float) -> None:
        """Move a corner (or, with ``centre``, the whole floor). A corner dragged so far that
        the floor would fold over itself stays where it was."""
        if handle == "centre":
            cx, cy = self.centre
            dx, dy = float(x) - cx, float(y) - cy
            self.corners = [(px + dx, py + dy) for px, py in self.corners]
            return
        if handle not in CORNER_WORDS:
            raise ValueError(f"unknown handle {handle!r}")
        k = ("tl", "tr", "br", "bl").index(handle)
        trial = list(self.corners)
        trial[k] = (float(x), float(y))
        if _convex(trial):
            self.corners = trial

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.write_text(json.dumps(self.to_dict(), indent=1), encoding="utf-8")  # type: ignore[attr-defined]
        return path


@dataclass
class OpenFieldFit(_FloorFit):
    """An open field: the four floor corners, the share of the floor area that is the centre,
    and the real length of the top edge, which sets the scale."""

    kind: ClassVar[str] = "open_field"

    centre_share: float = 0.5
    side_cm: float | None = None

    def __post_init__(self) -> None:
        self.corners = _corners(self.corners)
        if not 0.0 < float(self.centre_share) < 1.0:
            raise ValueError("the centre must hold more than 0 and less than all of the floor")
        self.centre_share = float(self.centre_share)

    @classmethod
    def default_for(cls, width: int, height: int) -> OpenFieldFit:
        side = 0.8 * min(width, height)
        return cls(corners=cls._rectangle(width, height, side, side))

    @property
    def px_per_cm(self) -> float | None:
        if not self.side_cm or self.side_cm <= 0:
            return None
        return self.edge_px / self.side_cm

    def to_arena(self, name: str = "Open field") -> Arena:
        return open_field(self.corners, centre_share=self.centre_share, side_cm=self.side_cm or None, name=name)

    def to_dict(self) -> dict[str, Any]:
        return {"format": OF_FIT_FORMAT, "format_version": 1, "kind": self.kind,
                "corners": [list(c) for c in self.corners], "centre_share": self.centre_share,
                "side_cm": self.side_cm}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OpenFieldFit:
        if data.get("format") != OF_FIT_FORMAT:
            raise ValueError("this file is not a saved open-field fit")
        return cls(corners=data["corners"], centre_share=float(data.get("centre_share", 0.5)),
                   side_cm=data.get("side_cm"))

    @classmethod
    def load(cls, path: str | Path) -> OpenFieldFit:
        return cls.from_dict(_read_json(path))


@dataclass
class LightDarkFit(_FloorFit):
    """A light/dark box: the four corners of the whole floor, which side is dark, the share of
    the floor's length the dark compartment takes (one third is usual), and the real length of
    the whole floor (left to right), which sets the scale. The ``door`` handle moves the wall
    between the compartments."""

    kind: ClassVar[str] = "light_dark"
    handle_names: ClassVar[tuple[str, ...]] = (*F_HANDLES, "door")

    dark_share: float = 1.0 / 3.0
    dark_side: str = "right"
    length_cm: float | None = None

    def __post_init__(self) -> None:
        self.corners = _corners(self.corners)
        if self.dark_side not in ("left", "right"):
            raise ValueError("dark_side must be 'left' or 'right'")
        self.dark_share = float(min(max(float(self.dark_share), 0.05), 0.95))

    @classmethod
    def default_for(cls, width: int, height: int) -> LightDarkFit:
        long_side = 0.85 * width  # a light/dark box is usually half again as long as it is wide
        return cls(corners=cls._rectangle(width, height, long_side, min(long_side / 1.5, 0.8 * height)))

    @property
    def px_per_cm(self) -> float | None:
        if not self.length_cm or self.length_cm <= 0:
            return None
        return self.edge_px / self.length_cm

    @property
    def _cut(self) -> float:
        """Where the wall between the compartments is, as a share of the floor from the left."""
        return 1.0 - self.dark_share if self.dark_side == "right" else self.dark_share

    def door_line(self) -> tuple[tuple[float, float], tuple[float, float]]:
        """The wall between the compartments in the picture, top end first (straight lines stay
        straight under perspective, and the share is taken along the top and bottom edges as
        the arena does)."""
        return self._door_at(self._cut)

    def _door_at(self, c: float) -> tuple[tuple[float, float], tuple[float, float]]:
        from vole.arena.model import _map, _unit_square_to

        h = _unit_square_to(self.corners)
        top, bottom = _map(h, [[c, 0.0], [c, 1.0]])
        return (float(top[0]), float(top[1])), (float(bottom[0]), float(bottom[1]))

    def handles(self) -> dict[str, tuple[float, float]]:
        from vole.arena.model import _map, _unit_square_to

        mid = _map(_unit_square_to(self.corners), [[self._cut, 0.5]])[0]
        return {**super().handles(), "door": (float(mid[0]), float(mid[1]))}

    def drag(self, handle: str, x: float, y: float) -> None:
        if handle != "door":
            super().drag(handle, x, y)
            return
        import cv2
        import numpy as np

        from vole.arena.model import _unit_square_to

        inv = np.linalg.inv(_unit_square_to(self.corners))
        u = cv2.perspectiveTransform(np.array([[[float(x), float(y)]]], np.float64), inv)[0, 0, 0]
        share = 1.0 - u if self.dark_side == "right" else u
        self.dark_share = float(min(max(share, 0.05), 0.95))

    def swap_sides(self) -> None:
        """The dark compartment on the other side; the wall between them stays where it is."""
        self.dark_side = "left" if self.dark_side == "right" else "right"
        self.dark_share = 1.0 - self.dark_share

    def to_arena(self, name: str = "Light/dark box") -> Arena:
        return light_dark_box(self.corners, dark_share=self.dark_share, dark_side=self.dark_side,
                              length_cm=self.length_cm or None, name=name)

    def to_dict(self) -> dict[str, Any]:
        return {"format": LD_FIT_FORMAT, "format_version": 1, "kind": self.kind,
                "corners": [list(c) for c in self.corners], "dark_share": self.dark_share,
                "dark_side": self.dark_side, "length_cm": self.length_cm}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LightDarkFit:
        if data.get("format") != LD_FIT_FORMAT:
            raise ValueError("this file is not a saved light/dark box fit")
        return cls(corners=data["corners"], dark_share=float(data.get("dark_share", 1.0 / 3.0)),
                   dark_side=data.get("dark_side", "right"), length_cm=data.get("length_cm"))

    @classmethod
    def load(cls, path: str | Path) -> LightDarkFit:
        return cls.from_dict(_read_json(path))


# ---------------------------------------------------------------------------- zero maze
Z_FIT_FORMAT = "vole-zero-maze-fit"
Z_HANDLES = ("centre", "outer", "inner", "squash", "rotation")
MIN_SQUASH, MAX_SQUASH = 0.5, 1.5


@dataclass
class ZeroMazeFit:
    """An elevated zero maze: the ring's middle, its outer radius, the track width, the turn of
    the boundaries between quarters, how much the ring is squashed top to bottom (a camera a
    little off overhead), and which pair of quarters is open: ``"horizontal"`` (left and right,
    with no turn) or ``"vertical"`` (top and bottom). The outer diameter in cm sets the scale."""

    kind: ClassVar[str] = "zero_maze"
    handle_names: ClassVar[tuple[str, ...]] = Z_HANDLES

    centre: tuple[float, float]
    outer_radius_px: float
    track_width_px: float
    rotation_deg: float = 0.0
    y_scale: float = 1.0
    open_axis: str = "horizontal"
    diameter_cm: float | None = None

    def __post_init__(self) -> None:
        self.centre = (float(self.centre[0]), float(self.centre[1]))
        self.outer_radius_px = max(float(self.outer_radius_px), 2.0 * MIN_WIDTH_PX)
        self.track_width_px = float(min(max(float(self.track_width_px), MIN_WIDTH_PX), 0.9 * self.outer_radius_px))
        self.y_scale = float(min(max(float(self.y_scale), MIN_SQUASH), MAX_SQUASH))
        if self.open_axis not in ("horizontal", "vertical"):
            raise ValueError("open_axis must be 'horizontal' or 'vertical'")

    @classmethod
    def default_for(cls, width: int, height: int) -> ZeroMazeFit:
        r = 0.42 * min(width, height)
        return cls(centre=(width / 2.0, height / 2.0), outer_radius_px=round(r), track_width_px=round(0.16 * r))

    @property
    def px_per_cm(self) -> float | None:
        if not self.diameter_cm or self.diameter_cm <= 0:
            return None
        return 2.0 * self.outer_radius_px / self.diameter_cm

    def to_arena(self, name: str = "Elevated zero maze") -> Arena:
        turn = self.rotation_deg + (90.0 if self.open_axis == "vertical" else 0.0)
        return zero_maze(self.centre, self.outer_radius_px, self.track_width_px, rotation_deg=turn,
                         y_scale=self.y_scale, outer_diameter_cm=self.diameter_cm or None, name=name)

    def swap_open(self) -> None:
        """The other pair of quarters is open; the outline does not move."""
        self.open_axis = "vertical" if self.open_axis == "horizontal" else "horizontal"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["centre"] = list(self.centre)
        return {"format": Z_FIT_FORMAT, "format_version": 1, "kind": self.kind, **d}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ZeroMazeFit:
        if data.get("format") != Z_FIT_FORMAT:
            raise ValueError("this file is not a saved zero-maze fit")
        return cls(centre=tuple(data["centre"]), outer_radius_px=float(data["outer_radius_px"]),
                   track_width_px=float(data["track_width_px"]), rotation_deg=float(data.get("rotation_deg", 0.0)),
                   y_scale=float(data.get("y_scale", 1.0)), open_axis=data.get("open_axis", "horizontal"),
                   diameter_cm=data.get("diameter_cm"))

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.write_text(json.dumps(self.to_dict(), indent=1), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> ZeroMazeFit:
        return cls.from_dict(_read_json(path))

    def ring_point(self, angle_deg: float, radius: float) -> tuple[float, float]:
        """A point at an angle (degrees clockwise on screen from the right) and a radius before
        squashing."""
        a = math.radians(angle_deg)
        return (self.centre[0] + radius * math.cos(a), self.centre[1] + radius * math.sin(a) * self.y_scale)

    def boundaries(self) -> list[tuple[tuple[float, float], tuple[float, float]]]:
        """The four lines between quarters across the track, inner end first."""
        r_in = self.outer_radius_px - self.track_width_px
        return [(self.ring_point(self.rotation_deg + 45.0 + 90.0 * k, r_in),
                 self.ring_point(self.rotation_deg + 45.0 + 90.0 * k, self.outer_radius_px)) for k in range(4)]

    def handles(self) -> dict[str, tuple[float, float]]:
        r_out, r_in = self.outer_radius_px, self.outer_radius_px - self.track_width_px
        return {"centre": self.centre, "outer": self.ring_point(0.0, r_out), "inner": self.ring_point(0.0, r_in),
                "squash": self.ring_point(90.0, r_out),
                "rotation": self.ring_point(self.rotation_deg + 45.0, r_out + max(0.12 * r_out, 12.0))}

    def drag(self, handle: str, x: float, y: float) -> None:
        if handle == "centre":
            self.centre = (float(x), float(y))
            return
        dx, dy = float(x) - self.centre[0], (float(y) - self.centre[1]) / self.y_scale
        if handle == "outer":
            self.outer_radius_px = float(max(math.hypot(dx, dy), self.track_width_px / 0.9, 2.0 * MIN_WIDTH_PX))
        elif handle == "inner":
            w = self.outer_radius_px - math.hypot(dx, dy)
            self.track_width_px = float(min(max(w, MIN_WIDTH_PX), 0.9 * self.outer_radius_px))
        elif handle == "squash":
            ys = (float(y) - self.centre[1]) / self.outer_radius_px
            self.y_scale = float(min(max(ys, MIN_SQUASH), MAX_SQUASH))
        elif handle == "rotation":
            angle = math.degrees(math.atan2(dy, dx)) - 45.0
            # with open and closed fixed, the quarters repeat every 180 degrees: keep it near 0
            self.rotation_deg = (angle + 90.0) % 180.0 - 90.0
        else:
            raise ValueError(f"unknown handle {handle!r}")


# ---------------------------------------------------------------------------- water maze
W_FIT_FORMAT = "vole-water-maze-fit"
W_HANDLES = ("centre", "edge", "platform")
PROVISIONAL_POOL_CM = 120.0  # only to draw the platform's zones before the real diameter is entered


@dataclass
class WaterMazeFit:
    """A water maze: the pool's middle and its radius (to the water's edge), and where the platform
    is (or was, for a probe trial). Moving the middle moves the whole pool with its platform. The
    real diameter sets the scale; the platform's size, the zone around it and the band along the
    wall are in cm. Until the diameter is entered the zones are drawn for a 120 cm pool and the
    arena has no scale (running needs one)."""

    kind: ClassVar[str] = "water_maze"
    handle_names: ClassVar[tuple[str, ...]] = W_HANDLES

    centre: tuple[float, float]
    radius_px: float
    platform: tuple[float, float]
    diameter_cm: float | None = None
    platform_diameter_cm: float = 10.0
    near_platform_cm: float = 20.0
    wall_band_cm: float = 15.0

    def __post_init__(self) -> None:
        self.centre = (float(self.centre[0]), float(self.centre[1]))
        self.radius_px = max(float(self.radius_px), 4.0 * MIN_WIDTH_PX)
        self.platform = self._inside(float(self.platform[0]), float(self.platform[1]))

    def _inside(self, x: float, y: float) -> tuple[float, float]:
        """A point kept inside the pool (the platform cannot be at or beyond the edge)."""
        dx, dy = x - self.centre[0], y - self.centre[1]
        r = math.hypot(dx, dy)
        limit = 0.95 * self.radius_px
        if r > limit:
            dx, dy = dx * limit / r, dy * limit / r
        return (self.centre[0] + dx, self.centre[1] + dy)

    @classmethod
    def default_for(cls, width: int, height: int) -> WaterMazeFit:
        r = 0.45 * min(width, height)
        c = (width / 2.0, height / 2.0)
        return cls(centre=c, radius_px=round(r), platform=(c[0] + 0.5 * r, c[1]))

    @property
    def px_per_cm(self) -> float | None:
        if not self.diameter_cm or self.diameter_cm <= 0:
            return None
        return 2.0 * self.radius_px / self.diameter_cm

    def to_arena(self, name: str = "Water maze") -> Arena:
        diameter = self.diameter_cm if self.diameter_cm and self.diameter_cm > 0 else PROVISIONAL_POOL_CM
        band = min(self.wall_band_cm, 0.45 * diameter)  # never wider than the pool allows
        arena = water_maze(self.centre, self.radius_px, self.platform, pool_diameter_cm=diameter,
                           platform_diameter_cm=self.platform_diameter_cm, near_platform_cm=self.near_platform_cm,
                           wall_band_cm=band, name=name)
        if not (self.diameter_cm and self.diameter_cm > 0):
            arena.px_per_cm = None
        return arena

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["centre"], d["platform"] = list(self.centre), list(self.platform)
        return {"format": W_FIT_FORMAT, "format_version": 1, "kind": self.kind, **d}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WaterMazeFit:
        if data.get("format") != W_FIT_FORMAT:
            raise ValueError("this file is not a saved water-maze fit")
        return cls(centre=tuple(data["centre"]), radius_px=float(data["radius_px"]),
                   platform=tuple(data["platform"]), diameter_cm=data.get("diameter_cm"),
                   platform_diameter_cm=float(data.get("platform_diameter_cm", 10.0)),
                   near_platform_cm=float(data.get("near_platform_cm", 20.0)),
                   wall_band_cm=float(data.get("wall_band_cm", 15.0)))

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.write_text(json.dumps(self.to_dict(), indent=1), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> WaterMazeFit:
        return cls.from_dict(_read_json(path))

    def handles(self) -> dict[str, tuple[float, float]]:
        return {"centre": self.centre, "edge": (self.centre[0] + self.radius_px, self.centre[1]),
                "platform": self.platform}

    def drag(self, handle: str, x: float, y: float) -> None:
        if handle == "centre":
            dx, dy = float(x) - self.centre[0], float(y) - self.centre[1]
            self.centre = (float(x), float(y))
            self.platform = (self.platform[0] + dx, self.platform[1] + dy)
        elif handle == "edge":
            self.radius_px = float(max(math.hypot(float(x) - self.centre[0], float(y) - self.centre[1]),
                                       4.0 * MIN_WIDTH_PX))
            self.platform = self._inside(*self.platform)
        elif handle == "platform":
            self.platform = self._inside(float(x), float(y))
        else:
            raise ValueError(f"unknown handle {handle!r}")


# ---------------------------------------------------------------- place preference
P_FIT_FORMAT = "vole-place-preference-fit"
MIN_CENTRE_SHARE = 0.04  # a narrower centre is taken as no centre: a box of two compartments


@dataclass
class PlacePrefFit(_FloorFit):
    """A conditioned place-preference box: the four corners of the whole floor, where the walls
    between the compartments stand (shares of the floor's length from the left; equal for a box of
    two compartments), and the real length of the whole floor, which sets the scale. The ``door``
    handles move the walls. Which side is paired with the drug is said per video, not here."""

    kind: ClassVar[str] = "place_preference"

    left_cut: float = 0.4
    right_cut: float = 0.6
    length_cm: float | None = None

    def __post_init__(self) -> None:
        self.corners = _corners(self.corners)
        a, b = sorted((float(self.left_cut), float(self.right_cut)))
        a, b = min(max(a, 0.05), 0.95), min(max(b, 0.05), 0.95)
        if b - a < MIN_CENTRE_SHARE:
            a = b = (a + b) / 2.0
        self.left_cut, self.right_cut = a, b

    @property
    def compartments(self) -> int:
        return 3 if self.right_cut > self.left_cut else 2

    @property
    def handle_names(self) -> tuple[str, ...]:  # type: ignore[override]
        return (*F_HANDLES, "door_l", "door_r") if self.compartments == 3 else (*F_HANDLES, "door")

    def set_compartments(self, n: int) -> None:
        """Two compartments (one wall, in the middle of the centre there was) or three (a centre
        a fifth of the length, around the wall there was)."""
        mid = (self.left_cut + self.right_cut) / 2.0
        if n == 2:
            self.left_cut = self.right_cut = mid
        elif n == 3 and self.compartments == 2:
            mid = min(max(mid, 0.15), 0.85)
            self.left_cut, self.right_cut = mid - 0.1, mid + 0.1
        elif n not in (2, 3):
            raise ValueError("a place-preference box has two or three compartments")

    @classmethod
    def default_for(cls, width: int, height: int) -> PlacePrefFit:
        long_side = 0.85 * width  # a three-compartment box is usually two to three times as long as wide
        return cls(corners=cls._rectangle(width, height, long_side, min(long_side / 2.2, 0.8 * height)))

    @property
    def px_per_cm(self) -> float | None:
        if not self.length_cm or self.length_cm <= 0:
            return None
        return self.edge_px / self.length_cm

    def _at(self, u: float, v: float) -> tuple[float, float]:
        from vole.arena.model import _map, _unit_square_to

        x, y = _map(_unit_square_to(self.corners), [[u, v]])[0]
        return float(x), float(y)

    def wall_lines(self) -> list[tuple[tuple[float, float], tuple[float, float]]]:
        """The walls between compartments in the picture, top end first."""
        cuts = sorted({self.left_cut, self.right_cut})
        return [(self._at(c, 0.0), self._at(c, 1.0)) for c in cuts]

    def handles(self) -> dict[str, tuple[float, float]]:
        out = super().handles()
        if self.compartments == 3:
            out["door_l"] = self._at(self.left_cut, 0.5)
            out["door_r"] = self._at(self.right_cut, 0.5)
        else:
            out["door"] = self._at(self.left_cut, 0.5)
        return out

    def drag(self, handle: str, x: float, y: float) -> None:
        if handle not in ("door", "door_l", "door_r"):
            super().drag(handle, x, y)
            return
        import cv2
        import numpy as np

        from vole.arena.model import _unit_square_to

        inv = np.linalg.inv(_unit_square_to(self.corners))
        u = float(cv2.perspectiveTransform(np.array([[[float(x), float(y)]]], np.float64), inv)[0, 0, 0])
        u = min(max(u, 0.05), 0.95)
        if handle == "door":
            self.left_cut = self.right_cut = u
        elif handle == "door_l":
            self.left_cut = min(u, self.right_cut - MIN_CENTRE_SHARE)
        else:
            self.right_cut = max(u, self.left_cut + MIN_CENTRE_SHARE)
        self.left_cut, self.right_cut = max(self.left_cut, 0.05), min(self.right_cut, 0.95)

    def to_arena(self, name: str = "Place-preference box", paired_side: str | None = None) -> Arena:
        return place_preference(self.corners, cuts=(self.left_cut, self.right_cut),
                                length_cm=self.length_cm or None, paired_side=paired_side or None, name=name)

    def to_dict(self) -> dict[str, Any]:
        return {"format": P_FIT_FORMAT, "format_version": 1, "kind": self.kind,
                "corners": [list(c) for c in self.corners], "left_cut": self.left_cut,
                "right_cut": self.right_cut, "length_cm": self.length_cm}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PlacePrefFit:
        if data.get("format") != P_FIT_FORMAT:
            raise ValueError("this file is not a saved place-preference fit")
        return cls(corners=data["corners"], left_cut=float(data.get("left_cut", 0.4)),
                   right_cut=float(data.get("right_cut", 0.6)), length_cm=data.get("length_cm"))

    @classmethod
    def load(cls, path: str | Path) -> PlacePrefFit:
        return cls.from_dict(_read_json(path))


# ---------------------------------------------------------------- Barnes maze
B_FIT_FORMAT = "vole-barnes-maze-fit"
B_HANDLES = ("centre", "edge", "target")
PROVISIONAL_TABLE_CM = 122.0  # only to draw the target hole's zone before the real diameter is entered


@dataclass
class BarnesFit:
    """A Barnes maze: the table's middle and its radius (to the outer edge), and the middle of the
    target hole (the one with the escape tunnel, or where it was for a probe). Moving the middle
    moves the table with its target. The real diameter sets the scale."""

    kind: ClassVar[str] = "barnes_maze"
    handle_names: ClassVar[tuple[str, ...]] = B_HANDLES

    centre: tuple[float, float]
    radius_px: float
    target: tuple[float, float]
    diameter_cm: float | None = None
    target_zone_cm: float = 5.0
    holes: int = 0  # holes around the table, laid out from the target hole (0: not laid out, no errors)
    hole_diameter_cm: float = 5.0

    def __post_init__(self) -> None:
        self.centre = (float(self.centre[0]), float(self.centre[1]))
        self.holes = int(self.holes)
        self.radius_px = max(float(self.radius_px), 4.0 * MIN_WIDTH_PX)
        self.target = self._inside(float(self.target[0]), float(self.target[1]))

    def _inside(self, x: float, y: float) -> tuple[float, float]:
        dx, dy = x - self.centre[0], y - self.centre[1]
        r = math.hypot(dx, dy)
        limit = 0.97 * self.radius_px
        if r > limit:
            dx, dy = dx * limit / r, dy * limit / r
        return (self.centre[0] + dx, self.centre[1] + dy)

    @classmethod
    def default_for(cls, width: int, height: int) -> BarnesFit:
        r = 0.45 * min(width, height)
        c = (width / 2.0, height / 2.0)
        return cls(centre=c, radius_px=round(r), target=(c[0] + 0.9 * r, c[1]))

    @property
    def px_per_cm(self) -> float | None:
        if not self.diameter_cm or self.diameter_cm <= 0:
            return None
        return 2.0 * self.radius_px / self.diameter_cm

    def to_arena(self, name: str = "Barnes maze") -> Arena:
        diameter = self.diameter_cm if self.diameter_cm and self.diameter_cm > 0 else PROVISIONAL_TABLE_CM
        zone = min(self.target_zone_cm, 0.2 * diameter)
        hole_cm = self.hole_diameter_cm
        if self.holes:  # holes too big to fit that many around the table are made to fit
            ring_cm = math.hypot(self.target[0] - self.centre[0], self.target[1] - self.centre[1]) * diameter / (
                2.0 * self.radius_px)
            hole_cm = min(hole_cm, 0.9 * 2 * math.pi * ring_cm / self.holes)
        arena = barnes_maze(self.centre, self.radius_px, self.target, diameter_cm=diameter, target_zone_cm=zone,
                            name=name, holes=self.holes, hole_diameter_cm=hole_cm)
        if not (self.diameter_cm and self.diameter_cm > 0):
            arena.px_per_cm = None
        return arena

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["centre"], d["target"] = list(self.centre), list(self.target)
        return {"format": B_FIT_FORMAT, "format_version": 1, "kind": self.kind, **d}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BarnesFit:
        if data.get("format") != B_FIT_FORMAT:
            raise ValueError("this file is not a saved Barnes maze fit")
        return cls(centre=tuple(data["centre"]), radius_px=float(data["radius_px"]), target=tuple(data["target"]),
                   diameter_cm=data.get("diameter_cm"), target_zone_cm=float(data.get("target_zone_cm", 5.0)),
                   holes=int(data.get("holes", 0)), hole_diameter_cm=float(data.get("hole_diameter_cm", 5.0)))

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.write_text(json.dumps(self.to_dict(), indent=1), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> BarnesFit:
        return cls.from_dict(_read_json(path))

    def handles(self) -> dict[str, tuple[float, float]]:
        return {"centre": self.centre, "edge": (self.centre[0] - self.radius_px, self.centre[1]),
                "target": self.target}

    def drag(self, handle: str, x: float, y: float) -> None:
        if handle == "centre":
            dx, dy = float(x) - self.centre[0], float(y) - self.centre[1]
            self.centre = (float(x), float(y))
            self.target = (self.target[0] + dx, self.target[1] + dy)
        elif handle == "edge":
            self.radius_px = float(max(math.hypot(float(x) - self.centre[0], float(y) - self.centre[1]),
                                       4.0 * MIN_WIDTH_PX))
            self.target = self._inside(*self.target)
        elif handle == "target":
            self.target = self._inside(float(x), float(y))
        else:
            raise ValueError(f"unknown handle {handle!r}")


# ---------------------------------------------------------------- T-maze
T_FIT_FORMAT = "vole-t-maze-fit"
T_HANDLES = ("centre", "left", "right", "down", "width", "rotation")


@dataclass
class TMazeFit(PlusMazeFit):
    """A T-maze laid over the picture: the junction, the two goal arms (``left``, ``right``) and the
    start arm (``down``) before rotation, the arm width and the rotation. The real length of a goal
    arm sets the scale (the mean of the two in the picture)."""

    kind: ClassVar[str] = "t_maze"
    handle_names: ClassVar[tuple[str, ...]] = T_HANDLES

    @classmethod
    def default_for(cls, width: int, height: int) -> TMazeFit:
        side = min(width, height)
        return cls(centre=(width / 2.0, height * 0.3), arm_width_px=round(side * 0.08),
                   arm_lengths_px={"left": round(side * 0.36), "right": round(side * 0.36),
                                   "up": round(side * 0.36), "down": round(side * 0.5)})

    @property
    def open_arms(self) -> tuple[str, str]:
        return ("left", "right")  # the goal arms: the scale is taken from them

    def to_arena(self, name: str = "T-maze") -> Arena:
        return t_maze(self.centre, {a: self.arm_lengths_px[a] for a in ("left", "right", "down")},
                      self.arm_width_px, rotation_deg=self.rotation_deg,
                      arm_length_cm=self.arm_length_cm or None, name=name)

    def handles(self) -> dict[str, tuple[float, float]]:
        out = super().handles()
        out.pop("up", None)
        return out

    def drag(self, handle: str, x: float, y: float) -> None:
        if handle == "up":
            raise ValueError("a T-maze has no arm going up")
        super().drag(handle, x, y)

    def to_dict(self) -> dict[str, Any]:
        return {"format": T_FIT_FORMAT, "format_version": 1, "kind": self.kind, "centre": list(self.centre),
                "arm_width_px": self.arm_width_px, "arm_lengths_px": dict(self.arm_lengths_px),
                "rotation_deg": self.rotation_deg, "arm_length_cm": self.arm_length_cm}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TMazeFit:
        if data.get("format") != T_FIT_FORMAT:
            raise ValueError("this file is not a saved T-maze fit")
        return cls(centre=tuple(data["centre"]), arm_width_px=float(data["arm_width_px"]),
                   arm_lengths_px=dict(data["arm_lengths_px"]), rotation_deg=float(data.get("rotation_deg", 0.0)),
                   arm_length_cm=data.get("arm_length_cm"))

    @classmethod
    def load(cls, path: str | Path) -> TMazeFit:
        return cls.from_dict(_read_json(path))


# ---------------------------------------------------------------- a test the user built
C_DRAWN_FORMAT = "vole-drawn-zones-fit"
FLOOR = "elsewhere"  # vole.measures.builder.FLOOR_ZONE: the whole floor, and the rest of it


@dataclass
class CustomFit:
    """Zones drawn by the user for a test built in the test builder: the outline of the whole floor
    (the zone ``elsewhere``, the rest of the floor), one polygon per named zone, clicked corner by
    corner, and a scale line between two points whose real length is given. Every corner is a
    handle; ``centre`` moves the whole drawing. ``selected`` is the zone a click adds a corner to."""

    kind: ClassVar[str] = "custom"

    floor: list[tuple[float, float]]
    zone_names: list[str]
    zones: dict[str, list[tuple[float, float]]] = field(default_factory=dict)
    scale_a: tuple[float, float] = (0.0, 0.0)
    scale_b: tuple[float, float] = (100.0, 0.0)
    scale_cm: float | None = None
    selected: str = ""

    def __post_init__(self) -> None:
        self.floor = [(float(x), float(y)) for x, y in self.floor]
        self.zone_names = list(self.zone_names)
        self.zones = {n: [(float(x), float(y)) for x, y in self.zones.get(n, [])] for n in self.zone_names}
        self.scale_a = (float(self.scale_a[0]), float(self.scale_a[1]))
        self.scale_b = (float(self.scale_b[0]), float(self.scale_b[1]))
        if self.selected and self.selected not in (*self.zone_names, FLOOR):
            self.selected = ""

    @classmethod
    def default_for(cls, width: int, height: int, zone_names: list[str] | None = None) -> CustomFit:
        """The whole floor as a rectangle in the middle of the picture, no zone drawn yet, and the
        scale line along the floor's top edge."""
        w, h = 0.8 * width, 0.8 * height
        x0, y0 = (width - w) / 2.0, (height - h) / 2.0
        floor = [(x0, y0), (x0 + w, y0), (x0 + w, y0 + h), (x0, y0 + h)]
        names = list(zone_names or [])
        return cls(floor=floor, zone_names=names, scale_a=(x0, y0 - 12.0), scale_b=(x0 + w, y0 - 12.0),
                   selected=names[0] if names else "")

    def for_zones(self, zone_names: list[str]) -> CustomFit:
        """The same drawing for another list of zones: zones kept by name, new ones empty."""
        return CustomFit(floor=list(self.floor), zone_names=list(zone_names),
                         zones={n: list(self.zones.get(n, [])) for n in zone_names}, scale_a=self.scale_a,
                         scale_b=self.scale_b, scale_cm=self.scale_cm,
                         selected=self.selected if self.selected in zone_names else (zone_names[0] if zone_names else ""))

    # ------------------------------------------------------------------ scale and state
    @property
    def scale_px(self) -> float:
        return math.hypot(self.scale_b[0] - self.scale_a[0], self.scale_b[1] - self.scale_a[1])

    @property
    def px_per_cm(self) -> float | None:
        if not self.scale_cm or self.scale_cm <= 0 or self.scale_px < 1.0:
            return None
        return self.scale_px / self.scale_cm

    def missing(self) -> list[str]:
        """Zones (and the floor) not drawn yet: fewer than three corners."""
        out = [] if len(self.floor) >= 3 else [FLOOR]
        return out + [n for n in self.zone_names if len(self.zones.get(n, [])) < 3]

    def outside_floor(self, min_share: float = 0.05) -> dict[str, float]:
        """Drawn zones that lie partly off the floor outline, with the share of each that does (at
        least ``min_share``). The animal is only looked for on the floor, so such a part of a zone can
        never be visited; usually a corner was put in the wrong place."""
        import cv2
        import numpy as np

        if len(self.floor) < 3:
            return {}
        drawn = {n: p for n, p in self.zones.items() if len(p) >= 3}
        if not drawn:
            return {}
        pts = np.array([q for p in [self.floor, *drawn.values()] for q in p], float)
        x0, y0 = np.floor(pts.min(axis=0)) - 1
        x1, y1 = np.ceil(pts.max(axis=0)) + 1
        step = max(1.0, max(x1 - x0, y1 - y0) / 800.0)  # at most about 800 x 800 cells
        shape = (int((y1 - y0) / step) + 1, int((x1 - x0) / step) + 1)

        def mask(poly):  # noqa: ANN001, ANN202
            m = np.zeros(shape, np.uint8)
            q = np.round((np.asarray(poly, float) - (x0, y0)) / step).astype(np.int32)
            cv2.fillPoly(m, [q], 1)
            return m > 0

        floor = mask(self.floor)
        out = {}
        for n, p in drawn.items():
            z = mask(p)
            area = int(z.sum())
            if area:
                share = float((z & ~floor).sum()) / area
                if share >= min_share:
                    out[n] = share
        return out

    def to_arena(self, name: str = "Drawn zones") -> Arena:
        """The drawn zones as an arena; zones not drawn yet are left out (``missing`` says which)."""
        zones = {n: self.zones[n] for n in self.zone_names if len(self.zones.get(n, [])) >= 3}
        if len(self.floor) >= 3:
            zones[FLOOR] = list(self.floor)
        if not zones:  # nothing drawn: a stand-in so that the picture can still be drawn
            zones = {FLOOR: [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)]}
        return Arena(name=name, zones=zones, px_per_cm=self.px_per_cm, kind="custom",
                     background=FLOOR if FLOOR in zones else "")

    # ------------------------------------------------------------------ editing
    def _points(self, zone: str) -> list[tuple[float, float]]:
        if zone == FLOOR:
            return self.floor
        if zone not in self.zones:
            raise ValueError(f"no zone called {zone!r}")
        return self.zones[zone]

    def click(self, x: float, y: float) -> bool:
        """Add a corner to the selected zone. False if no zone is selected."""
        if not self.selected:
            return False
        self._points(self.selected).append((float(x), float(y)))
        return True

    def undo_point(self, zone: str | None = None) -> None:
        pts = self._points(zone or self.selected)
        if pts:
            pts.pop()

    def clear(self, zone: str | None = None) -> None:
        self._points(zone or self.selected).clear()

    @property
    def handle_names(self) -> tuple[str, ...]:
        return tuple(self.handles())

    def handles(self) -> dict[str, tuple[float, float]]:
        out: dict[str, tuple[float, float]] = {}
        if self.floor:
            xs, ys = zip(*self.floor, strict=True)
            out["centre"] = (sum(xs) / len(xs), sum(ys) / len(ys))
        for i, p in enumerate(self.floor):
            out[f"{FLOOR}:{i}"] = p
        for n in self.zone_names:
            for i, p in enumerate(self.zones.get(n, [])):
                out[f"{n}:{i}"] = p
        out["scale_a"], out["scale_b"] = self.scale_a, self.scale_b
        return out

    def drag(self, handle: str, x: float, y: float) -> None:
        x, y = float(x), float(y)
        if handle == "centre":
            cx, cy = self.handles()["centre"]
            dx, dy = x - cx, y - cy
            move = lambda pts: [(px + dx, py + dy) for px, py in pts]  # noqa: E731
            self.floor = move(self.floor)
            self.zones = {n: move(p) for n, p in self.zones.items()}
            self.scale_a, self.scale_b = (self.scale_a[0] + dx, self.scale_a[1] + dy), (self.scale_b[0] + dx,
                                                                                        self.scale_b[1] + dy)
        elif handle == "scale_a":
            self.scale_a = (x, y)
        elif handle == "scale_b":
            self.scale_b = (x, y)
        elif ":" in handle:
            zone, _, k = handle.rpartition(":")
            pts = self._points(zone)
            i = int(k)
            if not 0 <= i < len(pts):
                raise ValueError(f"unknown handle {handle!r}")
            pts[i] = (x, y)
        else:
            raise ValueError(f"unknown handle {handle!r}")

    # ------------------------------------------------------------------ files
    def to_dict(self) -> dict[str, Any]:
        return {"format": C_DRAWN_FORMAT, "format_version": 1, "kind": self.kind,
                "floor": [list(p) for p in self.floor], "zone_names": list(self.zone_names),
                "zones": {n: [list(p) for p in pts] for n, pts in self.zones.items()},
                "scale_a": list(self.scale_a), "scale_b": list(self.scale_b), "scale_cm": self.scale_cm,
                "selected": self.selected}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CustomFit:
        if data.get("format") != C_DRAWN_FORMAT:
            raise ValueError("this file is not a saved drawing of zones")
        return cls(floor=[tuple(p) for p in data["floor"]], zone_names=list(data.get("zone_names", [])),
                   zones={n: [tuple(p) for p in pts] for n, pts in data.get("zones", {}).items()},
                   scale_a=tuple(data.get("scale_a", (0, 0))), scale_b=tuple(data.get("scale_b", (100, 0))),
                   scale_cm=data.get("scale_cm"), selected=data.get("selected", ""))

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.write_text(json.dumps(self.to_dict(), indent=1), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> CustomFit:
        return cls.from_dict(_read_json(path))


MazeFit = PlusMazeFit | YMazeFit | CompartmentsFit | OpenFieldFit | LightDarkFit | ZeroMazeFit | WaterMazeFit | PlacePrefFit | BarnesFit | TMazeFit | CustomFit
FIT_CLASSES: dict[str, type] = {"plus_maze": PlusMazeFit, "y_maze": YMazeFit, "compartments": CompartmentsFit,
                                "open_field": OpenFieldFit, "light_dark": LightDarkFit, "zero_maze": ZeroMazeFit,
                                "water_maze": WaterMazeFit, "place_preference": PlacePrefFit,
                                "barnes_maze": BarnesFit, "t_maze": TMazeFit,
                                "custom": CustomFit}
FIT_FORMATS = {FIT_FORMAT: "plus_maze", Y_FIT_FORMAT: "y_maze", C_FIT_FORMAT: "compartments",
               OF_FIT_FORMAT: "open_field", LD_FIT_FORMAT: "light_dark", Z_FIT_FORMAT: "zero_maze",
               W_FIT_FORMAT: "water_maze", P_FIT_FORMAT: "place_preference",
               B_FIT_FORMAT: "barnes_maze", T_FIT_FORMAT: "t_maze",
               C_DRAWN_FORMAT: "custom"}
MAZE_WORDS = {"plus_maze": "plus-maze", "y_maze": "Y-maze", "compartments": "compartments",
              "open_field": "open-field", "light_dark": "light/dark box", "zero_maze": "zero-maze",
              "water_maze": "water-maze", "place_preference": "place-preference",
              "barnes_maze": "Barnes maze", "t_maze": "T-maze", "custom": "drawn zones"}
TEST_WORDS = {"plus_maze": "elevated plus maze", "y_maze": "Y-maze", "compartments": "tail suspension",
              "open_field": "open field", "light_dark": "light/dark box", "zero_maze": "elevated zero maze",
              "water_maze": "water maze", "place_preference": "place-preference box",
              "barnes_maze": "Barnes maze", "t_maze": "T-maze", "custom": "test you built"}


# the field holding the real size that sets the scale, and how the size is shown on screen
REAL_SIZE_FIELD = {"plus_maze": "arm_length_cm", "y_maze": "arm_length_cm", "open_field": "side_cm",
                   "light_dark": "length_cm", "zero_maze": "diameter_cm", "water_maze": "diameter_cm",
                   "place_preference": "length_cm", "barnes_maze": "diameter_cm",
                   "t_maze": "arm_length_cm", "custom": "scale_cm"}


def scale_px(fit: MazeFit) -> float:
    """The length in the picture that the real size is compared with, in pixels."""
    if isinstance(fit, (PlusMazeFit, YMazeFit)):
        return fit.scale_arm_px
    if isinstance(fit, _FloorFit):
        return fit.edge_px
    if isinstance(fit, ZeroMazeFit):
        return 2.0 * fit.outer_radius_px
    if isinstance(fit, CustomFit):
        return fit.scale_px
    if isinstance(fit, (WaterMazeFit, BarnesFit)):
        return 2.0 * fit.radius_px
    return 0.0


def fit_from_dict(data: dict[str, Any]) -> MazeFit:
    """A fit of any kind from its saved form (its ``format`` says which)."""
    kind = FIT_FORMATS.get(data.get("format"))
    if kind is None:
        raise ValueError("This is not a saved maze fit.")
    return FIT_CLASSES[kind].from_dict(data)


def default_fit(kind: str, width: int, height: int) -> MazeFit:
    """The starting fit of a maze of this kind for a picture of this size."""
    return FIT_CLASSES[kind].default_for(width, height)


def load_fit(path: str | Path, expected_kind: str | None = None) -> MazeFit:
    """A saved fit of either maze. With ``expected_kind``, a fit for the other maze is refused
    with words that say so. Raises ``ValueError``."""
    data = _read_json(path)
    kind = FIT_FORMATS.get(data.get("format"))
    if kind is None:
        raise ValueError("This file is not a saved maze fit.")
    if expected_kind is not None and kind != expected_kind:
        raise ValueError(f"This file is a saved {MAZE_WORDS[kind]} fit, but the test chosen in the Assay step "
                         f"is the {TEST_WORDS[expected_kind]}. Choose a {MAZE_WORDS[expected_kind]} "
                         "fit, or change the test in the Assay step first.")
    try:
        return FIT_CLASSES[kind].from_dict(data)
    except (KeyError, TypeError) as e:
        raise ValueError(f"This maze fit file is incomplete (missing {e}).") from e


# Tests explored with the nose (milestone 5); defined in their own module, registered here.
from .arena_fit_objects import (  # noqa: E402
    HB_FIT_FORMAT,
    OB_FIT_FORMAT,
    TC_FIT_FORMAT,
    HoleBoardFit,
    ObjectBoxFit,
    ThreeChamberFit,
)

FIT_CLASSES.update({"object_box": ObjectBoxFit, "three_chamber": ThreeChamberFit, "hole_board": HoleBoardFit})
FIT_FORMATS.update({OB_FIT_FORMAT: "object_box", TC_FIT_FORMAT: "three_chamber", HB_FIT_FORMAT: "hole_board"})
MAZE_WORDS.update({"object_box": "object-box", "three_chamber": "three-chamber", "hole_board": "hole-board"})
TEST_WORDS.update({"object_box": "object test (novel object or object location)",
                   "three_chamber": "three-chamber test", "hole_board": "hole-board"})
REAL_SIZE_FIELD.update({"object_box": "side_cm", "three_chamber": "length_cm", "hole_board": "side_cm"})

