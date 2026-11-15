"""The maze fit the user drags on screen: a few numbers that turn into an ``Arena``.

Three templates: :class:`PlusMazeFit` (elevated plus maze), :class:`YMazeFit` (Y-maze) and
:class:`CompartmentsFit` (equal compartments side by side, for tail suspension). All are plain data with no Qt, so they can be tested, saved as JSON and reused for other videos.
Picture coordinates have ``y`` pointing down, so a positive rotation turns the maze clockwise on
screen. For the plus maze, directions ``left``, ``right``, ``up`` and ``down`` are before rotation.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, ClassVar

from vole.arena import Arena, plus_maze, y_maze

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


MazeFit = PlusMazeFit | YMazeFit | CompartmentsFit
FIT_CLASSES: dict[str, type] = {"plus_maze": PlusMazeFit, "y_maze": YMazeFit, "compartments": CompartmentsFit}
MAZE_WORDS = {"plus_maze": "plus-maze", "y_maze": "Y-maze", "compartments": "compartments"}
TEST_WORDS = {"plus_maze": "elevated plus maze", "y_maze": "Y-maze", "compartments": "tail suspension"}


def default_fit(kind: str, width: int, height: int) -> MazeFit:
    """The starting fit of a maze of this kind for a picture of this size."""
    return FIT_CLASSES[kind].default_for(width, height)


def load_fit(path: str | Path, expected_kind: str | None = None) -> MazeFit:
    """A saved fit of either maze. With ``expected_kind``, a fit for the other maze is refused
    with words that say so. Raises ``ValueError``."""
    data = _read_json(path)
    kinds = {FIT_FORMAT: "plus_maze", Y_FIT_FORMAT: "y_maze", C_FIT_FORMAT: "compartments"}
    kind = kinds.get(data.get("format"))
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
