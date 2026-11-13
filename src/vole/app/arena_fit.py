"""The plus-maze fit the user drags on screen: a few numbers that turn into an ``Arena``.

Plain data with no Qt, so it can be tested, saved as JSON and reused for other videos.
Directions ``left``, ``right``, ``up`` and ``down`` are before rotation; picture coordinates have
``y`` pointing down, so a positive rotation turns the maze clockwise on screen.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from vole.arena import Arena, plus_maze

ARMS = ("left", "right", "up", "down")
_DIRECTION = {"left": (-1.0, 0.0), "right": (1.0, 0.0), "up": (0.0, -1.0), "down": (0.0, 1.0)}
FIT_FORMAT = "vole-plus-maze-fit"
MIN_ARM_PX = 5.0
MIN_WIDTH_PX = 4.0

HANDLES = ("centre", "left", "right", "up", "down", "width", "rotation")


@dataclass
class PlusMazeFit:
    """A plus maze laid over the picture: centre, four arm lengths, arm width, rotation."""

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
        return {"format": FIT_FORMAT, "format_version": 1, **d}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PlusMazeFit:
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
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            raise ValueError(f"The file could not be read as a saved maze fit ({e}).") from e
        return cls.from_dict(data)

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
