"""Plain descriptions of a synthetic video: arena, animals, recording conditions.

A :class:`Scenario` holds everything needed to reproduce a video exactly. All positions given in
pixels use the conventions of :mod:`vole.tracks.model` (``x`` right, ``y`` down, ``(0, 0)`` the
centre of the top-left pixel). Sizes that belong to the animal are given in centimetres and
converted with the arena's ``px_per_cm``.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import cv2
import numpy as np

Point = tuple[float, float]
Polygon = tuple[Point, ...]
Segment = tuple[Point, Point]

ARENA_KINDS = ("open_field", "plus_maze", "y_maze", "zero_maze", "light_dark", "water_maze", "place_preference",
               "barnes_maze", "t_maze", "custom")


def _polygon(points: Any) -> Polygon:
    arr = np.asarray(points, np.float64).reshape(-1, 2)
    if len(arr) < 3:
        raise ValueError("a polygon needs at least three corners")
    return tuple((float(x), float(y)) for x, y in arr)


def _segment(points: Any) -> Segment:
    arr = np.asarray(points, np.float64).reshape(2, 2)
    return ((float(arr[0, 0]), float(arr[0, 1])), (float(arr[1, 0]), float(arr[1, 1])))


def _point(p: Any) -> Point:
    x, y = np.asarray(p, np.float64).reshape(2)
    return (float(x), float(y))


@dataclass(kw_only=True)
class ArenaSpec:
    """The apparatus. Build one with :meth:`open_field`, :meth:`plus_maze`, :meth:`y_maze`,
    :meth:`zero_maze`, :meth:`light_dark` or :meth:`custom`; the preset is drawn centred in the
    frame.

    For ``custom`` the caller supplies an empty-arena picture (grey or colour array, or a path to
    an image file; colour is converted to grey), the floor as polygons in pixels, named zone
    polygons in pixels, and optionally the inner edges of walls (used for reflections).
    """

    kind: str
    px_per_cm: float
    size_cm: float = 40.0  # open field: side of the square floor; zero maze: outer diameter;
    # light/dark box: length of the whole floor
    centre_fraction: float = 0.5  # open field: side of the centre zone / side of the floor
    arm_length_cm: float = 30.0  # mazes
    arm_width_cm: float = 5.0  # mazes
    wall_cm: float = 1.5  # apparent thickness of a wall seen from above
    floor_grey: float | None = None  # presets: one grey level for the whole floor
    background: np.ndarray | str | None = None  # custom only
    floor: tuple[Polygon, ...] = ()  # custom only
    zones: dict[str, Polygon] = field(default_factory=dict)  # custom only
    walls: tuple[Segment, ...] = ()  # custom only

    def __post_init__(self) -> None:
        if self.kind not in ARENA_KINDS:
            raise ValueError(f"unknown arena kind {self.kind!r}; choose from {ARENA_KINDS}")
        if self.px_per_cm <= 0:
            raise ValueError("px_per_cm must be positive")
        self.floor = tuple(_polygon(p) for p in self.floor)
        self.zones = {str(k): _polygon(v) for k, v in self.zones.items()}
        self.walls = tuple(_segment(s) for s in self.walls)
        if isinstance(self.background, os.PathLike):
            self.background = str(self.background)
        if self.kind == "custom" and (self.background is None or not self.floor):
            raise ValueError("a custom arena needs a background picture and floor polygons")

    @classmethod
    def open_field(
        cls, size_cm: float = 40.0, px_per_cm: float = 10.0, centre_fraction: float = 0.5,
        wall_cm: float = 2.0, floor_grey: float | None = None,
    ) -> ArenaSpec:
        """Square open field. Zones: ``centre`` (central square) and ``periphery`` (the rest)."""
        return cls(kind="open_field", px_per_cm=px_per_cm, size_cm=size_cm,
                   centre_fraction=centre_fraction, wall_cm=wall_cm, floor_grey=floor_grey)

    @classmethod
    def plus_maze(
        cls, arm_length_cm: float = 30.0, arm_width_cm: float = 5.0, px_per_cm: float = 6.5,
        wall_cm: float = 1.0,
    ) -> ArenaSpec:
        """Elevated plus maze: open arms north and south, walled (darker) arms east and west.
        Zones: ``open_north``, ``open_south``, ``closed_east``, ``closed_west``, ``centre``."""
        return cls(kind="plus_maze", px_per_cm=px_per_cm, arm_length_cm=arm_length_cm,
                   arm_width_cm=arm_width_cm, wall_cm=wall_cm)

    @classmethod
    def t_maze(
        cls, arm_length_cm: float = 35.0, arm_width_cm: float = 7.0, px_per_cm: float = 6.0,
        wall_cm: float = 1.0,
    ) -> ArenaSpec:
        """T-maze of d'Isa et al. (2021)'s size: goal arms left and right and a start arm down,
        all walled, joined by a square junction. Zones as :func:`vole.arena.t_maze`: ``arm_l``,
        ``arm_r``, ``start``, ``centre``."""
        return cls(kind="t_maze", px_per_cm=px_per_cm, arm_length_cm=arm_length_cm,
                   arm_width_cm=arm_width_cm, wall_cm=wall_cm)

    @classmethod
    def y_maze(
        cls, arm_length_cm: float = 35.0, arm_width_cm: float = 5.0, px_per_cm: float = 7.0,
        wall_cm: float = 1.0,
    ) -> ArenaSpec:
        """Y maze with three walled arms 120 degrees apart (``arm_a`` points up).
        Zones: ``arm_a``, ``arm_b``, ``arm_c``, ``centre``."""
        return cls(kind="y_maze", px_per_cm=px_per_cm, arm_length_cm=arm_length_cm,
                   arm_width_cm=arm_width_cm, wall_cm=wall_cm)

    @classmethod
    def zero_maze(
        cls, outer_diameter_cm: float = 50.0, track_width_cm: float = 6.0, px_per_cm: float = 8.0,
        wall_cm: float = 1.0,
    ) -> ArenaSpec:
        """Elevated zero maze: a ring in four quarters, open on the right and left, walled (and
        darker) at the top and bottom. Zones as :func:`vole.arena.zero_maze` with no turn:
        ``open_1`` (right), ``closed_1`` (bottom), ``open_2`` (left), ``closed_2`` (top)."""
        return cls(kind="zero_maze", px_per_cm=px_per_cm, size_cm=outer_diameter_cm,
                   arm_width_cm=track_width_cm, wall_cm=wall_cm)

    @classmethod
    def light_dark(
        cls, length_cm: float = 45.0, width_cm: float = 30.0, px_per_cm: float = 10.0, wall_cm: float = 2.0,
    ) -> ArenaSpec:
        """Light/dark box: a light floor on the left two thirds and a dark floor on the right
        third, as :func:`vole.arena.light_dark_box` with its defaults. Zones ``light`` and
        ``dark``. A cover over the dark compartment is an :class:`Occluder` (see
        :func:`light_dark_cover`)."""
        return cls(kind="light_dark", px_per_cm=px_per_cm, size_cm=length_cm, arm_width_cm=width_cm,
                   wall_cm=wall_cm)

    @classmethod
    def place_preference(
        cls, length_cm: float = 50.0, width_cm: float = 20.0, px_per_cm: float = 10.0, wall_cm: float = 2.0,
    ) -> ArenaSpec:
        """Conditioned place-preference box of three compartments along its length, as
        :func:`vole.arena.place_preference` with its defaults (walls at 40% and 60% of the length):
        a light floor on the left, a mid-grey centre and a darker floor on the right, the usual way
        the two sides are made to look different. Zones ``left``, ``centre`` and ``right``. The
        doorways are as wide as the box (no inner walls are drawn)."""
        return cls(kind="place_preference", px_per_cm=px_per_cm, size_cm=length_cm, arm_width_cm=width_cm,
                   wall_cm=wall_cm)

    @classmethod
    def barnes_maze(cls, diameter_cm: float = 122.0, px_per_cm: float = 3.5) -> ArenaSpec:
        """Barnes maze: a light round table (no walls) with 40 dark holes 5 cm across near its edge,
        as in Pitts (2018). Zones are its four quadrants as :func:`vole.arena.barnes_maze` makes them
        for a target hole on the right: ``target`` (right), ``adjacent_1``, ``opposite``,
        ``adjacent_2``. No escape tunnel: the animal never goes out of sight."""
        return cls(kind="barnes_maze", px_per_cm=px_per_cm, size_cm=diameter_cm, wall_cm=0.0)

    @classmethod
    def water_maze(cls, diameter_cm: float = 120.0, px_per_cm: float = 3.6, wall_cm: float = 3.0) -> ArenaSpec:
        """Morris water maze: a round pool of opaque white water with a grey rim. Zones are its four
        quadrants as :func:`vole.arena.water_maze` makes them for a platform to the right of the
        centre: ``target`` (right), ``adjacent_1`` (bottom), ``opposite`` (left), ``adjacent_2``
        (top). The platform is under the water and not drawn."""
        return cls(kind="water_maze", px_per_cm=px_per_cm, size_cm=diameter_cm, wall_cm=wall_cm)

    @classmethod
    def custom(
        cls, background: np.ndarray | str | os.PathLike, floor: Any, zones: dict[str, Any],
        px_per_cm: float, walls: Any = (),
    ) -> ArenaSpec:
        """An arena drawn from a real empty-arena picture with polygons given in pixels."""
        return cls(kind="custom", px_per_cm=px_per_cm, background=background,
                   floor=tuple(floor), zones=dict(zones), walls=tuple(walls))


@dataclass(kw_only=True)
class MouseSpec:
    """One animal: its size, how it stands out from the floor, and how it moves.

    Give either ``grey`` (absolute grey level 0-255) or ``contrast`` (grey levels added to the
    mean floor brightness under the body, negative for a dark animal on a light floor; values of
    a few grey levels make a low-contrast video). ``grey`` wins when both are set.
    """

    name: str | None = None
    length_cm: float = 9.0  # nose to tail base
    width_cm: float | None = None  # widest point of the body; default a third of the length
    tail_ratio: float = 0.9  # tail length / body length
    grey: float | None = None
    contrast: float = -90.0
    speed_cm_s: tuple[float, float] = (5.0, 25.0)  # range of cruising speeds of a bout
    motionless_fraction: float = 0.35  # approximate share of time spent in pauses
    bout_mean_s: float = 5.0  # mean duration of a locomotion bout
    long_still_fraction: float = 0.0  # one pause of this share of the video (0 = none)
    long_still_start_s: float | None = None  # when it starts; default centres it in the video
    start_px: Point | None = None  # starting point; default a random point on the floor
    # Before 2026-11-16 an animal that stopped close to a wall could find no straight path away
    # (every path started too near the wall) and stayed there for good, which is why drawn mice
    # rarely changed arms. True lets it leave; False (older scenarios) keeps their videos as recorded.
    unstick: bool = False
    # Social scenarios (milestone 6): the index of an earlier animal in the scenario's list that this
    # one seeks out. With probability ``follow_share`` a bout heads for that animal, steering after it
    # as it moves, and ends once the body centres are ``contact_lengths`` body lengths apart (touching).
    follow: int | None = None
    follow_share: float = 0.6
    contact_lengths: float = 0.6
    # body centres never step closer than this many body lengths to another animal's (None: they may
    # walk over each other, as in scenarios made before 2026-11-19)
    min_separation_lengths: float | None = None
    # Faint marks of its own (learned identity, session 17): each (u, v, radius, grey) is a soft spot
    # at u along the midline (0 tail base, 1 nose), v across it (-1 to 1 of the half width), of radius
    # a share of the body width, its grey level this much above the body's. A stand-in for the small
    # differences between real mice of one strain; none by default.
    marks: tuple[tuple[float, float, float, float], ...] = ()

    def __post_init__(self) -> None:
        self.marks = tuple(tuple(float(x) for x in m) for m in self.marks)
        self.speed_cm_s = (float(self.speed_cm_s[0]), float(self.speed_cm_s[1]))
        if not 0 < self.speed_cm_s[0] <= self.speed_cm_s[1]:
            raise ValueError("speed_cm_s must be (low, high) with 0 < low <= high")
        if not 0 <= self.motionless_fraction < 0.95:
            raise ValueError("motionless_fraction must be in [0, 0.95)")
        if not 0 <= self.long_still_fraction < 1:
            raise ValueError("long_still_fraction must be in [0, 1)")
        if self.start_px is not None:
            self.start_px = _point(self.start_px)

    @property
    def body_width_cm(self) -> float:
        return self.width_cm if self.width_cm is not None else self.length_cm / 3.0


@dataclass(kw_only=True)
class Drift:
    """Slow global brightness change: gain = 1 + amplitude * sin(2 pi t / period_s)."""

    amplitude: float = 0.15
    period_s: float = 20.0


@dataclass(kw_only=True)
class Gradient:
    """Uneven lighting: gain rises linearly from 1 - strength to 1 + strength across the frame,
    in the direction ``angle_deg`` (0 = brighter to the right, 90 = brighter downwards)."""

    strength: float = 0.3
    angle_deg: float = 0.0


@dataclass(kw_only=True)
class Glare:
    """A bright soft patch at a fixed place whose brightness flickers from frame to frame."""

    centre_px: Point
    radius_px: float = 40.0
    peak: float = 90.0  # grey levels added at the centre on an average frame
    flicker: float = 0.5  # relative frame-to-frame variation of the peak

    def __post_init__(self) -> None:
        self.centre_px = _point(self.centre_px)


@dataclass(kw_only=True)
class Shadow:
    """A soft shadow of the animal, offset from it, that darkens the floor."""

    offset_cm: Point = (0.8, 0.8)
    blur_cm: float = 0.6
    strength: float = 0.35  # share of the light removed at the darkest point

    def __post_init__(self) -> None:
        self.offset_cm = _point(self.offset_cm)


@dataclass(kw_only=True)
class Tether:
    """A thin dark cable from the animal's head to a fixed point, sagging and swaying."""

    anchor_px: Point
    grey: float = 25.0
    width_px: int = 2
    sag_cm: float = 3.0

    def __post_init__(self) -> None:
        self.anchor_px = _point(self.anchor_px)


@dataclass(kw_only=True)
class Occluder:
    """A static object drawn over everything else (a pole, a cable duct, a camera mount)."""

    polygon: Polygon
    grey: float = 80.0

    def __post_init__(self) -> None:
        self.polygon = _polygon(self.polygon)


@dataclass(kw_only=True)
class Reflection:
    """A faint mirror image of the animal beyond a wall line, fading as the animal moves away.

    With ``line`` unset every wall of the arena reflects; a custom arena without walls then
    needs ``line``.
    """

    strength: float = 0.3
    max_distance_cm: float = 6.0
    line: Segment | None = None

    def __post_init__(self) -> None:
        if self.line is not None:
            self.line = _segment(self.line)


@dataclass(kw_only=True)
class Hand:
    """A large foreign object (an experimenter's hand) that enters from the bottom edge, reaches
    the middle of the floor and leaves again, while the animal is still absent."""

    grey: float = 150.0


@dataclass(kw_only=True)
class Conditions:
    """Recording difficulties. Every one is off by default."""

    noise_sigma: float = 0.0  # sensor noise, grey levels
    drift: Drift | None = None
    flicker_sigma: float = 0.0  # relative frame-to-frame brightness variation
    gradient: Gradient | None = None
    glare: Glare | None = None
    shadow: Shadow | None = None
    tether: Tether | None = None
    occluders: tuple[Occluder, ...] = ()
    reflection: Reflection | None = None
    drop_probability: float = 0.0  # chance that a frame is missing from the file
    absent_s: float = 0.0  # the animals appear only after this many seconds
    hand: Hand | None = None  # only drawn while the animals are absent

    def __post_init__(self) -> None:
        self.occluders = tuple(self.occluders)
        if not 0 <= self.drop_probability < 1:
            raise ValueError("drop_probability must be in [0, 1)")


@dataclass(kw_only=True)
class Scenario:
    """Everything needed to reproduce one synthetic video."""

    name: str
    width: int = 640
    height: int = 480
    fps: float = 30.0  # nominal frame rate; dropped frames leave gaps in the timestamps
    duration_s: float = 15.0
    seed: int = 0
    arena: ArenaSpec = field(default_factory=ArenaSpec.open_field)
    animals: tuple[MouseSpec, ...] = field(default_factory=lambda: (MouseSpec(),))
    conditions: Conditions = field(default_factory=Conditions)

    def __post_init__(self) -> None:
        self.animals = tuple(self.animals)
        if not self.animals:
            raise ValueError("a scenario needs at least one animal")
        if self.conditions.absent_s >= self.duration_s:
            raise ValueError("the animals must appear before the video ends")

    @property
    def n_nominal_frames(self) -> int:
        """Frames that would be recorded with nothing dropped."""
        return int(round(self.duration_s * self.fps))

    def animal_names(self) -> list[str]:
        names = [a.name or f"animal_{i + 1}" for i, a in enumerate(self.animals)]
        if len(set(names)) != len(names):
            raise ValueError("animal names must be unique")
        return names

    # ------------------------------------------------------------------ JSON
    def to_dict(self) -> dict[str, Any]:
        """JSON-ready description. A custom background given as an array cannot be stored and
        must be written separately (see :func:`save_scenario`)."""
        d = asdict(self)
        social = {"follow": None, "follow_share": 0.6, "contact_lengths": 0.6, "min_separation_lengths": None,
                  "marks": ()}
        for a in d["animals"]:  # unchanged files (and harness caches) for scenarios without them
            for key, default in social.items():
                if a.get(key) == default:
                    a.pop(key)
        if isinstance(self.arena.background, np.ndarray):
            d["arena"]["background"] = None
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Scenario:
        c = dict(d["conditions"])
        for key, kind in (("drift", Drift), ("gradient", Gradient), ("glare", Glare),
                          ("shadow", Shadow), ("tether", Tether), ("reflection", Reflection),
                          ("hand", Hand)):
            if c.get(key) is not None:
                c[key] = kind(**c[key])
        c["occluders"] = tuple(Occluder(**o) for o in c.get("occluders", ()))
        top = {f.name: d[f.name] for f in fields(cls) if f.name in d}
        top["arena"] = ArenaSpec(**d["arena"])
        top["animals"] = tuple(MouseSpec(**a) for a in d["animals"])
        top["conditions"] = Conditions(**c)
        return cls(**top)


def save_scenario(scenario: Scenario, path: str | os.PathLike) -> Path:
    """Write the scenario as JSON. A custom background held as an array is saved as a PNG
    beside it and referenced by file name."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    d = scenario.to_dict()
    if isinstance(scenario.arena.background, np.ndarray):
        png = path.with_name(path.stem + "_arena.png")
        cv2.imwrite(str(png), np.asarray(scenario.arena.background))
        d["arena"]["background"] = png.name
    path.write_text(json.dumps(d, indent=1), encoding="utf-8")
    return path


def load_scenario(path: str | os.PathLike) -> Scenario:
    """Read a scenario written by :func:`save_scenario`."""
    path = Path(path)
    d = json.loads(path.read_text(encoding="utf-8"))
    bg = d["arena"].get("background")
    if isinstance(bg, str) and not Path(bg).is_absolute():
        d["arena"]["background"] = str(path.parent / bg)
    return Scenario.from_dict(d)
