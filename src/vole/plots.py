"""Pictures of a result: the animal's path over the arena, and where it spent its time.

Headless: numpy and OpenCV only, so batch scripts and the application make the same pictures.
Every picture is a BGR ``uint8`` array (OpenCV's order); save it with ``cv2.imwrite``.

Only positions the tracker reported are drawn. Time spent at a place is taken from frame
timestamps: a frame stands for the interval until the next frame, so a frame followed by a
dropped frame counts for longer.
"""

from __future__ import annotations

import cv2
import numpy as np

from vole.arena import Arena
from vole.measures.zones import frame_durations

# Zone group colours (BGR), chosen to be told apart with common colour blindness (Okabe & Ito).
GROUP_COLOURS_BGR: dict[str, tuple[int, int, int]] = {
    "open": (0, 159, 230),  # orange
    "closed": (178, 114, 0),  # blue
    "centre": (167, 121, 204),  # reddish purple
    "wall": (178, 114, 0),  # blue: sheltered, as the closed arms
    "light": (0, 159, 230),  # orange: exposed, as the open arms
    "dark": (178, 114, 0),  # blue
    # a water maze: the target quadrant has its own colour, the others are told apart as above
    "target": (115, 158, 0),  # bluish green
    "adjacent": (178, 114, 0),  # blue
    "opposite": (0, 159, 230),  # orange
    # a place-preference box: the two sides told apart (the centre keeps the centre colour)
    "left": (0, 159, 230),  # orange
    "right": (178, 114, 0),  # blue
    "start": (153, 144, 138),  # a T-maze's start arm: neutral grey
}
# Lines of the zones that overlap the main ones (``Arena.layers``): a water maze's platform, the
# zone around it and the inner edge of the band along the wall. By the zone whose outline is drawn.
LAYER_COLOURS_BGR: dict[str, tuple[int, int, int]] = {
    "platform": (0, 94, 213),  # vermillion
    "near_platform": (0, 94, 213),
    "open_water": (167, 121, 204),  # reddish purple
    "target_hole": (0, 94, 213),  # a Barnes maze's target hole, as a water maze's platform
}
# A Y-maze's arms are told apart, so each has its own colour (Okabe & Ito: orange, blue, bluish
# green); its centre keeps the centre colour. The application uses the same colours.
Y_ZONE_COLOURS_BGR: dict[str, tuple[int, int, int]] = {
    "arm_a": (0, 159, 230),  # orange
    "arm_b": (178, 114, 0),  # blue
    "arm_c": (115, 158, 0),  # bluish green
}
# A test built in the test builder: its zones in the order the test names them, cycling through
# these (Okabe & Ito: orange, blue, bluish green, reddish purple, vermillion, sky blue, yellow); the
# rest of the floor neutral grey. The application uses the same colours (vole.app.theme.CUSTOM_PALETTE).
CUSTOM_COLOURS_BGR: tuple[tuple[int, int, int], ...] = (
    (0, 159, 230), (178, 114, 0), (115, 158, 0), (167, 121, 204), (0, 94, 213), (233, 180, 86), (66, 228, 240))
ELSEWHERE_COLOUR_BGR = (153, 144, 138)
OTHER_COLOUR_BGR = (160, 160, 160)


def custom_zone_colours_bgr(arena: Arena) -> dict[str, tuple[int, int, int]]:
    """The colour of each zone of a built test, by its place among the arena's zones; the rest of
    the floor (the background zone) grey."""
    names = [z for z in arena.zone_names if z != arena.background]
    out = {z: CUSTOM_COLOURS_BGR[i % len(CUSTOM_COLOURS_BGR)] for i, z in enumerate(names)}
    if arena.background:
        out[arena.background] = ELSEWHERE_COLOUR_BGR
    return out
PATH_COLOUR_BGR = (235, 235, 235)  # a path outside every zone, or not coloured by zone


def group_of_zone(arena: Arena, zone: str | None) -> str | None:
    """The group (e.g. ``"open"``) a zone belongs to, or ``None``."""
    if zone is None:
        return None
    for group, members in arena.groups.items():
        if zone in members:
            return group
    return None


def zone_colour(arena: Arena, zone: str, other: tuple[int, int, int] = OTHER_COLOUR_BGR) -> tuple[int, int, int]:
    """A zone's colour: by its own name in a Y-maze (each arm its own) and in a built test (by its
    place in the test's list), else by its group."""
    if arena.kind == "custom" and not arena.groups:
        return custom_zone_colours_bgr(arena).get(zone, other)
    if arena.kind == "y_maze" and zone in Y_ZONE_COLOURS_BGR:
        return Y_ZONE_COLOURS_BGR[zone]
    return GROUP_COLOURS_BGR.get(group_of_zone(arena, zone) or "", other)


def _as_bgr(frame: np.ndarray) -> np.ndarray:
    img = np.asarray(frame)
    if img.ndim == 2:
        return cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    return img.astype(np.uint8).copy()


def layer_outlines(arena: Arena) -> list[tuple[str, str, np.ndarray]]:
    """The lines to draw for the layers of an arena, as ``(layer, zone, polygon)``.

    A layer of two zones is usually a shape and the rest of the floor around it (a band made by
    cutting the shape out of the floor along a cut of no width). Only the shape is drawn: the
    band's outer edge is the floor's own edge, and its cut is not a real edge. A zone counts as
    such a band when it ends with another zone of the layer, gone round the other way."""
    out = []
    for layer, zones in arena.layers.items():
        for name, poly in zones.items():
            band = any(other is not poly and len(poly) > len(other)
                       and np.allclose(poly[-len(other):], other[::-1]) for other in zones.values())
            if not band:
                out.append((layer, name, poly))
    return out


def draw_layers(img: np.ndarray, arena: Arena, thickness: int = 1,
                colour: tuple[int, int, int] | None = None) -> np.ndarray:
    """Draw the outlines of an arena's layers (:func:`layer_outlines`) as thin lines. Returns ``img``."""
    for _layer, name, poly in layer_outlines(arena):
        c = colour or LAYER_COLOURS_BGR.get(name, OTHER_COLOUR_BGR)
        cv2.polylines(img, [np.round(poly).astype(np.int32)], True, c, thickness, cv2.LINE_AA)
    return img


def draw_zones(img: np.ndarray, arena: Arena, fill_alpha: float = 0.18, thickness: int = 2) -> np.ndarray:
    """Draw every zone, outlined and lightly filled in its group colour. Returns ``img``."""
    # the background zone (the whole floor around drawn zones) first, so the zones show on top of it
    order = sorted(arena.zones, key=lambda n: n != arena.background)
    if fill_alpha > 0:
        layer = img.copy()
        for name in order:
            cv2.fillPoly(layer, [np.round(arena.zones[name]).astype(np.int32)], zone_colour(arena, name),
                         cv2.LINE_AA)
        cv2.addWeighted(layer, fill_alpha, img, 1 - fill_alpha, 0, dst=img)
    for name in order:
        lines = [np.round(line).astype(np.int32) for line in arena.outlines(name)]
        cv2.polylines(img, lines, True, zone_colour(arena, name), thickness, cv2.LINE_AA)
    draw_layers(img, arena, max(thickness - 1, 1))
    return img


def _window_mask(time_s: np.ndarray, window_s: tuple[float, float] | None) -> np.ndarray:
    if window_s is None:
        return np.ones(len(time_s), bool)
    return (time_s >= window_s[0]) & (time_s < window_s[1])


def path_picture(
    frame: np.ndarray,
    arena: Arena,
    xy: np.ndarray,
    time_s: np.ndarray,
    zones: list[str | None] | None = None,
    window_s: tuple[float, float] | None = None,
    dim: float = 0.55,
) -> np.ndarray:
    """The path of ``xy`` (``(T, 2)`` pixels, NaN where not found) drawn over a video frame.

    Consecutive found frames are joined; nothing is drawn across a frame where the animal was
    not found. With ``zones`` (the zone of each frame), each step is coloured like the zone the
    animal was in (:func:`zone_colour`); otherwise the path is white.
    """
    img = (_as_bgr(frame).astype(np.float32) * dim).astype(np.uint8)
    draw_zones(img, arena, fill_alpha=0.12, thickness=2)
    xy = np.asarray(xy, float)
    time_s = np.asarray(time_s, float)
    keep = _window_mask(time_s, window_s) & np.isfinite(xy).all(axis=1)
    pts = np.round(np.where(np.isfinite(xy), xy, 0)).astype(np.int32)
    thickness = max(2, int(round(max(img.shape[:2]) / 450)))
    for t in range(1, len(xy)):
        if not (keep[t] and keep[t - 1]):
            continue
        zone = zones[t] if zones is not None else None
        if zone is not None and zone == arena.background:  # the rest of the floor: outside every drawn zone
            zone = None
        colour = zone_colour(arena, zone, PATH_COLOUR_BGR) if zone is not None else PATH_COLOUR_BGR
        cv2.line(img, tuple(int(v) for v in pts[t - 1]), tuple(int(v) for v in pts[t]), colour, thickness,
                 cv2.LINE_AA)
    return img


def occupancy_grid(
    shape: tuple[int, int],
    xy: np.ndarray,
    time_s: np.ndarray,
    window_s: tuple[float, float] | None = None,
    cell_px: int = 4,
) -> np.ndarray:
    """Seconds spent in each ``cell_px`` square of a ``(height, width)`` picture.

    Each found frame adds its own duration (time to the next frame, from timestamps) to the
    cell holding its position. Frames where the animal was not found add nothing.
    """
    height, width = shape
    gh, gw = -(-height // cell_px), -(-width // cell_px)
    grid = np.zeros((gh, gw), np.float64)
    xy = np.asarray(xy, float)
    time_s = np.asarray(time_s, float)
    dt = frame_durations(time_s)
    ok = _window_mask(time_s, window_s) & np.isfinite(xy).all(axis=1)
    if not ok.any():
        return grid
    col = np.clip((xy[ok, 0] + 0.5) // cell_px, 0, gw - 1).astype(int)
    row = np.clip((xy[ok, 1] + 0.5) // cell_px, 0, gh - 1).astype(int)
    np.add.at(grid, (row, col), dt[ok])
    return grid


def heatmap_picture(
    frame: np.ndarray,
    arena: Arena,
    xy: np.ndarray,
    time_s: np.ndarray,
    window_s: tuple[float, float] | None = None,
    blur_cm: float = 1.5,
    cell_px: int = 4,
) -> np.ndarray:
    """Where the animal spent its time, as colour over a dimmed frame, inside the arena only.

    Brighter (yellow) means more time. A colour bar at the bottom left says so in words.
    """
    base = _as_bgr(frame)
    height, width = base.shape[:2]
    grid = occupancy_grid((height, width), xy, time_s, window_s, cell_px)
    px_per_cm = arena.px_per_cm or 6.0
    sigma = max(blur_cm * px_per_cm / cell_px, 0.5)
    smooth = cv2.GaussianBlur(grid.astype(np.float32), (0, 0), sigma)
    smooth = cv2.resize(smooth, (width, height), interpolation=cv2.INTER_LINEAR)
    peak = float(smooth.max())
    level = np.sqrt(smooth / peak) if peak > 0 else np.zeros_like(smooth)  # square root: shows low time
    colour = cv2.applyColorMap(np.round(level * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    out = (base.astype(np.float32) * 0.35).astype(np.uint8)
    floor = arena.floor_mask(width, height)
    out[floor] = colour[floor]
    for name in arena.zones:
        lines = [np.round(line).astype(np.int32) for line in arena.outlines(name)]
        cv2.polylines(out, lines, True, (200, 200, 200), 1, cv2.LINE_AA)
    draw_layers(out, arena, 1, (200, 200, 200))
    _colour_bar(out)
    return out


def _colour_bar(img: np.ndarray) -> None:
    """A small 'less time ... more time' bar in the bottom-left corner."""
    h, w = img.shape[:2]
    bw, bh = max(min(w // 5, 220), 60), max(h // 60, 8)
    x0, y0 = 16, h - 16 - bh - 22
    if y0 < 0 or x0 + bw >= w:
        return
    ramp = np.sqrt(np.linspace(0, 1, bw))[None, :].repeat(bh, axis=0)
    bar = cv2.applyColorMap(np.round(ramp * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    img[y0:y0 + bh, x0:x0 + bw] = bar
    cv2.rectangle(img, (x0 - 1, y0 - 1), (x0 + bw, y0 + bh), (200, 200, 200), 1)
    scale = max(h / 1400, 0.4)
    for text, x in (("less time", x0), ("more time", x0 + bw)):
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        tx = x if x == x0 else x - tw
        cv2.putText(img, text, (tx, y0 + bh + th + 6), cv2.FONT_HERSHEY_SIMPLEX, scale, (230, 230, 230),
                    1, cv2.LINE_AA)


# ---------------------------------------------------------------------------- from a result
def result_path_picture(frame: np.ndarray, arena: Arena, tracks, result) -> np.ndarray:
    """:func:`path_picture` for an analysed video: the body centre the tracker reported, coloured
    by the zone the measures assigned, over the analysis window."""
    xy = tracks.point("body_centre")
    zones = [result.occupancy.zone_name(t) for t in range(tracks.n_frames)]
    return path_picture(frame, arena, xy, tracks.time_s, zones, result.window_s)


def result_heatmap_picture(frame: np.ndarray, arena: Arena, tracks, result) -> np.ndarray:
    """:func:`heatmap_picture` for an analysed video, over the analysis window."""
    return heatmap_picture(frame, arena, tracks.point("body_centre"), tracks.time_s, result.window_s)
