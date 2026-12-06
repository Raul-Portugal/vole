"""From an animal's silhouette to body centre, the two body ends, nose and tail base.

The steps, in plain terms:

1. **Remove what is thinner than the body** (tail, ears, feet, a cable) by a width filter sized
   from the body itself. What remains is the *body*.
2. **Find the two ends of the body**: the two points farthest apart when travelling inside the
   body (so a curled animal still gets its real ends, not two points that happen to be far
   apart in a straight line).
3. **Decide which end is the head.** A tail attached at one end is strong evidence; otherwise
   the narrower end is weak evidence for the head. The result carries ``head_evidence`` between
   -1 and 1 so the tracker can overrule a weak single-frame guess using direction of travel and
   continuity over the whole video.
4. **Refine**: the nose is pushed out to the tip of the snout, which the width filter rounded
   off; the tail base is where the tail meets the body.

The idea of peeling the outline to separate tail from body, and taking the far end as the nose,
follows OptiMouse (Ben-Shaul 2017, BMC Biology). This is an independent implementation.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

_CROSS = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
_SQUARE = np.ones((3, 3), np.uint8)

BODY_WIDTH_FILTER = 0.5  # parts narrower than this share of the body's half-width are removed
TAIL_MAX_THICKNESS = 0.35  # a tail's half-thickness is below this share of the body's half-width
TAIL_MIN_LENGTH = 0.4  # ...and at least this share of the body length long (a snout or ear is shorter)
TAIL_MAX_LENGTH = 1.5  # a thin piece longer than this many body lengths is a cable, not a tail
TAIL_RIDGE_FRACTION = 0.15  # a tail stands out from its surroundings by this share of the body's contrast


@dataclass
class BodyShape:
    """Measurements of one silhouette, in the coordinates of the image it came from."""

    centre: tuple[float, float]  # centroid of the body, tail excluded
    nose: tuple[float, float]
    tail_base: tuple[float, float]
    head_evidence: float  # -1..1; near 1 = sure which end is the head, near 0 = a guess
    orientation: float  # radians, from tail base to nose, atan2(dy, dx), image coordinates
    length: float  # between the two body ends, travelling inside the body
    width: float  # body width at its widest
    area: float  # body area, tail excluded
    outline: np.ndarray  # (n, 2) float32 polygon of the body
    tail_found: bool
    tail_length: float

    def flipped(self) -> BodyShape:
        """The same shape with head and tail ends exchanged (used when the tracker overrules)."""
        nx, ny = self.tail_base
        tx, ty = self.nose
        return BodyShape(
            centre=self.centre, nose=(nx, ny), tail_base=(tx, ty),
            head_evidence=-self.head_evidence,
            orientation=float(np.arctan2(ny - ty, nx - tx)),
            length=self.length, width=self.width, area=self.area, outline=self.outline,
            tail_found=self.tail_found, tail_length=self.tail_length,
        )


def distance_inside(mask: np.ndarray, seeds: np.ndarray, max_steps: int | None = None) -> np.ndarray:
    """Distance from the seed pixels to every pixel of ``mask``, travelling only inside it.

    Approximate (steps alternate between 4- and 8-neighbour moves, which stays within about
    8% of true distance). Pixels outside the mask or unreachable are ``inf``; so are pixels farther than
    ``max_steps`` steps, when given. The growth stops at the first step that adds nothing.

    Grown ring by ring on the mask's bounding box with OpenCV calls only (each pixel's step is counted by
    accumulating the reached set), which gives the same distances as the plain ring-by-ring loop at about
    half the time; this function was half of all tracking time (docs/notes/several-mice-tracking-speed.md).
    """
    mask = np.asarray(mask, bool)
    dist = np.full(mask.shape, np.inf, np.float32)
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return dist
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    m = mask[y0:y1, x0:x1].astype(np.uint8)
    reached = (np.asarray(seeds, bool)[y0:y1, x0:x1] & (m > 0)).astype(np.uint8)
    count = cv2.countNonZero(reached)
    if count == 0:
        return dist
    acc = reached.astype(np.float32)  # how many steps each pixel has been reached for
    grown = np.empty_like(reached)
    step = 0
    while max_steps is None or step < max_steps:
        cv2.dilate(reached, _CROSS if step % 2 == 0 else _SQUARE, dst=grown)
        cv2.bitwise_and(grown, m, dst=grown)
        c = cv2.countNonZero(grown)
        if c == count:
            break
        step += 1
        count = c
        reached, grown = grown, reached
        cv2.accumulate(reached, acc)
    dist[y0:y1, x0:x1] = np.where(acc > 0, step + 1 - acc, np.inf)
    return dist


def _largest_component(mask: np.ndarray) -> np.ndarray:
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return np.zeros_like(mask, bool)
    return labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))


def _far_end(dist: np.ndarray) -> tuple[np.ndarray, float]:
    """The place farthest away in a distance map (mean of the farthest pixels), and how far."""
    finite = np.isfinite(dist)
    far = float(dist[finite].max())
    ys, xs = np.nonzero(finite & (dist >= far - 1.0))
    return np.array([xs.mean(), ys.mean()]), far


def _nearest_pixel(mask: np.ndarray, point: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(mask)
    k = int(np.argmin((xs - point[0]) ** 2 + (ys - point[1]) ** 2))
    seed = np.zeros_like(mask, bool)
    seed[ys[k], xs[k]] = True
    return seed


def analyse_shape(
    core: np.ndarray,
    loose: np.ndarray | None = None,
    offset: tuple[float, float] = (0.0, 0.0),
    difference: np.ndarray | None = None,
    boundary: np.ndarray | None = None,
) -> BodyShape | None:
    """Measure one silhouette.

    ``core`` is the confident part of the animal (body, perhaps the root of the tail).
    ``loose`` may additionally contain the thin tail and soft shadow; if omitted, ``core`` is
    used for both. Both are boolean arrays of the same shape. ``difference`` is the optional
    grey-level difference from the empty arena over the same crop (positive on the animal); with
    it, a tail can be found even when it lies inside a wide soft shadow. ``boundary`` marks
    pixels at the edge of the searched area: a thin piece reaching it continues beyond, so it is
    a cable and not a tail. ``offset`` is added to all returned coordinates (the position of
    the crop in the full image).
    Returns ``None`` if the silhouette is too small to measure.
    """
    core = np.asarray(core, bool)
    loose = core if loose is None else (np.asarray(loose, bool) | core)
    pad = 2
    core = np.pad(core, pad)
    loose = np.pad(loose, pad)
    if difference is not None:
        difference = np.pad(np.asarray(difference, np.float32), pad)
    if boundary is not None:
        boundary = np.pad(np.asarray(boundary, bool), pad)
    ox, oy = offset[0] - pad, offset[1] - pad

    # ---- 1. the body: remove everything narrower than a share of the body's half-width
    inside = cv2.distanceTransform(core.astype(np.uint8), cv2.DIST_L2, 5)
    half_width = float(inside.max())
    if half_width < 1.5:
        return None
    r = BODY_WIDTH_FILTER * half_width
    kept = inside > r
    regrown = cv2.distanceTransform((~kept).astype(np.uint8), cv2.DIST_L2, 5) <= r
    body = _largest_component(regrown & core)
    area = float(body.sum())
    if area < 12:
        return None
    ys, xs = np.nonzero(body)
    centre = np.array([xs.mean(), ys.mean()])

    # ---- 2. the two ends, by travelling inside the body
    start = np.zeros_like(body)
    k = int(np.argmax((xs - centre[0]) ** 2 + (ys - centre[1]) ** 2))
    start[ys[k], xs[k]] = True
    end_a, _ = _far_end(distance_inside(body, start))
    dist_a = distance_inside(body, _nearest_pixel(body, end_a))
    end_b, length = _far_end(dist_a)
    length = float(length) + 2 * r * 0.5  # the width filter rounded both ends
    zone = 0.2 * length  # the end zones whose widths are compared (3b): only that far from end B is needed
    dist_b = distance_inside(body, _nearest_pixel(body, end_b), max_steps=int(np.floor(zone)))

    # ---- 3a. thin pieces that start at the body: a tail, or (if far too long) an implant cable
    pieces = _thin_pieces(core, loose, body, half_width, difference, boundary)
    tails, cables = [], []
    for piece_len, attach, runs_on in pieces:
        if piece_len < TAIL_MIN_LENGTH * length:
            continue  # a snout, an ear, a whisker
        if runs_on or piece_len > TAIL_MAX_LENGTH * length:
            cables.append((piece_len, attach))  # leaves the arena, or far too long for a tail
        else:
            tails.append((piece_len, attach))
    tail_len, tail_attach = max(tails, key=lambda p: p[0]) if tails else (0.0, None)
    tail_found = tail_attach is not None
    cable_attach = max(cables, key=lambda p: p[0])[1] if cables else None

    # ---- 3b. which end is narrower? (weak evidence for the head)
    w_a = float(inside[body & (dist_a <= zone)].mean())
    w_b = float(inside[body & (dist_b <= zone)].mean())
    taper = (w_b - w_a) / (w_a + w_b)  # positive: end A is narrower, so A looks like the head

    if tail_found:
        a_is_tail = np.hypot(*(tail_attach - end_a)) < np.hypot(*(tail_attach - end_b))
        head, tail_end = (end_b, end_a) if a_is_tail else (end_a, end_b)
        evidence = float(0.6 + 0.4 * min(1.0, tail_len / length))
    elif cable_attach is not None:
        # an implant cable is fixed to the head
        a_is_head = np.hypot(*(cable_attach - end_a)) < np.hypot(*(cable_attach - end_b))
        head, tail_end = (end_a, end_b) if a_is_head else (end_b, end_a)
        evidence = 0.6
    else:
        a_is_head = taper >= 0
        head, tail_end = (end_a, end_b) if a_is_head else (end_b, end_a)
        evidence = float(min(0.5, 2.0 * abs(taper)))

    # ---- 4a. nose: the width filter rounded off the snout; find its real tip
    nose = _snout_tip(core, head, tail_end, half_width)
    # ---- 4b. tail base: where the tail meets the body, else the body's tail end
    if tail_found:
        k = int(np.argmin((xs - tail_attach[0]) ** 2 + (ys - tail_attach[1]) ** 2))
        tail_base = np.array([xs[k], ys[k]], float)
    else:
        tail_base = tail_end

    contours, _ = cv2.findContours(body.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=len)
    outline = cv2.approxPolyDP(contour, 0.6, True).reshape(-1, 2).astype(np.float32)
    outline += np.array([ox, oy], np.float32)

    return BodyShape(
        centre=(float(centre[0] + ox), float(centre[1] + oy)),
        nose=(float(nose[0] + ox), float(nose[1] + oy)),
        tail_base=(float(tail_base[0] + ox), float(tail_base[1] + oy)),
        head_evidence=evidence,
        orientation=float(np.arctan2(nose[1] - tail_base[1], nose[0] - tail_base[0])),
        length=float(np.hypot(*(nose - tail_base))) if tail_found else length,
        width=2.0 * half_width,
        area=area,
        outline=outline,
        tail_found=bool(tail_found),
        tail_length=float(tail_len),
    )


def _thin_pieces(
    core: np.ndarray, loose: np.ndarray, body: np.ndarray, half_width: float,
    difference: np.ndarray | None = None, boundary: np.ndarray | None = None,
) -> list[tuple[float, np.ndarray, bool]]:
    """Thin pieces that start at the body, each as ``(length, point where it starts, whether it
    runs on past the edge of the searched area)``.

    The caller decides what each is: a tail (ends freely, about a body length or less), an
    implant cable (far too long, or running out of the arena), or too short to matter (a snout,
    an ear).

    Real silhouettes have a soft rim around the whole body (shadow, blur). That rim must not be
    mistaken for a tail, so thin pieces are found by asking what a width filter removes from the
    *whole* silhouette: the rim is part of the fat blob and stays; only genuinely thin
    protrusions (tail, whiskers, a cable) come off. Thin pieces of the confident ``core`` that
    stick out of the body are added. And where the grey-level ``difference`` is available, thin
    *ridges* in it are added too: a tail lying inside a wide soft shadow is still darker than
    the shadow on either side of it.
    """
    r_t = TAIL_MAX_THICKNESS * half_width
    body_px = cv2.dilate(body.astype(np.uint8), _SQUARE, iterations=2) > 0
    d_loose = cv2.distanceTransform(loose.astype(np.uint8), cv2.DIST_L2, 5)
    fat = (cv2.distanceTransform((d_loose <= r_t).astype(np.uint8), cv2.DIST_L2, 5) <= r_t) & loose
    thin = (loose & ~fat) | (core & ~body_px)
    if difference is not None:
        k = 2 * int(np.ceil(r_t)) + 1
        disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        ridge = cv2.morphologyEx(difference, cv2.MORPH_TOPHAT, disk)
        contrast = float(np.median(difference[body]))
        thin |= (ridge > max(TAIL_RIDGE_FRACTION * contrast, 3.0)) & loose & ~body_px
    if not thin.any():
        return []
    anchor = cv2.dilate((fat | body_px).astype(np.uint8), _SQUARE, iterations=2) > 0
    to_body = cv2.distanceTransform((~body).astype(np.uint8), cv2.DIST_L2, 5)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(thin.astype(np.uint8), connectivity=8)
    pieces: list[tuple[float, np.ndarray, bool]] = []
    for j in range(1, n):
        if stats[j, cv2.CC_STAT_AREA] < 4:
            continue
        piece = labels == j
        touching = piece & anchor
        if not touching.any():
            continue
        ty, tx = np.nonzero(touching)
        k = int(np.argmin(to_body[ty, tx]))
        if to_body[ty[k], tx[k]] > 1.2 * half_width:
            continue  # starts too far from the body to be this animal's tail
        if float(cv2.distanceTransform(piece.astype(np.uint8), cv2.DIST_L2, 3).max()) > r_t + 1.0:
            continue
        start = np.zeros_like(piece)
        start[ty[k], tx[k]] = True
        reach = distance_inside(piece, start)
        piece_len = float(reach[np.isfinite(reach)].max()) + float(to_body[ty[k], tx[k]])
        runs_on = bool(boundary is not None and (piece & boundary).any())
        pieces.append((piece_len, np.array([tx[k], ty[k]], float), runs_on))
    return pieces


def _snout_tip(
    core: np.ndarray, head: np.ndarray, tail_end: np.ndarray, half_width: float
) -> np.ndarray:
    """The tip of the snout: the silhouette pixel farthest from the tail end, travelling inside
    the silhouette, among pixels close to the head end of the body.

    Travelling inside the silhouette makes this follow a bent neck. Looking only near the head
    end (within two body half-widths) keeps a tail or cable elsewhere from being chosen.
    """
    yy, xx = np.indices(core.shape)
    near_head = core & ((xx - head[0]) ** 2 + (yy - head[1]) ** 2 <= (2.0 * half_width) ** 2)
    if not near_head.any():
        return head
    dist = distance_inside(core, _nearest_pixel(core, tail_end))
    dist = np.where(near_head, dist, -np.inf)
    far = float(dist.max())
    if not np.isfinite(far):
        return head
    ys, xs = np.nonzero(dist >= far - 1.0)
    return np.array([xs.mean(), ys.mean()])
