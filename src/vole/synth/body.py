"""The shape of a mouse seen from above, and the exact measures written as ground truth.

The body is built around a midline running from the tail base (``u = 0``) to the nose
(``u = 1``). The trunk bends with a constant curvature, the head turns at the neck, and the
outline is the midline widened by a fixed width profile: a rounded rump, the widest point
behind the middle, a neck, slightly wider ears, and a head narrowing to the nose.
The tail is a separate chain of points that is dragged behind the tail base.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

N_MIDLINE = 33  # points along the midline; the outline has 2 * N_MIDLINE - 2 corners
U = np.linspace(0.0, 1.0, N_MIDLINE)
_KNOT_U = [0.0, 0.04, 0.12, 0.28, 0.45, 0.58, 0.66, 0.72, 0.80, 0.90, 0.97, 1.0]
_KNOT_W = [0.0, 0.55, 0.85, 1.0, 0.96, 0.80, 0.62, 0.64, 0.58, 0.40, 0.20, 0.0]
HALF_WIDTH = np.interp(U, _KNOT_U, _KNOT_W)  # fraction of half the body width
U_NECK = 0.66  # trunk bends up to here; beyond it the head turns as one piece
U_HEAD = 0.80  # where a head-mounted cable attaches
TAIL_SEGMENTS = 16


@dataclass
class BodyGeometry:
    """Body shapes and their exact measures for T frames of one animal (tail excluded)."""

    outline: np.ndarray  # (T, 2 * N_MIDLINE - 2, 2) polygon corners
    midline: np.ndarray  # (T, N_MIDLINE, 2) from tail base to nose
    centre: np.ndarray  # (T, 2) centroid of the outline polygon
    area: np.ndarray  # (T,)
    length: np.ndarray  # (T,) long axis of the ellipse with the same second moments
    width: np.ndarray  # (T,) short axis of that ellipse

    @property
    def nose(self) -> np.ndarray:
        return self.midline[:, -1]

    @property
    def tail_base(self) -> np.ndarray:
        return self.midline[:, 0]

    @property
    def orientation(self) -> np.ndarray:
        d = self.nose - self.tail_base
        return np.arctan2(d[:, 1], d[:, 0])


def polygon_moments(poly: np.ndarray) -> tuple[np.ndarray, ...]:
    """Area, centroid x, centroid y and central second moments (per unit area) of polygons
    ``(T, n, 2)``, computed exactly from the corners."""
    x, y = poly[..., 0], poly[..., 1]
    xn, yn = np.roll(x, -1, axis=-1), np.roll(y, -1, axis=-1)
    cross = x * yn - xn * y
    a = cross.sum(-1) / 2
    cx = ((x + xn) * cross).sum(-1) / (6 * a)
    cy = ((y + yn) * cross).sum(-1) / (6 * a)
    sxx = ((x * x + x * xn + xn * xn) * cross).sum(-1) / (12 * a) - cx * cx
    syy = ((y * y + y * yn + yn * yn) * cross).sum(-1) / (12 * a) - cy * cy
    sxy = ((x * yn + 2 * x * y + 2 * xn * yn + xn * y) * cross).sum(-1) / (24 * a) - cx * cy
    return np.abs(a), cx, cy, sxx, syy, sxy


def _straight_centre_u() -> float:
    """Where along the midline the centroid of an unbent body lies."""
    mid = np.stack([U, np.zeros_like(U)], -1)
    poly = _outline(mid[None], np.zeros((1, N_MIDLINE)), 0.1)
    return float(polygon_moments(poly)[1][0])


def _outline(midline: np.ndarray, angle: np.ndarray, half_width: float) -> np.ndarray:
    nrm = np.stack([-np.sin(angle), np.cos(angle)], -1)
    off = nrm * (HALF_WIDTH * half_width)[None, :, None]
    left, right = midline + off, midline - off
    return np.concatenate([left, right[:, -2:0:-1]], axis=1)


def build_bodies(
    anchor: np.ndarray, heading: np.ndarray, bend: np.ndarray, head_yaw: np.ndarray,
    length_px: float, width_px: float,
) -> BodyGeometry:
    """Body shapes for T frames.

    ``anchor`` is where the centroid of the unbent body would be, ``heading`` the direction of
    the midline there, ``bend`` the total turn of the trunk from tail base to neck (radians)
    and ``head_yaw`` the extra turn of the head at the neck.
    """
    neck = np.clip((U - (U_NECK - 0.04)) / 0.08, 0.0, 1.0)
    neck = neck * neck * (3 - 2 * neck)
    angle = (heading[:, None] + bend[:, None] * (np.minimum(U, U_NECK) - U_C)[None] / U_NECK
             + head_yaw[:, None] * neck[None])
    step = np.stack([np.cos(angle), np.sin(angle)], -1) * (length_px / (N_MIDLINE - 1))
    mid = np.concatenate(
        [np.zeros_like(step[:, :1]), np.cumsum((step[:, 1:] + step[:, :-1]) / 2, axis=1)], 1
    )
    k = U_C * (N_MIDLINE - 1)
    k0 = int(np.floor(k))
    at_c = mid[:, k0] + (k - k0) * (mid[:, k0 + 1] - mid[:, k0])
    mid += (anchor - at_c)[:, None]
    outline = _outline(mid, angle, width_px / 2)
    area, cx, cy, sxx, syy, sxy = polygon_moments(outline)
    half_tr, det_root = (sxx + syy) / 2, np.sqrt(((sxx - syy) / 2) ** 2 + sxy**2)
    return BodyGeometry(
        outline=outline, midline=mid, centre=np.stack([cx, cy], -1), area=area,
        length=4 * np.sqrt(half_tr + det_root),
        width=4 * np.sqrt(np.maximum(half_tr - det_root, 0.0)),
    )


def drag_tail(tail_base: np.ndarray, back: np.ndarray, length_px: float) -> np.ndarray:
    """Tail chains ``(T, TAIL_SEGMENTS + 1, 2)`` pulled along behind the tail base.

    Each link keeps its length and points from the link before towards where it was on the
    previous frame, so the tail trails behind a moving animal and lies still when it rests.
    Links near the root are stiff and leave the body straight backwards (``back`` gives that
    direction per frame).
    """
    seg = length_px / TAIL_SEGMENTS
    stiff = 0.05 + 0.8 * np.exp(-np.arange(1, TAIL_SEGMENTS + 1) / 2.5)
    out = np.empty((len(tail_base), TAIL_SEGMENTS + 1, 2))
    chain = tail_base[0] + back[0] * seg * np.arange(TAIL_SEGMENTS + 1)[:, None]
    for t in range(len(tail_base)):
        chain[0] = tail_base[t]
        prev = back[t]
        for i in range(1, TAIL_SEGMENTS + 1):
            d = chain[i] - chain[i - 1]
            n = np.hypot(d[0], d[1])
            d = d / n if n > 1e-9 else prev
            d = (1 - stiff[i - 1]) * d + stiff[i - 1] * prev
            d = d / np.hypot(d[0], d[1])
            chain[i] = chain[i - 1] + seg * d
            prev = d
        out[t] = chain
    return out


def tail_polygon(chain: np.ndarray, root_width: float, tip_width: float) -> np.ndarray:
    """Outline of a tapered tail around one chain ``(n, 2)``."""
    d = np.gradient(chain, axis=0)
    d /= np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-9)[:, None]
    nrm = np.stack([-d[:, 1], d[:, 0]], -1) * np.linspace(root_width, tip_width, len(chain))[
        :, None] / 2
    return np.concatenate([chain + nrm, (chain - nrm)[::-1]])


U_C = _straight_centre_u()  # midline position of the centroid of an unbent body
