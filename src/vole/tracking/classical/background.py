"""Learning what the empty arena looks like.

For every pixel we estimate two things from frames spread across the recording:

* its usual grey level when no animal is on it (``level``), and
* how much it normally varies from frame to frame (``noise``).

The second is what makes detection robust to uneven lighting: a pixel under flickering glare
varies a lot and is trusted less; a pixel in a quiet dark corner varies little, so even a small
darkening there is meaningful.

**An animal that sits still.** If the animal rests on a pixel for much of the recording, that
pixel's samples fall into two groups: floor, and animal. A plain median would then pick the
animal and it would vanish into the background (a failure other tools warn about). Here a pixel
whose samples spread widely is treated as having two groups, and the group on the floor's side
is used: the brighter group if the animal is darker than the floor, the darker group if it is
lighter. This holds until the animal covers the pixel in about nine samples out of ten.
The rule is applied only where an animal can rest. Elsewhere a pixel takes its most common
value, so a sleeve that passed over a dark surround is not kept as background.

**Lighting that drifts.** Each sampled frame is first brought to a common overall brightness, so
slow changes in lighting do not masquerade as pixel noise. Brightness is compared pixel by
pixel against a reference picture (and the typical ratio taken), never as "the picture's median
grey": an arena with two floor colours, such as a plus maze, has no meaningful single median.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

# "both": some animals darker and some lighter than the floor (a black and a white mouse together);
# the animal is wherever the picture differs from the empty arena either way.
Polarity = Literal["dark", "light", "both"]

NOISE_FLOOR = 1.0  # grey levels; 8-bit rounding and compression alone give about this much
TWO_GROUPS_MIN_SPREAD = 12.0  # grey levels between the 5th and 95th percentile...
WATCH_QUANTILE = 0.9  # change seen in more than 10% of sampled frames is usual (see usual_change)
TWO_GROUPS_NOISE_MULTIPLE = 6.0  # ...and this many times the picture's typical pixel noise
_GRID = 4  # brightness is compared on every 4th pixel in each direction


@dataclass(frozen=True)
class BackgroundModel:
    level: np.ndarray  # (H, W) float32, grey level of the empty arena
    noise: np.ndarray  # (H, W) float32, normal frame-to-frame variation (standard deviation)
    polarity: Polarity
    n_samples: int
    # (H, W) float32 or None: how far a pixel strays from ``level`` in WATCH_QUANTILE of the
    # sampled frames. The band watched for hands uses it, so that what happens there often (lights
    # flickering on a wall, the animal's reflection in a glossy wall) is not taken for a hand.
    usual_change: np.ndarray | None = None

    @property
    def shape(self) -> tuple[int, int]:
        return self.level.shape


def brightness_gain(frame: np.ndarray, reference: np.ndarray, roi: np.ndarray | None = None) -> float:
    """The factor that brings ``frame`` to the overall brightness of ``reference``.

    It is the typical ratio reference / frame over a thinned grid of pixels. The animal covers
    too few pixels to affect it.
    """
    f = frame[::_GRID, ::_GRID].astype(np.float32)
    r = reference[::_GRID, ::_GRID].astype(np.float32)
    ok = f > 4.0  # avoid dividing by (almost) black pixels
    if roi is not None:
        ok &= roi[::_GRID, ::_GRID]
    if ok.sum() < 20:
        return 1.0
    return float(np.median(r[ok] / f[ok]))


def _pick(sorted_stack: np.ndarray, position: np.ndarray) -> np.ndarray:
    """Value at a per-pixel (fractional) position along the sorted sample axis."""
    idx = np.clip(np.rint(position).astype(np.intp), 0, sorted_stack.shape[0] - 1)
    return np.take_along_axis(sorted_stack, idx[None], axis=0)[0]


def build_background(
    frames: np.ndarray, polarity: Polarity = "dark", roi: np.ndarray | None = None,
    resting_area: np.ndarray | None = None, allow_resting: bool = True,
) -> BackgroundModel:
    """Estimate the empty arena from a stack of grey frames, shape ``(N, H, W)``.

    ``roi`` is where overall brightness is measured (the floor). ``resting_area`` is where an
    animal could rest for a long time (defaults to ``roi``); the two-group rule applies only
    there. ``allow_resting=False`` turns that rule off, giving each pixel its most common value.
    """
    stack = np.asarray(frames)
    if stack.ndim != 3 or len(stack) < 5:
        raise ValueError("need at least 5 grey frames stacked as (N, H, W)")
    if polarity not in ("dark", "light", "both"):
        raise ValueError("polarity must be 'dark', 'light' or 'both'")
    n = len(stack)

    # bring every sample to a common overall brightness, measured against the per-pixel median
    reference = np.median(stack, axis=0)
    gains = np.array([brightness_gain(f, reference, roi) for f in stack], np.float32)
    data = stack.astype(np.float32) * gains[:, None, None]
    if polarity == "light":
        data = -data  # from here on, "the animal makes a pixel lower" in both cases
    data.sort(axis=0)

    zeros = np.zeros(data.shape[1:], np.float32)
    q = lambda fraction: _pick(data, zeros + fraction * (n - 1))  # noqa: E731
    lo, hi = q(0.05), q(0.95)
    plain_level = q(0.5)
    plain_noise = (q(0.75) - q(0.25)) / 1.349
    typical_noise = max(float(np.median(plain_noise)), NOISE_FLOOR)
    two_groups = (hi - lo) > max(TWO_GROUPS_MIN_SPREAD, TWO_GROUPS_NOISE_MULTIPLE * typical_noise)
    if not allow_resting:
        two_groups[:] = False
    elif resting_area is not None or roi is not None:
        two_groups &= resting_area if resting_area is not None else roi

    # for pixels with two groups: keep only the samples above the midpoint (the floor's side)
    above = (data > (lo + hi) / 2).sum(axis=0).astype(np.float32)  # how many samples are floor
    first = n - above
    group_level = _pick(data, first + 0.5 * (above - 1))
    group_noise = (_pick(data, first + 0.75 * (above - 1)) - _pick(data, first + 0.25 * (above - 1))) / 1.349
    if polarity == "both" and two_groups.any():
        # Animals on both sides of the floor's grey: the floor is the group nearer the floor around the pixel
        # (the plain level of nearby pixels with one group), whichever side it is on.
        below_level = _pick(data, 0.5 * (first - 1))
        below_noise = (_pick(data, 0.75 * (first - 1)) - _pick(data, 0.25 * (first - 1))) / 1.349
        one = (~two_groups).astype(np.float32)
        if roi is not None:
            one *= roi
        k = max(3, max(data.shape[1:]) // 6) | 1
        weight = cv2.blur(one, (k, k))
        local = cv2.blur(plain_level * one, (k, k)) / np.maximum(weight, 1e-6)
        if (one > 0).any():
            local = np.where(weight > 1e-3, local, float(np.median(plain_level[one > 0])))
        else:
            local = plain_level
        lower_is_floor = np.abs(below_level - local) < np.abs(group_level - local)
        group_level = np.where(lower_is_floor, below_level, group_level)
        group_noise = np.where(lower_is_floor, below_noise, group_noise)

    level = np.where(two_groups, group_level, plain_level)
    noise = np.maximum(np.where(two_groups, group_noise, plain_noise), NOISE_FLOOR)
    usual_change = np.quantile(np.abs(data - level), WATCH_QUANTILE, axis=0)
    if polarity == "light":
        level = -level
    return BackgroundModel(
        level=level.astype(np.float32), noise=noise.astype(np.float32), polarity=polarity, n_samples=n,
        usual_change=usual_change.astype(np.float32),
    )


def background_from_empty_frames(frames: np.ndarray, polarity: Polarity = "dark") -> BackgroundModel:
    """Background from frames known to contain no animal (e.g. before it is placed)."""
    stack = np.asarray(frames, np.float32)
    if stack.ndim == 2:
        stack = stack[None]
    level = np.median(stack, axis=0).astype(np.float32)
    if len(stack) >= 5:
        mad = np.median(np.abs(stack - level), axis=0)
        noise = np.maximum(1.4826 * mad, NOISE_FLOOR).astype(np.float32)
    else:
        noise = np.full(level.shape, 2.0 * NOISE_FLOOR, np.float32)
    return BackgroundModel(level=level, noise=noise, polarity=polarity, n_samples=len(stack))
