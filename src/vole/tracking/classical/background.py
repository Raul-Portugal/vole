"""Learning what the empty arena looks like.

For every pixel we estimate two things from frames spread across the recording:

* its usual grey level when no animal is on it (``level``), and
* how much it normally varies from frame to frame (``noise``).

The second is what makes detection robust to uneven lighting: a pixel under flickering glare
varies a lot and is trusted less; a pixel in a quiet dark corner varies little, so even a small
darkening there is meaningful.

The estimate is deliberately lopsided. If the animal is darker than the floor, the animal can
only make a pixel darker, so the *brighter* samples of each pixel are the ones that show the
empty floor. Using them (instead of the median) keeps an animal that sits in one place for most
of the recording from being absorbed into the background.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

Polarity = Literal["dark", "light"]

NOISE_FLOOR = 1.0  # grey levels; 8-bit rounding and compression alone give about this much

# Quantiles used for a dark animal (mirrored for a light one), and the matching points of a
# normal distribution, so level and noise can be recovered from the upper part of the samples.
_Q_NEAR, _Q_FAR = 0.70, 0.95
_Z_NEAR, _Z_FAR = 0.5244, 1.6449


@dataclass(frozen=True)
class BackgroundModel:
    level: np.ndarray  # (H, W) float32, grey level of the empty arena
    noise: np.ndarray  # (H, W) float32, normal frame-to-frame variation (standard deviation)
    polarity: Polarity
    n_samples: int

    @property
    def shape(self) -> tuple[int, int]:
        return self.level.shape


def build_background(frames: np.ndarray, polarity: Polarity = "dark") -> BackgroundModel:
    """Estimate the empty arena from a stack of grey frames, shape ``(N, H, W)``.

    Works as long as the animal covers any given pixel in fewer than about two thirds of the
    sampled frames.
    """
    stack = np.asarray(frames)
    if stack.ndim != 3 or len(stack) < 5:
        raise ValueError("need at least 5 grey frames stacked as (N, H, W)")
    if polarity == "dark":
        near, far = np.quantile(stack, [_Q_NEAR, _Q_FAR], axis=0, method="linear")
        sign = 1.0
    elif polarity == "light":
        near, far = np.quantile(stack, [1 - _Q_NEAR, 1 - _Q_FAR], axis=0, method="linear")
        sign = -1.0
    else:
        raise ValueError("polarity must be 'dark' or 'light'")
    near = near.astype(np.float32)
    far = far.astype(np.float32)
    noise = np.maximum(np.abs(far - near) / (_Z_FAR - _Z_NEAR), NOISE_FLOOR).astype(np.float32)
    level = (near - sign * _Z_NEAR * noise).astype(np.float32)
    return BackgroundModel(level=level, noise=noise, polarity=polarity, n_samples=len(stack))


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
