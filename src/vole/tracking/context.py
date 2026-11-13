"""What the user tells a tracker about a video."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class TrackerContext:
    arena_mask: np.ndarray | None  # (H, W) bool: where an animal can be; None = anywhere
    px_per_cm: float | None  # scale of the picture; None if not calibrated
    polarity: str  # "dark" or "light": the animal compared with the floor
    n_animals: int = 1
    animal_length_cm: float = 9.0  # nose to tail base; an adult mouse by default
    zones: dict[str, np.ndarray] = field(default_factory=dict)  # name -> polygon in pixels
