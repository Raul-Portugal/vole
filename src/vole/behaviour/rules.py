"""Behaviours found by rules, without training. Plan: `docs/PHENOTYPING.md` section 4.3.

Each rule reads a :class:`~vole.behaviour.features.FeatureTable` (base features, no windows) and
returns yes/no per grid moment; :func:`detect` turns that into bouts with the rule's own gap and
minimum length. Inputs are first averaged over ``smooth_s`` (centred), because single moments
are noisy. Where a feature the rule needs is unknown, the answer is no and the moment is
counted as unknown by :func:`detect`.

* **Stretch-attend posture** (Holly et al. 2016, Psychopharmacology 233:2899, PMC4977506, MATSAP):
  the outline's ellipse eccentricity above 0.90 (open field; 0.89 on a plus maze) while the body
  centre moves slower than 12 cm/s (8 cm/s on a plus maze); bouts of 0.5 s or less dropped. Their
  figures: 90.5% of 1-s bins agree with people in the open field, 85.6% on the plus maze.
  Our outline excludes the tail; whether theirs did is not stated in the parts read.
* **Nose beyond the floor**: the nose reaches beyond the floor's edge while the body is on the
  floor. On a plus or zero maze this is a **head dip** (over an open edge); in an open field with
  walls it is **rearing against the wall** (the head rises over the wall's top in the picture).
  No published validation of such a rule was found; Sturman et al. (2020) used a hand-written
  DeepLabCut rule for head dips (r = 0.92 with people's counts on 5 videos).
* **Grooming**: slow and rounder than usual (``body_motion``, movement within the body, can be
  required too, but it did not help against people and is off by default).
  No published rule; thresholds set on data, see `docs/notes/` for which.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .bouts import bouts_from_flags
from .features import FeatureTable, _rolling

RATE_HZ = 30.0


def _smooth(ft: FeatureTable, name: str, seconds: float) -> np.ndarray:
    x = ft.column(name).astype(float)
    if seconds <= 0:
        return x
    n = max(1, int(round(seconds * RATE_HZ)))
    n += 1 - n % 2
    return _rolling(x, n)[0].astype(float)


def _cm_per_body(ft: FeatureTable, body_length_cm: float | None) -> float:
    if ft.px_per_cm:
        return ft.body_length_px / ft.px_per_cm
    if body_length_cm:
        return body_length_cm
    raise ValueError("a speed in cm/s needs the scale or the animal's length")


@dataclass(frozen=True)
class StretchAttend:
    """Holly et al. 2016 (MATSAP); defaults are their open-field values."""

    min_eccentricity: float = 0.90
    max_speed_cm_s: float = 12.0
    smooth_s: float = 0.1
    min_s: float = 0.5  # bouts of 0.5 s or less are dropped
    gap_s: float = 0.0
    name: str = "stretch-attend"
    citation: str = "Holly et al. 2016, Psychopharmacology 233:2899"

    @classmethod
    def plus_maze(cls) -> StretchAttend:
        return cls(min_eccentricity=0.89, max_speed_cm_s=8.0)

    def flags(self, ft: FeatureTable, body_length_cm: float | None = None) -> np.ndarray:
        ecc = _smooth(ft, "eccentricity", self.smooth_s)
        speed = _smooth(ft, "speed", self.smooth_s) * _cm_per_body(ft, body_length_cm)
        with np.errstate(invalid="ignore"):
            return (ecc > self.min_eccentricity) & (speed < self.max_speed_cm_s)

    def needs(self) -> list[str]:
        return ["eccentricity", "speed"]


@dataclass(frozen=True)
class NoseBeyondFloor:
    """Head dips (mazes) or rearing against the wall (open field)."""

    # defaults: best over Sturman et al.'s 5 plus-maze videos against 3 raters (session 19)
    min_reach: float = 0.06  # body lengths beyond the floor's edge
    max_wall_distance: float | None = None  # body centre at most this far inside the edge (None: anywhere)
    smooth_s: float = 0.1
    min_s: float = 0.4
    gap_s: float = 0.2
    name: str = "head dip"
    citation: str = "rule of this project; no published validation"

    @classmethod
    def wall_rearing(cls) -> NoseBeyondFloor:
        # best over Sturman et al.'s 20 open-field videos against 3 raters (session 19)
        return cls(min_reach=0.15, max_wall_distance=0.4, min_s=0.3, gap_s=0.5, name="rearing against the wall")

    def flags(self, ft: FeatureTable, body_length_cm: float | None = None) -> np.ndarray:
        reach = _smooth(ft, "nose_beyond_floor", self.smooth_s)
        with np.errstate(invalid="ignore"):
            out = reach > self.min_reach
            if self.max_wall_distance is not None:
                out &= _smooth(ft, "wall_distance", self.smooth_s) < self.max_wall_distance
        return out

    def needs(self) -> list[str]:
        return ["nose_beyond_floor"] + (["wall_distance"] if self.max_wall_distance is not None else [])


@dataclass(frozen=True)
class Grooming:
    # best over Sturman et al.'s plus-maze videos (open field: 1.6 and body_motion 1.0, but the rule
    # fails there; see docs/notes/behaviour-rules-against-three-raters.md)
    max_speed: float = 0.3  # body lengths/s
    max_elongation: float = 1.7
    min_body_motion: float = 0.0  # share of body per second; 0: not used
    smooth_s: float = 1.0
    min_s: float = 1.0
    gap_s: float = 0.5
    name: str = "grooming"
    citation: str = "rule of this project; thresholds set on Sturman et al. 2020's plus-maze raters"

    def flags(self, ft: FeatureTable, body_length_cm: float | None = None) -> np.ndarray:
        with np.errstate(invalid="ignore"):
            out = (_smooth(ft, "speed", self.smooth_s) < self.max_speed) & \
                  (_smooth(ft, "elongation", self.smooth_s) < self.max_elongation)
            if self.min_body_motion > 0:
                out &= _smooth(ft, "body_motion", self.smooth_s) > self.min_body_motion
        return out

    def needs(self) -> list[str]:
        return ["speed", "elongation"] + (["body_motion"] if self.min_body_motion > 0 else [])


Rule = StretchAttend | NoseBeyondFloor | Grooming


def detect(ft: FeatureTable, rule: Rule, body_length_cm: float | None = None) -> dict:
    """Bouts of the rule's behaviour, with the settings used and how much of the time was unknown."""
    missing = [n for n in rule.needs() if n not in ft.names]
    if missing:
        raise ValueError(f"{rule.name} needs {', '.join(missing)}, which these tracks do not give")
    flags = rule.flags(ft, body_length_cm) & ft.known
    step = 1.0 / RATE_HZ
    return {"behaviour": rule.name, "bouts": bouts_from_flags(ft.time_s, flags, rule.min_s, rule.gap_s, step),
            "settings": asdict(rule), "unknown_share": float(1.0 - ft.known.mean()) if len(ft.known) else 1.0}
