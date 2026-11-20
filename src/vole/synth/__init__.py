"""Synthetic videos with exact ground truth, for measuring tracking accuracy.

Describe a video with a :class:`Scenario` (arena, animals, recording conditions), then call
:func:`render_scenario` to write the video, its ground truth as a :class:`vole.tracks.Tracks`,
and per-frame extras (how much of each animal is visible, its zone, its speed, overlap between
animals). :func:`standard_scenarios` gives short ready-made scenarios.
"""

from .presets import assay_scenarios, identity_scenarios, social_scenarios, standard_scenarios
from .render import RenderedFrame, SceneRenderer, SynthResult, render_scenario
from .scenario import (
    ArenaSpec,
    Conditions,
    Drift,
    Glare,
    Gradient,
    Hand,
    MouseSpec,
    Occluder,
    Reflection,
    Scenario,
    Shadow,
    Tether,
    load_scenario,
    save_scenario,
)

__all__ = [
    "ArenaSpec",
    "Conditions",
    "Drift",
    "Glare",
    "Gradient",
    "Hand",
    "MouseSpec",
    "Occluder",
    "Reflection",
    "RenderedFrame",
    "SceneRenderer",
    "Scenario",
    "Shadow",
    "SynthResult",
    "Tether",
    "assay_scenarios",
    "load_scenario",
    "render_scenario",
    "save_scenario",
    "social_scenarios",
    "identity_scenarios",
    "standard_scenarios",
]
