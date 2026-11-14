"""Ready-made short scenarios: one per standard arena and one per hard condition.

All are 640 x 480 at 30 frames per second and 12 s long (the absent-at-start one 16 s), so a
test suite can render them quickly. "Standard" means a dark animal clearly darker than a light
floor, even lighting, nothing covering the animal.
"""

from __future__ import annotations

from dataclasses import replace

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
)

_DURATION_S = 12.0


def standard_scenarios() -> dict[str, Scenario]:
    """Named scenarios, freshly built on every call."""
    of = Scenario(name="standard_open_field", duration_s=_DURATION_S, seed=1,
                  arena=ArenaSpec.open_field())
    out = {
        "standard_open_field": of,
        "standard_plus_maze": Scenario(name="standard_plus_maze", duration_s=_DURATION_S,
                                       seed=2, arena=ArenaSpec.plus_maze()),
        "standard_y_maze": Scenario(name="standard_y_maze", duration_s=_DURATION_S, seed=3,
                                    arena=ArenaSpec.y_maze()),
    }

    def hard(name: str, seed: int, **changes) -> None:
        out[name] = replace(of, name=name, seed=seed, **changes)

    hard("low_contrast", 10, animals=(MouseSpec(contrast=-5.0),))
    hard("light_on_dark", 11, animals=(MouseSpec(contrast=110.0),),
         arena=ArenaSpec.open_field(floor_grey=60.0))
    out["dark_on_dark"] = Scenario(name="dark_on_dark", duration_s=_DURATION_S, seed=12,
                                   arena=ArenaSpec.plus_maze(),
                                   animals=(MouseSpec(grey=120.0),))
    hard("sensor_noise", 13, conditions=Conditions(noise_sigma=8.0))
    hard("lighting_drift", 14, conditions=Conditions(drift=Drift(amplitude=0.25, period_s=8.0),
                                                     flicker_sigma=0.04))
    hard("uneven_light", 15, conditions=Conditions(gradient=Gradient(strength=0.4,
                                                                     angle_deg=30.0)))
    hard("glare", 16, conditions=Conditions(glare=Glare(centre_px=(260.0, 200.0),
                                                        radius_px=50.0, peak=110.0)))
    hard("shadow", 17, conditions=Conditions(shadow=Shadow()))
    hard("tether", 18, conditions=Conditions(tether=Tether(anchor_px=(330.0, 10.0))))
    hard("occluders", 19, conditions=Conditions(occluders=(
        Occluder(polygon=((300, 0), (335, 0), (335, 480), (300, 480)), grey=70.0),
        Occluder(polygon=((120, 40), (230, 40), (230, 140), (120, 140)), grey=110.0),
    )))
    hard("reflection", 20, conditions=Conditions(reflection=Reflection()))
    hard("dropped_frames", 21, conditions=Conditions(drop_probability=0.08))
    hard("absent_with_hand", 22, duration_s=16.0,
         conditions=Conditions(absent_s=5.0, hand=Hand()))
    hard("long_still", 23, animals=(MouseSpec(long_still_fraction=0.7),))
    hard("two_animals", 24, animals=(MouseSpec(name="mouse_a"), MouseSpec(name="mouse_b")))
    return out


def assay_scenarios() -> dict[str, Scenario]:
    """Full-length tests (five-minute plus mazes, an eight-minute Y-maze), for checking zone
    times, entry counts and the order of arm entries.

    * ``standard_plus_maze_5min``: the animal visits open and closed arms.
    * ``standard_plus_maze_5min_resting``: the animal settles in one closed arm after 20 s and
      stays there for 93% of the test (the case that first showed a resting animal being
      absorbed into the background).
    * ``dark_on_dark_plus_maze_5min``: a dark animal, little contrast in the closed arms.
    * ``standard_y_maze_8min`` and ``..._returns``: Y-maze tests of the usual length; the order of
      arm entries from tracking must equal the order from the true positions. The seeds were
      picked because the simulated animal changes arms often with them (about 8 arm visits; with
      most seeds it stays in one or two arms, and a real mouse makes 20 to 40 entries), and the
      second includes a return into the arm just left.
    """
    out = {
        "standard_plus_maze_5min": Scenario(name="standard_plus_maze_5min", duration_s=300.0, seed=33,
                                             arena=ArenaSpec.plus_maze()),
        "standard_plus_maze_5min_resting": Scenario(name="standard_plus_maze_5min_resting",
                                                     duration_s=300.0, seed=32,
                                                     arena=ArenaSpec.plus_maze()),
        "dark_on_dark_plus_maze_5min": Scenario(name="dark_on_dark_plus_maze_5min", duration_s=300.0,
                                                 seed=34, arena=ArenaSpec.plus_maze(),
                                                 animals=(MouseSpec(grey=120.0),)),
        "standard_y_maze_8min": Scenario(name="standard_y_maze_8min", duration_s=480.0, seed=42,
                                          arena=ArenaSpec.y_maze()),
        "standard_y_maze_8min_returns": Scenario(name="standard_y_maze_8min_returns", duration_s=480.0,
                                                  seed=55, arena=ArenaSpec.y_maze()),
    }
    return out
