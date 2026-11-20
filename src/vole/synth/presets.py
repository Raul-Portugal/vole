"""Ready-made short scenarios: one per standard arena and one per hard condition.

All are 640 x 480 at 30 frames per second and 12 s long (the absent-at-start one 16 s), so a
test suite can render them quickly. "Standard" means a dark animal clearly darker than a light
floor, even lighting, nothing covering the animal.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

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
        "standard_open_field_10min": Scenario(name="standard_open_field_10min", duration_s=600.0, seed=61,
                                              arena=ArenaSpec.open_field(), animals=(MouseSpec(unstick=True),)),
        "standard_zero_maze_5min": Scenario(name="standard_zero_maze_5min", duration_s=300.0, seed=62,
                                            arena=ArenaSpec.zero_maze(), animals=(MouseSpec(unstick=True),)),
        "covered_light_dark_5min": light_dark_covered("covered_light_dark_5min", seed=63),
        # a T-maze run longer than one trial (3 minutes, the choice-run cap of d'Isa et al. 2021), so that
        # the animal goes in and out of the arms several times
        "standard_t_maze_3min": Scenario(name="standard_t_maze_3min", duration_s=180.0, seed=68,
                                         arena=ArenaSpec.t_maze(), animals=(MouseSpec(unstick=True),)),
        # a Barnes maze acquisition trial (3 minutes, Pitts 2018): forty dark holes the animal walks over
        "standard_barnes_maze_3min": Scenario(
            name="standard_barnes_maze_3min", duration_s=180.0, seed=67, arena=ArenaSpec.barnes_maze(),
            animals=(MouseSpec(unstick=True),)),
        # a place-preference test session of the common length; three floors of different greys
        "standard_place_preference_15min": Scenario(
            name="standard_place_preference_15min", duration_s=900.0, seed=66, arena=ArenaSpec.place_preference(),
            animals=(MouseSpec(unstick=True),)),
        # a water-maze trial (60 s, the usual cap for mice): a mouse swims nearly all the time
        "standard_water_maze_60s": Scenario(
            name="standard_water_maze_60s", duration_s=60.0, seed=64, arena=ArenaSpec.water_maze(),
            animals=(MouseSpec(unstick=True, speed_cm_s=(12.0, 25.0), motionless_fraction=0.05),)),
        # the same with a ceiling light reflected on the water, the usual nuisance of a pool
        "glare_water_maze_60s": Scenario(
            name="glare_water_maze_60s", duration_s=60.0, seed=65, arena=ArenaSpec.water_maze(),
            animals=(MouseSpec(unstick=True, speed_cm_s=(12.0, 25.0), motionless_fraction=0.05),),
            conditions=Conditions(glare=Glare(centre_px=(260.0, 200.0), radius_px=35.0, peak=60.0))),
    }
    return out


def light_dark_cover(spec: ArenaSpec, width: int = 640, height: int = 480, grey: float = 35.0) -> Occluder:
    """A lid over the dark compartment of a :meth:`ArenaSpec.light_dark` box drawn centred in a
    ``width`` x ``height`` frame: the animal cannot be seen there."""
    a, b = spec.size_cm * spec.px_per_cm / 2, spec.arm_width_cm * spec.px_per_cm / 2
    cut = a - 2 * a / 3
    cx, cy = (width - 1) / 2, (height - 1) / 2
    t = spec.wall_cm * spec.px_per_cm  # the lid rests on the walls
    return Occluder(polygon=((cx + cut, cy - b - t), (cx + a + t, cy - b - t), (cx + a + t, cy + b + t),
                             (cx + cut, cy + b + t)), grey=grey)


def light_dark_covered(name: str, seed: int, duration_s: float = 300.0) -> Scenario:
    """A light/dark box whose dark compartment is covered."""
    spec = ArenaSpec.light_dark()
    return Scenario(name=name, duration_s=duration_s, seed=seed, arena=spec, animals=(MouseSpec(unstick=True),),
                    conditions=Conditions(occluders=(light_dark_cover(spec),)))


def social_scenarios(group: str = "test") -> dict[str, Scenario]:
    """Animals sharing an open field (milestone 6): look-alike pairs that seek each other and touch,
    a pair that also climbs over each other, a pair told apart by coat (one mouse paler), three and four
    mice. ``group="tune"`` gives the videos the contact rules were set on; ``"test"`` (the harness's
    ``social`` suite) gives others, made the same way with other seeds, kept for checking."""
    seeds = {"tune": 300, "test": 500}[group]

    def mice(n: int, sep: float | None = 0.4, greys: tuple[float, ...] = ()) -> tuple[MouseSpec, ...]:
        out = []
        for k in range(n):
            kw = {"contrast": greys[k]} if k < len(greys) else {}
            out.append(MouseSpec(name=f"mouse_{k + 1}", unstick=True, min_separation_lengths=sep,
                                 follow=None if k == 0 else k - 1, **kw))
        return tuple(out)

    def sc(name: str, i: int, animals: tuple[MouseSpec, ...], minutes: float = 3.0) -> Scenario:
        return Scenario(name=name, duration_s=60.0 * minutes, seed=seeds + i, arena=ArenaSpec.open_field(),
                        animals=animals)

    out = [
        sc("social_pair", 1, mice(2)),
        sc("social_pair_b", 2, mice(2)),
        sc("social_pair_climbing", 3, mice(2, sep=0.15)),
        sc("social_pair_marked", 4, mice(2, greys=(-90.0, -50.0))),
        sc("social_trio", 5, mice(3)),
        sc("social_four", 6, mice(4), minutes=2.0),
    ]
    return {(f"tune_{s.name}" if group == "tune" else s.name): s for s in out}


def identity_scenarios(group: str = "test", grey: float = 12.0) -> dict[str, Scenario]:
    """Animals sharing an open field that differ a little, as real mice of one strain do (learned
    identity, session 17): each mouse a few per cent longer or shorter than the others and two faint
    marks of its own (``grey`` levels lighter or darker than its body, a fifth to a third of its width
    across). The same movements as :func:`social_scenarios`; ``group`` as there."""
    seeds = {"tune": 300, "test": 500}[group]

    def mice(n: int, seed: int, sep: float = 0.4) -> tuple[MouseSpec, ...]:
        rng = np.random.default_rng(seed + 7000)
        lengths = 9.0 + rng.uniform(-0.4, 0.4, n)
        out = []
        for k in range(n):
            marks = tuple((float(rng.uniform(0.2, 0.75)), float(rng.uniform(-0.6, 0.6)),
                           float(rng.uniform(0.2, 0.33)), float(rng.choice([-1, 1]) * grey))
                          for _ in range(2))
            out.append(MouseSpec(name=f"mouse_{k + 1}", unstick=True, min_separation_lengths=sep,
                                 follow=None if k == 0 else k - 1, length_cm=float(lengths[k]), marks=marks))
        return tuple(out)

    def sc(name: str, i: int, n: int, sep: float = 0.4, minutes: float = 3.0) -> Scenario:
        return Scenario(name=name, duration_s=60.0 * minutes, seed=seeds + i, arena=ArenaSpec.open_field(),
                        animals=mice(n, seeds + i, sep))

    out = [
        sc("ident_pair", 1, 2),
        sc("ident_pair_climbing", 3, 2, sep=0.15),
        sc("ident_trio", 5, 3),
        sc("ident_four", 6, 4, minutes=2.0),
    ]
    return {(f"tune_{s.name}" if group == "tune" else s.name): s for s in out}
