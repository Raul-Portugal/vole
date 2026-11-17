"""How much an assay's numbers depend on exactly where the arena was drawn.

Nobody places an arena outline to the pixel. Recomputing the measures from the same tracks with
the outline moved a few pixels left, right, up and down shows how much of each number rests on
that placement (see docs/notes/arena-fit-moves-plus-maze-numbers.md).
"""

from __future__ import annotations

import math

from vole.arena import Arena
from vole.tracks import Tracks

from .engine import AssayDefinition, compute_assay


def shifted(arena: Arena, dx: float, dy: float) -> Arena:
    """The same arena moved by ``(dx, dy)`` pixels."""
    return Arena(name=arena.name, zones={k: v + [dx, dy] for k, v in arena.zones.items()},
                 px_per_cm=arena.px_per_cm, groups={k: list(v) for k, v in arena.groups.items()},
                 kind=arena.kind, notes=arena.notes,
                 layers={layer: {k: v + [dx, dy] for k, v in zones.items()} for layer, zones in arena.layers.items()},
                 roles={k: list(v) for k, v in arena.roles.items()}, background=arena.background)


def shift_sensitivity(
    tracks: Tracks, arena: Arena, definition: AssayDefinition, start_s: float | None = None,
    duration_s: float | None = None, shift_px: float = 3.0, measures: tuple[str, ...] | None = None,
) -> dict[str, dict[str, float]]:
    """Each measure as computed, and the smallest and largest value it takes when the arena is
    moved by ``shift_px`` pixels in each of the four directions.

    Returns ``{measure id: {"value", "min", "max"}}``; ``min`` and ``max`` include the value as
    computed. Measures that are undefined (NaN) in a variant are left out of its range.
    """
    ids = list(measures) if measures is not None else [m.id for m in definition.measures]
    base = compute_assay(tracks, arena, definition, start_s=start_s, duration_s=duration_s).values
    variants = [compute_assay(tracks, shifted(arena, dx, dy), definition, start_s=start_s,
                              duration_s=duration_s).values
                for dx, dy in ((shift_px, 0), (-shift_px, 0), (0, shift_px), (0, -shift_px))]
    out: dict[str, dict[str, float]] = {}
    for key in ids:
        seen = [v[key] for v in (base, *variants) if not math.isnan(v[key])]
        out[key] = {"value": base[key], "min": min(seen) if seen else math.nan,
                    "max": max(seen) if seen else math.nan}
    return out
