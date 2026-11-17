"""Alternation across trials: one animal's T-maze videos, each a trial, taken in order.

In the discrete-trial T-maze (Deacon & Rawlins 2006; d'Isa et al. 2021) the animal is put in the
start arm for a sample run and then for several choice runs, and on each run it enters one goal arm.
A choice run is an alternation when its arm differs from the arm of the run before. The first run
is the sample: it has no run before it and is not scored. A run with no choice breaks the chain:
neither it nor the run after it is scored, and it is counted as a run without a choice.
"""

from __future__ import annotations

import math
from typing import Any


def trial_alternation(choices: list[str]) -> dict[str, Any]:
    """Alternation over trials from the arms chosen, in trial order ("L", "R", or "" for none).

    Returns ``trials`` (all runs), ``choices`` (the arms in order, "-" for none), ``scored`` (runs
    compared with the run before), ``alternations``, ``alternation_pct`` (NaN when nothing was
    scored) and ``no_choice`` (runs without a choice)."""
    arms = [c.strip().upper() for c in choices]
    scored = alternations = 0
    for prev, now in zip(arms, arms[1:], strict=False):
        if prev in ("L", "R") and now in ("L", "R"):
            scored += 1
            alternations += prev != now
    return {
        "trials": len(arms),
        "choices": " ".join(a if a in ("L", "R") else "-" for a in arms),
        "scored": scored,
        "alternations": alternations,
        "alternation_pct": 100.0 * alternations / scored if scored else math.nan,
        "no_choice": sum(1 for a in arms if a not in ("L", "R")),
    }
