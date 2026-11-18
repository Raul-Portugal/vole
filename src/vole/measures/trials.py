"""Alternation across trials: one animal's T-maze videos, each a trial, taken in order.

In the discrete-trial T-maze (Deacon & Rawlins 2006; d'Isa et al. 2021) the animal is put in the
start arm for a sample run and then for several choice runs, and on each run it enters one goal arm.
A choice run is an alternation when its arm differs from the arm of the run before. The first run
is the sample: it has no run before it and is not scored. A run with no choice breaks the chain:
neither it nor the run after it is scored, and it is counted as a run without a choice.

Two scores are given, because they differ when a run has no choice:

* ``alternation_pct``: alternations / runs scored (each scored run compared with the one before);
  it goes on past a run without a choice.
* ``alternation_pct_complete``: the same, but only when every run has a choice, as in d'Isa et
  al. (2021), where a run over the time limit invalidates the whole session (alternations / 6 for a
  sample and six choice runs); empty otherwise.

Time limits (d'Isa et al. 2021): 60 s for the sample run and 180 s for each choice run. A run whose
choice came later than its limit counts as a run without a choice (``over_limit`` says how many).
"""

from __future__ import annotations

import math
import re
from typing import Any


def natural_key(name: str) -> list:
    """Sort key that puts T2 before T10 (numbers compared as numbers)."""
    return [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", name.lower())]


SAMPLE_LIMIT_S = 60.0  # d'Isa et al. 2021
CHOICE_LIMIT_S = 180.0


def trial_alternation(choices: list[str], latencies_s: list[float] | None = None,
                      sample_limit_s: float | None = SAMPLE_LIMIT_S,
                      choice_limit_s: float | None = CHOICE_LIMIT_S) -> dict[str, Any]:
    """Alternation over trials from the arms chosen, in trial order ("L", "R", or "" for none).

    With ``latencies_s`` (seconds from the start of each run to its choice), a choice later than the
    run's limit (the first run: ``sample_limit_s``; the others: ``choice_limit_s``; None: no limit)
    counts as no choice. Returns ``trials`` (all runs), ``choices`` (the arms in order, "-" for none),
    ``scored`` (runs compared with the run before), ``alternations``, ``alternation_pct`` (NaN when
    nothing was scored), ``no_choice`` (runs without a choice, over-limit runs included) and
    ``over_limit``."""
    arms = [c.strip().upper() for c in choices]
    over = 0
    if latencies_s is not None:
        for k, lat in enumerate(latencies_s[:len(arms)]):
            limit = sample_limit_s if k == 0 else choice_limit_s
            if limit is not None and arms[k] in ("L", "R") and lat is not None \
                    and math.isfinite(lat) and lat > limit:
                arms[k] = ""
                over += 1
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
        "over_limit": over,
        "alternation_pct_complete": (100.0 * alternations / scored
                                     if scored and all(a in ("L", "R") for a in arms) else math.nan),
    }
