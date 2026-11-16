"""Does tracking error change the assay numbers?

The zone measures (time in each zone, entries into each zone) are computed twice with the
product's own code and default rule: once from the tracker's output and once from the true
track. The two are compared, so a perfect tracker scores zero error by construction and any
difference is caused by tracking alone (see docs/notes/compare-a-measure-with-itself-on-the-truth.md).

Bars (docs/DESIGN.md section 12): every zone's time within 1% of the test, entries exact.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from vole.agreement import edit_distance
from vole.arena import Arena
from vole.measures import AssayDefinition, MeasureSpec, compute_assay
from vole.measures.engine import _entry_times, count_alternations, entry_sequence, sequence_text
from vole.measures.kinematics import MotionRule
from vole.measures.zones import ZoneRule
from vole.tracks import Tracks

ENTRY_MATCH_TOLERANCE_S = 1.0


def zone_definition(zone_names: list[str], hidden_zone: str = "") -> AssayDefinition:
    """Time in and entries into every zone, with the default zone rule, over the whole video.
    With ``hidden_zone`` (a light/dark box's covered dark compartment) time out of sight beside
    that zone counts as time in it, as the assay itself does."""
    measures = [MeasureSpec("unknown_time", "Time not accounted for", "time_unknown", "s", "")]
    for z in zone_names:
        measures.append(MeasureSpec(f"time__{z}", f"Time in {z}", "time_in", "s", "", (z,)))
        measures.append(MeasureSpec(f"entries__{z}", f"Entries into {z}", "entries", "count", "", (z,)))
    return AssayDefinition(
        id="harness_zones", name="Zone check", version=1, arena_kind="custom", duration_s=None,
        zone_rule=ZoneRule(hidden_zone=hidden_zone), motion_rule=MotionRule(), measures=measures,
    )


def _unmatched(got: list[float], want: list[float], tolerance_s: float) -> int:
    """Entries on either side with no partner on the other within ``tolerance_s`` (each entry
    may be used once; both lists are in time order)."""
    i = j = matched = 0
    while i < len(got) and j < len(want):
        if abs(got[i] - want[j]) <= tolerance_s:
            matched += 1
            i += 1
            j += 1
        elif got[i] < want[j]:
            i += 1
        else:
            j += 1
    return (len(got) - matched) + (len(want) - matched)


def assay_measures(
    pred: Tracks, truth: Tracks, zones: dict[str, np.ndarray], px_per_cm: float | None,
) -> dict[str, Any]:
    """Zone times and entries from the tracker against the same from the truth."""
    if not zones or not px_per_cm or pred.n_frames != truth.n_frames or truth.n_frames < 2:
        return {}
    arena = Arena("harness", dict(zones), px_per_cm=px_per_cm)
    hidden = "dark" if {"light", "dark"} <= set(arena.zone_names) else ""
    definition = zone_definition(arena.zone_names, hidden)
    start = float(truth.time_s[0])
    got = compute_assay(pred, arena, definition, start_s=start)
    want = compute_assay(truth, arena, definition, start_s=start)
    window = want.values["window_duration"]
    if window <= 0:
        return {}

    per_zone: dict[str, dict[str, float]] = {}
    worst_time = 0.0
    wrong = unmatched = total_true = 0
    for k, z in enumerate(arena.zone_names):
        t_got, t_want = got.values[f"time__{z}"], want.values[f"time__{z}"]
        e_got, e_want = int(got.values[f"entries__{z}"]), int(want.values[f"entries__{z}"])
        per_zone[z] = {"time_truth_s": t_want, "time_tracker_s": t_got,
                       "entries_truth": e_want, "entries_tracker": e_got}
        worst_time = max(worst_time, abs(t_got - t_want))
        wrong += abs(e_got - e_want)
        total_true += e_want
        unmatched += _unmatched(_entry_times(got.occupancy, {k}), _entry_times(want.occupancy, {k}),
                                ENTRY_MATCH_TOLERANCE_S)
    unknown_diff = abs(got.values["unknown_time"] - want.values["unknown_time"])
    same_zone = float(np.sum(want.occupancy.dt[got.occupancy.zone == want.occupancy.zone]) / window)
    return _arm_sequences(got.occupancy, want.occupancy, arena.zone_names, start) | {
        "window_s": window,
        "zones": per_zone,
        "time_worst_zone_error_s": worst_time,
        "time_worst_zone_error_percent_of_test": 100.0 * max(worst_time, unknown_diff) / window,
        "entries_truth_total": total_true,
        "entries_wrong": wrong,  # sum over zones of |count from tracker - count from truth|
        "entries_unmatched_within_1s": unmatched,  # stricter: also catches a miss cancelled by an extra
        "share_of_time_in_same_zone": same_zone,
    }


def _arm_sequences(got: Any, want: Any, zone_names: list[str], start_s: float) -> dict[str, Any]:
    """For a maze whose zones are called ``arm_...``: the order of arm entries from the tracker
    against the order from the truth, and the alternation percentage each gives. Empty for
    other arenas (the plus maze names its arms ``open_...`` and ``closed_...``)."""
    arms = {i for i, z in enumerate(zone_names) if z.startswith("arm_")}
    if len(arms) < 3:
        return {}
    out: dict[str, Any] = {}
    seqs = []
    for key, occ in (("tracker", got), ("truth", want)):
        seq = [z for z, _ in entry_sequence(occ, arms, start_s, float("inf"))[1]]
        seqs.append(seq)
        possible = len(seq) - (len(arms) - 1)
        out[f"arm_sequence_{key}"] = sequence_text(seq)
        out[f"alternation_pct_{key}"] = (100.0 * count_alternations(seq, len(arms)) / possible
                                         if possible > 0 else float("nan"))
    out["arm_sequence_differences"] = edit_distance(*seqs)
    return out
