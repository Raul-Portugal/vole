"""Going to a stretch of the video (a marked moment, a contact, a difference, a bout): one rule for every
list in the application. No Qt.

The video goes to a second before the stretch begins, so the user sees it happen from the start (the
owner's notes, 2026-11-24: lists jumped to the end of a stretch, or to its first frame with nothing
before it). Next and Previous move by item, not by position, so the second of lead-in before an item
does not send "Next" back to the item already shown.
"""

from __future__ import annotations

import numpy as np

LEAD_IN_S = 1.0  # seconds shown before a stretch begins
CONTACT_TAIL_S = 0.5  # a contact plays on this long after it ends, where the names are judged


def lead_in(start_s: float, floor_s: float = 0.0, lead_s: float = LEAD_IN_S) -> float:
    """The time to show when going to a stretch that begins at ``start_s``."""
    return max(float(start_s) - lead_s, float(floor_s))


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Each run of True values as (first row, last row)."""
    m = np.asarray(mask, bool)
    if not m.any():
        return []
    edges = np.diff(np.concatenate([[0], m.astype(np.int8), [0]]))
    starts = np.flatnonzero(edges == 1)
    stops = np.flatnonzero(edges == -1) - 1
    return list(zip(starts.tolist(), stops.tolist(), strict=True))


def step(starts_s: np.ndarray | list[float], stops_s: np.ndarray | list[float], selected: int | None,
         now_s: float, direction: int, lead_s: float = LEAD_IN_S) -> int | None:
    """Which item Next (``direction`` 1) or Previous (-1) goes to.

    While the video is still within the item last gone to (from its lead-in to its end), the step is from
    that item; otherwise from where the video is now: the first item beginning after it, or the last one
    beginning before it. None when there is no such item."""
    starts = np.asarray(starts_s, float)
    stops = np.asarray(stops_s, float)
    n = len(starts)
    if n == 0:
        return None
    if selected is not None and 0 <= selected < n and starts[selected] - lead_s - 1e-6 <= now_s <= stops[selected] + 1e-6:
        k = selected + direction
        return k if 0 <= k < n else None
    if direction > 0:
        later = np.flatnonzero(starts > now_s + 1e-6)
        return int(later[0]) if len(later) else None
    earlier = np.flatnonzero(starts < now_s - 1e-6)
    return int(earlier[-1]) if len(earlier) else None


def block_start(time_s: np.ndarray, flagged: np.ndarray, t: float, tolerance_s: float = 0.0) -> float | None:
    """The start of the flagged stretch at (or within ``tolerance_s`` of) time ``t``, or None when ``t`` is not
    in one: a click on a narrow red or yellow mark of a strip goes to where that mark begins."""
    time_s = np.asarray(time_s, float)
    flagged = np.asarray(flagged, bool)
    if not len(time_s):
        return None
    on_screen = max(int(np.searchsorted(time_s, t, side="right")) - 1, 0)  # the frame shown at time t
    if flagged[on_screen]:
        i = on_screen
    else:
        near = np.flatnonzero(flagged & (np.abs(time_s - t) <= tolerance_s))
        if not len(near):
            return None
        i = int(near[np.argmin(np.abs(time_s[near] - t))])
    while i > 0 and flagged[i - 1]:
        i -= 1
    return float(time_s[i])

MIN_DIFFERENCE_S = 1.0  # Next/Previous difference skip shorter ones (crossings produce them by design)
WATCH_SPEEDS = (0.5, 1.0, 2.0, 4.0)
