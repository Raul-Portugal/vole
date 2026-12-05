"""Heaps of resting animals in a home cage: which animals are in one, so that no position is made up for them
(docs/HOMECAGE.md, step H2).

Four mice asleep in a heap make one shape; split four ways by its size, the parts are guesses, not mice. The
tracker gives, for each animal and frame, how many animals share its shape and the shape's middle. A shape of at
least ``heap_min`` animals is a heap where it stays put: its middle stays within ``HEAP_STILL`` body lengths on
``HEAP_STILL_SHARE`` of the frames within ``HEAP_WINDOW_S`` either side. Awake mice bunched together move on
within seconds, and their split positions stay reported (as for every test, with the contact listed where names
may have been exchanged). An animal found nowhere and last seen within ``HEAP_PRESUME`` body lengths of the heap
is counted in it: a heap of four often has the size of three. An animal not seen yet in the file is counted in it
only when a heap was there within ``HEAP_START_S`` of the file's first analysed frame (mice asleep in a heap when the
recording starts; the heap may break for a while and come back), until the animal is first seen; a heap that forms
later does not take a mouse that was out of sight before it formed (in a shelter, say).
"""

from __future__ import annotations

import numpy as np

HEAP_WINDOW_S = 30.0
HEAP_STILL = 0.05
HEAP_STILL_SHARE = 0.8
HEAP_PRESUME = 1.5
HEAP_START_S = 10.0


def mark_heaps(size: np.ndarray, gx: np.ndarray, gy: np.ndarray, time_s: np.ndarray, analysed: np.ndarray,
               body_px: float, heap_min: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``size`` (T, n): animals sharing each animal's shape (0 not found); ``gx``, ``gy``: the shape's middle.
    Returns ``heap_size`` (T, n; 0 when not in a heap) and the shape middles with the heap's middle given to the
    animals counted in a heap without being found."""
    T, n = size.shape
    gx, gy = gx.copy(), gy.copy()
    big = np.full((T, 2), np.nan)  # the middle of each frame's largest shape of at least heap_min animals
    best = np.where(size >= heap_min, size, 0)
    has = best.max(1) > 0
    who = best.argmax(1)
    big[has, 0] = gx[has, who[has]]
    big[has, 1] = gy[has, who[has]]
    fps = (T - 1) / max(float(time_s[-1] - time_s[0]), 1e-9) if T > 1 else 1.0
    w = max(1, int(round(HEAP_WINDOW_S * fps)))
    near = np.zeros(T)
    count = np.zeros(T)
    for o in range(-w, w + 1, max(1, w // 15)):  # a few frames of the window are enough
        lo, hi = max(0, -o), min(T, T - o)
        idx = np.arange(lo, hi)
        d = np.hypot(big[idx + o, 0] - big[idx, 0], big[idx + o, 1] - big[idx, 1])
        count[idx] += 1
        near[idx] += np.isfinite(d) & (np.nan_to_num(d, nan=np.inf) <= HEAP_STILL * body_px)
    heap_frame = has & (near >= HEAP_STILL_SHARE * np.maximum(count, 1))
    heap = np.zeros((T, n), np.float32)
    last = np.full((n, 2), np.nan)  # where each animal was last found
    ok = np.flatnonzero(analysed)
    first = (ok[0] if len(ok) else 0)
    early = ok[(time_s[ok] - time_s[first]) <= HEAP_START_S] if len(ok) else ok
    from_start = bool(heap_frame[early].any())  # a heap when the recording began
    for f in range(T):
        if not analysed[f]:
            continue
        if heap_frame[f]:
            c = big[f]
            inside = [a for a in range(n) if size[f, a] >= heap_min
                      and abs(gx[f, a] - c[0]) < 1e-3 and abs(gy[f, a] - c[1]) < 1e-3]
            for a in range(n):
                seen = np.isfinite(last[a, 0])
                if size[f, a] == 0 and ((not seen and from_start)
                                        or (seen and np.hypot(*(last[a] - c)) <= HEAP_PRESUME * body_px)):
                    inside.append(a)
                    gx[f, a], gy[f, a] = c
            heap[f, inside] = len(inside)
        found = size[f] > 0
        last[found, 0], last[found, 1] = gx[f, found], gy[f, found]
    return heap, gx, gy
