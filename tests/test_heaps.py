"""Heaps of resting mice (home cage, step H2): who is counted in a heap without being found."""

from __future__ import annotations

import numpy as np

from vole.tracking.classical.heaps import mark_heaps


def _cage(heap_from: int, T: int = 600):  # noqa: ANN202
    """Four animals, 10 frames a second: 0-2 in a still shape of three from ``heap_from``, 3 never found."""
    t = np.arange(T) / 10.0
    size = np.zeros((T, 4))
    gx, gy = np.full((T, 4), np.nan), np.full((T, 4), np.nan)
    for a in range(3):
        size[:heap_from, a] = 1
        gx[:heap_from, a], gy[:heap_from, a] = 100 + 60 * a, 100.0
        size[heap_from:, a] = 3
        gx[heap_from:, a], gy[heap_from:, a] = 160.0, 100.0
    return size, gx, gy, t


def test_a_mouse_never_seen_is_in_a_heap_there_from_the_start():
    size, gx, gy, t = _cage(heap_from=0)
    heap, hx, _ = mark_heaps(size, gx, gy, t, np.ones(len(t), bool), body_px=90.0, heap_min=3)
    assert (heap[:, 3] == 4).all() and np.allclose(hx[:, 3], 160.0)


def test_a_heap_formed_later_does_not_take_a_mouse_never_seen():
    size, gx, gy, t = _cage(heap_from=300, T=1500)
    heap, hx, _ = mark_heaps(size, gx, gy, t, np.ones(len(t), bool), body_px=90.0, heap_min=3)
    assert (heap[:, 3] == 0).all() and np.isnan(hx[:, 3]).all()
    assert (heap[:, 0] == 3).sum() > 500 and heap[:, 0].max() == 3  # the three found ones are a heap
