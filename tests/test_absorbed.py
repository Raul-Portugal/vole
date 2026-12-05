"""Animals absorbed into the learned arena, repaired with other recordings' frames (home cage, step H2)."""

from __future__ import annotations

import numpy as np

from vole.tracking.classical.absorbed import repair_absorbed
from vole.tracking.classical.background import BackgroundModel


def _bg(level: np.ndarray) -> BackgroundModel:
    return BackgroundModel(level=level.astype(np.float32), noise=np.full(level.shape, 2.0, np.float32),
                           polarity="dark", n_samples=50)


def test_heap_absorbed_is_taken_out_but_old_nest_is_not_brought_back():
    rng = np.random.default_rng(0)
    h, w = 80, 120
    floor = np.zeros((h, w), bool)
    floor[5:75, 5:115] = True
    bedding = 150.0 + rng.normal(0, 1.5, (h, w))
    own = bedding.copy()
    own[30:44, 20:40] = 50.0  # a heap asleep the whole file: in this file's "empty" arena
    others = np.repeat(bedding[None], 40, axis=0) + rng.normal(0, 2.0, (40, h, w))
    # the nest used to be on the right (bright), in the earlier hours only; now there is bedding
    others[:25, 30:50, 80:105] = 230.0
    others[:10, 30:44, 20:40] = 50.0  # the heap was there in some of the other hours too
    fixed, rec = repair_absorbed(_bg(own), others.astype(np.uint8), floor, floor, 4.0, 3.0, expected_area=120.0)
    assert rec["patches"] == 1
    assert np.all(fixed.level[32:42, 22:38] > 140)  # the heap's spot is floor again
    assert np.allclose(fixed.level[30:50, 80:105], own[30:50, 80:105])  # the old nest is not brought back
    assert np.allclose(fixed.level[60:70, 60:100], own[60:70, 60:100])


def test_nothing_changes_without_an_absorbed_animal():
    rng = np.random.default_rng(1)
    level = 150.0 + rng.normal(0, 1.5, (60, 60))
    floor = np.ones((60, 60), bool)
    others = (np.repeat(level[None], 20, axis=0) + rng.normal(0, 2, (20, 60, 60))).astype(np.uint8)
    others[:, 10:20, 10:30] = 40  # a dark thing in the other hours only: never added to this file's arena
    bg = _bg(level)
    fixed, rec = repair_absorbed(bg, others, floor, floor, 4.0, 3.0, expected_area=80.0)
    assert rec["repaired_px"] == 0 and fixed is bg


def test_heaps_need_to_stay_put_and_take_in_the_unseen_mouse():
    from vole.tracking.classical.heaps import mark_heaps

    fps, T, n = 10.0, 1200, 4
    t = np.arange(T) / fps
    size = np.zeros((T, n), np.float32)
    gx = np.full((T, n), np.nan, np.float32)
    gy = np.full((T, n), np.nan, np.float32)
    # first minute: three mice asleep in one still shape, the fourth never seen (a heap of four looks like three)
    size[:600, :3], gx[:600, :3], gy[:600, :3] = 3, 100.0, 50.0
    # second minute: three awake mice bunched together, wandering about
    size[600:, :3] = 3
    gx[600:, :3] = (100 + 60 * np.sin(np.arange(600) / 20.0))[:, None]
    gy[600:, :3] = 50.0
    size[600:, 3], gx[600:, 3], gy[600:, 3] = 1, 300.0, 50.0
    heap, hx, _ = mark_heaps(size, gx, gy, t, np.ones(T, bool), body_px=100.0, heap_min=3)
    assert (heap[:300] == 4).all() and np.allclose(hx[:300, 3], 100.0)  # the unseen mouse counted in the heap
    assert (heap[700:] == 0).all()  # bunched awake mice are not a heap: their positions stay
