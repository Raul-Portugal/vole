"""Body shape measures: the inside distance used to find the ends of a silhouette."""

from __future__ import annotations

import numpy as np


def test_distance_inside_matches_the_plain_ring_loop():
    """The OpenCV-only growth gives exactly the distances of the plain ring-by-ring loop it replaced, including its
    stop at the first ring that adds nothing (a diagonal-only link is not crossed on a cross step)."""
    import cv2

    from vole.tracking.classical import shape

    def plain(mask, seeds):  # noqa: ANN001, ANN202
        m = mask.astype(np.uint8)
        reached = (seeds & mask).astype(np.uint8)
        dist = np.full(mask.shape, np.inf, np.float32)
        dist[reached > 0] = 0.0
        step = 0
        while True:
            grown = cv2.dilate(reached, shape._CROSS if step % 2 == 0 else shape._SQUARE) & m
            new = grown > reached
            if not new.any():
                return dist
            step += 1
            dist[new] = step
            reached = grown

    rng = np.random.default_rng(0)
    for _ in range(150):
        m = np.zeros((70, 80), np.uint8)
        cv2.ellipse(m, (int(rng.integers(25, 55)), int(rng.integers(25, 45))), (int(rng.integers(8, 25)),
                    int(rng.integers(4, 10))), float(rng.uniform(0, 180)), 0, 360, 1, -1)
        cv2.line(m, (40, 35), (int(rng.integers(0, 80)), int(rng.integers(0, 70))), 1, int(rng.integers(1, 3)))
        m = m.astype(bool)
        m[rng.integers(0, 70, 3), rng.integers(0, 80, 3)] = True  # stray pixels, some only diagonally linked
        ys, xs = np.nonzero(m)
        seeds = np.zeros_like(m)
        k = rng.integers(len(ys))
        seeds[ys[k], xs[k]] = True
        a, b = plain(m, seeds), shape.distance_inside(m, seeds)
        assert np.array_equal(a, b)
        lim = shape.distance_inside(m, seeds, max_steps=5)
        assert np.array_equal(np.where(a <= 5, a, np.inf), lim)
    assert np.isinf(shape.distance_inside(np.zeros((5, 5), bool), np.zeros((5, 5), bool))).all()
