"""The learned splitter's NumPy side (vole.tracking.split): cut-out geometry, centres, grouping pixels."""

from __future__ import annotations

import numpy as np
import pytest

from vole.tracking.split import (
    CROP,
    OUT_STRIDE,
    SplitCrop,
    find_centres,
    group_pixels,
    network_input,
)


def test_crop_maps_frame_to_crop_and_back():
    c = SplitCrop.around(100, 50, 40, 30, length_px=60)
    xy = np.array([[120.0, 65.0], [100.0, 50.0]])
    assert np.allclose(c.to_frame(c.to_crop(xy)), xy)
    assert np.allclose(c.to_crop(np.array([[120.0, 65.0]])), [[CROP / 2, CROP / 2]])  # the box's centre
    assert c.scale * CROP == pytest.approx(2.4 * 60)  # the side spans 2.4 animal lengths


def test_input_is_scaled_picture_and_shape():
    g = np.full((200, 300), 120, np.uint8)
    g[90:110, 140:180] = 30
    m = np.zeros(g.shape, bool)
    m[90:110, 140:180] = True
    c = SplitCrop.around(140, 90, 40, 20, 50)
    x = network_input(g, m, c)
    assert x.shape == (2, CROP, CROP) and x.dtype == np.float32
    assert x[1].max() == 1 and x[1, CROP // 2, CROP // 2] == 1 and x[1, 0, 0] == 0
    assert x[0, CROP // 2, CROP // 2] < x[0, 0, 0]  # the dark animal below the floor


def _blob(h, w, u, v, s=2.0):
    vv, uu = np.mgrid[0:h, 0:w]
    return np.exp(-((uu - u) ** 2 + (vv - v) ** 2) / (2 * s * s))


def test_centres_strongest_first_and_apart():
    H = CROP // OUT_STRIDE
    cm = np.maximum(_blob(H, H, 20, 30), 0.6 * _blob(H, H, 44, 30))
    c = find_centres(cm, 2, length_crop_px=50)
    assert len(c) == 2
    assert np.allclose(c[0], (np.array([20, 30]) + 0.5) * OUT_STRIDE - 0.5)
    assert len(find_centres(cm, 3, 50)) == 2  # no third centre
    assert len(find_centres(0.1 * cm, 2, 50)) == 0  # too faint


def test_pixels_go_to_the_centre_their_step_points_at():
    H = CROP // OUT_STRIDE
    centres = np.array([[40.0, 64.0], [88.0, 64.0]])
    off = np.zeros((2, H, H), np.float32)
    L = 50.0
    # every pixel's step points to the right-hand centre, even pixels nearer the left one
    vv, uu = np.mgrid[0:H, 0:H]
    pu, pv = (uu + 0.5) * OUT_STRIDE - 0.5, (vv + 0.5) * OUT_STRIDE - 0.5
    off[0] = (88.0 - pu) / L
    off[1] = (64.0 - pv) / L
    pix = np.array([[50.0, 64.0], [70.0, 60.0]])
    assert group_pixels(pix, off, centres, L).tolist() == [1, 1]
    off[:] = 0  # no step: nearest centre
    assert group_pixels(pix, off, centres, L).tolist() == [0, 1]
