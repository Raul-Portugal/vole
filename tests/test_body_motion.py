"""The body_motion signal: travel is removed, movement inside the body counts."""

import numpy as np

from vole.tracking.classical.motion import LAG_S, BodyMotion, _Seen, motion_between


def _picture(cx: int, cy: int, inside: int = 40, patch: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    pic = np.full((120, 160), 200, np.uint8)
    core = np.zeros((20, 40), bool)
    core[:] = True
    pic[cy - 10:cy + 10, cx - 20:cx + 20] = inside
    pic[cy - 10:cy + 10, cx - 20:cx + 20:4] = inside + 30  # stripes: texture that travels with the body
    if patch is not None:
        pic[cy - 5:cy + 5, cx + 5:cx + 15] = patch  # something moving over the body (a paw)
    return pic, core


def _seen(t: float, cx: int, cy: int, **kw) -> _Seen:
    pic, core = _picture(cx, cy, **kw)
    return _Seen(t, pic, core, cx - 20, cy - 10, (float(cx), float(cy)))


def test_travel_alone_is_not_motion():
    noise = np.ones((120, 160), np.float32)
    v = motion_between(_seen(0.2, 70, 60), _seen(0.0, 60, 55), noise, 3.0)
    assert v == 0.0


def test_movement_inside_the_body_counts():
    noise = np.ones((120, 160), np.float32)
    v = motion_between(_seen(0.2, 60, 55, patch=120), _seen(0.0, 60, 55), noise, 3.0)
    # the patch is 100 of 800 body pixels, over 0.2 s: 0.625 of the body per second
    assert abs(v - 100 / 800 / 0.2) < 1e-6


def test_compares_frames_a_fixed_time_apart_and_forgets_gaps():
    noise = np.ones((120, 160), np.float32)
    bm = BodyMotion(noise, 3.0, typical_step_s=0.04)
    values = []
    for k in range(10):
        pic, core = _picture(60, 55, patch=120 if k % 2 else None)
        values.append(bm.add(k * 0.04, pic, core, 40, 45, (60.0, 55.0)))
    assert np.isnan(values[:5]).all()  # nothing 0.2 s earlier yet
    assert not np.isnan(values[5:]).any()
    bm.lost()
    pic, core = _picture(60, 55)
    assert np.isnan(bm.add(10 * 0.04, pic, core, 40, 45, (60.0, 55.0)))
    assert LAG_S == 0.2


def test_edge_of_picture_is_safe():
    noise = np.ones((120, 160), np.float32)
    v = motion_between(_seen(0.2, 21, 11), _seen(0.0, 139, 109), noise, 3.0)
    assert np.isnan(v) or v >= 0
