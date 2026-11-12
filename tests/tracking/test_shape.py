"""Shape analysis on drawn silhouettes where the right answer is known by construction."""

import cv2
import numpy as np
import pytest

from vole.tracking.classical.shape import analyse_shape, distance_inside


def draw_mouse(angle_deg: float, tail: bool = True, bend_deg: float = 0.0, scale: float = 1.0,
               size: int = 240) -> tuple[np.ndarray, np.ndarray, dict]:
    """A top-view mouse silhouette: oval rump, narrower head with a pointed snout, thin tail.

    Returns ``(core, loose, truth)``; ``core`` has no tail, ``loose`` includes it.
    Truth points are where they were drawn. Angle 0 faces right; positive turns clockwise on
    screen (image coordinates).
    """
    c = np.array([size / 2, size / 2])
    a = np.radians(angle_deg)
    u = np.array([np.cos(a), np.sin(a)])  # body direction, tail to nose
    hb = np.radians(angle_deg + bend_deg)
    uh = np.array([np.cos(hb), np.sin(hb)])  # head direction (may be bent)
    s = scale
    rump = c - u * 8 * s
    shoulder = c + u * 14 * s
    snout = shoulder + uh * 20 * s
    tail_base = c - u * 26 * s
    body = np.zeros((size, size), np.uint8)
    cv2.ellipse(body, (int(round(rump[0])), int(round(rump[1]))), (int(18 * s), int(12 * s)),
                angle_deg, 0, 360, 255, -1)
    cv2.circle(body, (int(round(shoulder[0])), int(round(shoulder[1]))), int(9 * s), 255, -1)
    perp = np.array([-uh[1], uh[0]])
    tri = np.array([shoulder + perp * 8 * s, shoulder - perp * 8 * s, snout]).round().astype(np.int32)
    cv2.fillConvexPoly(body, tri, 255)
    loose = body.copy()
    if tail:
        pts = [tail_base + u * 2 * s]
        for k in range(1, 9):  # a gently curving tail, 48*s long
            pts.append(tail_base - u * 6 * s * k + np.array([-u[1], u[0]]) * 1.2 * s * k * np.sin(k / 3))
        cv2.polylines(loose, [np.array(pts).round().astype(np.int32)], False, 255, max(2, int(2 * s)))
    return body > 0, loose > 0, {"nose": snout, "tail_base": tail_base, "angle": a + np.radians(bend_deg) / 2}


def test_distance_inside_goes_around_corners():
    # an L-shaped corridor 3 px wide: straight-line distance between the ends is ~28 px,
    # but travelling inside it is ~40 px
    m = np.zeros((30, 30), bool)
    m[2:5, 2:25] = True
    m[2:25, 22:25] = True
    seed = np.zeros_like(m)
    seed[3, 2] = True
    d = distance_inside(m, seed)
    assert np.isinf(d[10, 10])  # outside the corridor
    assert 36 <= d[24, 23] <= 46


@pytest.mark.parametrize("angle", [0, 30, 75, 135, 180, 222, 290, 345])
def test_nose_tail_and_heading_with_a_visible_tail(angle):
    core, loose, truth = draw_mouse(angle)
    shape = analyse_shape(core, loose)
    assert shape is not None and shape.tail_found
    assert shape.head_evidence > 0.6
    assert np.hypot(*(np.array(shape.nose) - truth["nose"])) < 3.0
    assert np.hypot(*(np.array(shape.tail_base) - truth["tail_base"])) < 4.0
    err = np.degrees(np.arctan2(np.sin(shape.orientation - truth["angle"]), np.cos(shape.orientation - truth["angle"])))
    assert abs(err) < 6.0
    # body centre lies between the two, nearer the rump (the body is heavier there)
    along = np.dot(np.array(shape.centre) - truth["tail_base"], truth["nose"] - truth["tail_base"])
    frac = along / np.dot(truth["nose"] - truth["tail_base"], truth["nose"] - truth["tail_base"])
    assert 0.3 < frac < 0.5


@pytest.mark.parametrize("angle", [10, 100, 200, 310])
def test_without_a_tail_the_narrow_end_is_the_head_but_only_weakly(angle):
    core, _, truth = draw_mouse(angle, tail=False)
    shape = analyse_shape(core)
    assert shape is not None and not shape.tail_found
    assert 0 < shape.head_evidence <= 0.5  # a guess, and it says so
    assert np.hypot(*(np.array(shape.nose) - truth["nose"])) < 3.5


@pytest.mark.parametrize("bend", [-50, 50])
def test_bent_body(bend):
    core, loose, truth = draw_mouse(40, bend_deg=bend)
    shape = analyse_shape(core, loose)
    assert np.hypot(*(np.array(shape.nose) - truth["nose"])) < 4.0
    assert np.hypot(*(np.array(shape.tail_base) - truth["tail_base"])) < 4.0


@pytest.mark.parametrize("scale", [0.6, 1.0, 2.5])
def test_works_across_animal_sizes(scale):
    core, loose, truth = draw_mouse(120, scale=scale, size=int(240 * max(1.0, scale)))
    shape = analyse_shape(core, loose)
    assert shape is not None and shape.tail_found
    assert np.hypot(*(np.array(shape.nose) - truth["nose"])) < 3.0 * max(1.0, scale)


def test_a_thick_blob_beside_the_body_is_not_a_tail():
    core, _, truth = draw_mouse(0, tail=False)
    loose = core.copy()
    # a soft "shadow": wide blob hugging the head end; must not be mistaken for a tail
    cv2.circle(u8 := loose.astype(np.uint8), (int(truth["nose"][0]) + 6, int(truth["nose"][1]) + 14), 14, 1, -1)
    shape = analyse_shape(core, u8 > 0)
    assert shape is not None and not shape.tail_found


def test_flipped_swaps_ends():
    core, loose, _ = draw_mouse(30)
    s = analyse_shape(core, loose)
    f = s.flipped()
    assert f.nose == s.tail_base and f.tail_base == s.nose
    assert f.head_evidence == -s.head_evidence
    assert abs(abs(f.orientation - s.orientation) - np.pi) < 1e-6


def test_offset_is_added_and_outline_is_a_polygon_of_the_body():
    core, loose, _ = draw_mouse(0)
    a = analyse_shape(core, loose)
    b = analyse_shape(core, loose, offset=(100.0, 50.0))
    assert b.centre == pytest.approx((a.centre[0] + 100, a.centre[1] + 50))
    assert b.outline.shape[1] == 2 and len(b.outline) >= 8
    area = cv2.contourArea(a.outline)
    assert 0.9 * a.area < area < 1.1 * a.area


def test_too_small_returns_none():
    m = np.zeros((10, 10), bool)
    m[4:6, 4:6] = True
    assert analyse_shape(m) is None
