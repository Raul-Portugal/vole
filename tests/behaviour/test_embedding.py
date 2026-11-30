"""The learned movement description's inputs and windowing (``vole.behaviour.embedding``)."""

from pathlib import Path

import numpy as np

from vole.behaviour.embedding import N_IN, POINTS, WINDOW, MotionModel, egocentric

BODY = {  # a mouse 2 units long facing +x, in its own frame
    "nose": (1.0, 0.0), "head_midpoint": (0.75, 0.0), "neck": (0.5, 0.0), "left_ear": (0.6, -0.2),
    "right_ear": (0.6, 0.2), "mouse_center": (0.0, 0.0), "left_midside": (0.0, -0.25), "right_midside": (0.0, 0.25),
    "left_hip": (-0.6, -0.2), "right_hip": (-0.6, 0.2), "tail_base": (-1.0, 0.0),
}


def mouse(n: int, angle: float, scale: float, at: tuple[float, float], speed: float = 0.0) -> np.ndarray:
    base = np.array([BODY[p] for p in POINTS]) * scale
    c, s = np.cos(angle), np.sin(angle)
    rot = base @ np.array([[c, s], [-s, c]])
    walk = np.arange(n)[:, None] * speed * np.array([c, s])[None] / 25.0
    return rot[None] + np.array(at)[None, None] + walk[:, None]


def test_egocentric_ignores_where_and_which_way_the_animal_faces():
    t = np.arange(100) / 25.0
    conf = np.ones((100, len(POINTS)))
    _, a, ka = egocentric(mouse(100, 0.0, 30, (100, 100), speed=60), conf, t)
    _, b, kb = egocentric(mouse(100, 2.0, 30, (400, 250), speed=60), conf, t)
    assert ka.all() and kb.all()
    np.testing.assert_allclose(a, b, atol=1e-4)
    # nose one half body length ahead; forward speed one body length per second, no sideways speed or turning
    assert abs(a[50, 2 * POINTS.index("nose")] - 0.5) < 1e-4
    np.testing.assert_allclose(a[50, -3:], [1.0, 0.0, 0.0], atol=1e-4)


def test_unsure_points_are_marked_unknown():
    t = np.arange(50) / 25.0
    conf = np.ones((50, len(POINTS)))
    conf[10:20, POINTS.index("nose")] = 0.1
    _, f, known = egocentric(mouse(50, 0.3, 30, (50, 50)), conf, t)
    k = 2 * POINTS.index("nose")
    assert not known[10:20, k].any() and known[:10, k].all() and known[25:, k].all()
    assert (f[10:20, k] == 0).all()


class _Echo:
    """Stands in for the ONNX session: returns each moment's first inputs, so windowing can be checked."""

    def __init__(self, dim: int):
        self.dim = dim

    def run(self, _out, feeds):
        return [feeds["x"][..., :self.dim].copy()]


def test_windows_put_every_moment_back_in_its_place():
    g = 3 * WINDOW + 7
    feats = np.zeros((g, N_IN), np.float32)
    feats[:, 0] = np.arange(g)
    known = np.ones((g, N_IN), bool)
    known[100:110] = False
    model = MotionModel(Path("x.onnx"), {"dim": 2}, _Echo(2))
    out = model.embed(feats, known)
    assert out.shape == (g, 2)
    ok = np.ones(g, bool)
    ok[100:110] = False
    np.testing.assert_array_equal(out[ok, 0], np.arange(g)[ok])
    assert np.isnan(out[100:110]).all()  # most points unknown: no description
    assert model.embed(feats[:10], known[:10]).shape == (10, 2)  # shorter than one window
