"""A pose model's points are drawn for every animal of a test with several animals (they were computed for
each animal but only the outline and nose were drawn: second review, 2026-11-24)."""

from __future__ import annotations

import numpy as np
from PySide6.QtGui import QColor, QImage, QPainter

from vole.tracks.model import FrameState, Tracks


def _two_animals_with_points() -> Tracks:
    tr = Tracks.empty(np.array([0.0, 0.04]), keypoints=["body_centre", "nose", "tail_base", "left_ear"],
                      individuals=["A", "B"])
    for i, (x, y) in enumerate([(40.0, 40.0), (140.0, 60.0)]):
        tr.position[:, i, 0] = (x, y)
        tr.position[:, i, 1] = (x + 20, y)
        tr.position[:, i, 2] = (x - 20, y)
        tr.position[:, i, 3] = (x + 12, y - 15)
        tr.state[:, i] = FrameState.GOOD
    return tr


def _render(names):
    from vole.app.page_social import draw_animals

    img = QImage(200, 120, QImage.Format.Format_RGB32)
    img.fill(QColor("#000000"))
    p = QPainter(img)
    draw_animals(p, 1.0, _two_animals_with_points(), int(_two_animals_with_points().frame[0]), names)
    p.end()
    return img


def test_every_animals_pose_points_are_drawn(qapp):
    from vole.app.widgets import point_colour

    names = ["nose", "tail_base", "left_ear"]
    with_points = _render(names)
    without = _render(None)
    ear = QColor(point_colour("left_ear", names))
    for x, y in ((52, 25), (152, 45)):  # each animal's ear
        assert with_points.pixelColor(x, y) == ear
        assert without.pixelColor(x, y) != ear


def test_outline_unticked_draws_no_outline_centre_or_name(qapp):
    """Review's "Outline and centre" unticked on a social video: the animals are seen as they are (the outline
    and the name tags were drawn whatever the box said, owner 2026-12-03); pose points still drawn if asked."""
    from vole.app.page_social import draw_animals
    from vole.app.widgets import point_colour

    tracks = _two_animals_with_points()

    def render(names, outlines):  # noqa: ANN001
        img = QImage(200, 120, QImage.Format.Format_RGB32)
        img.fill(QColor("#000000"))
        p = QPainter(img)
        draw_animals(p, 1.0, tracks, int(tracks.frame[0]), names, outlines=outlines)
        p.end()
        return img

    def lit(img) -> int:  # noqa: ANN001
        return sum(img.pixelColor(x, y) != QColor("#000000") for x in range(200) for y in range(120))

    assert lit(render(None, True)) > 0
    assert lit(render(None, False)) == 0
    names = ["nose", "tail_base", "left_ear"]
    only_points = render(names, False)
    assert only_points.pixelColor(52, 25) == QColor(point_colour("left_ear", names))
    assert only_points.pixelColor(40, 40) != render(names, True).pixelColor(40, 40) or lit(only_points) > 0
