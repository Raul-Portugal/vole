"""The water maze on the screens: the drawing of its platform, the zone around it and the band
along the wall, the Arena step's fields, the Assay step's entry rule, and the Results tables."""

from __future__ import annotations

import math

import numpy as np
import pytest

from vole.app.arena_fit import WaterMazeFit
from vole.arena import water_maze
from vole.measures import BUILT_IN

POOL = dict(centre=(250, 250), radius_px=200, platform=(150, 250), diameter_cm=120.0)


def _cut(arena, layer: str, band: str, inside: str) -> tuple[float, float]:
    """The middle of the cut of no width that joins a band's outer edge to its inner one."""
    poly, inner = arena.layers[layer][band], arena.layers[layer][inside]
    a, b = poly[-len(inner) - 2], poly[-len(inner) - 1]  # the outer start, then the inner start
    return float((a[0] + b[0]) / 2), float((a[1] + b[1]) / 2)


def test_layer_outlines_are_the_circles_only():
    from vole.plots import layer_outlines

    arena = water_maze((250, 250), 200, (150, 250), pool_diameter_cm=120.0)
    names = {name for _, name, _ in layer_outlines(arena)}
    assert names == {"platform", "near_platform", "open_water"}


def test_pictures_draw_the_layers_without_the_cut():
    from vole.plots import draw_zones

    arena = water_maze((250, 250), 200, (150, 250), pool_diameter_cm=120.0)
    img = draw_zones(np.zeros((500, 500, 3), np.uint8), arena, fill_alpha=0.0)
    x, y = _cut(arena, "wall", "wall_band", "open_water")
    assert img[int(round(y)), int(round(x))].sum() == 0  # no cut line across the wall band
    inner_r = 200 - 15 * 200 / 60  # the band's inner edge is drawn
    assert img[250, int(round(250 - inner_r))].sum() > 0


def test_the_editor_draws_the_layers_without_the_cut(qapp):  # noqa: ARG001
    from PySide6.QtGui import QColor, QImage, QPainter

    from vole.app.widgets import draw_layers

    arena = water_maze((250, 250), 200, (150, 250), pool_diameter_cm=120.0)
    image = QImage(500, 500, QImage.Format.Format_RGB32)
    image.fill(QColor("#000000"))
    p = QPainter(image)
    draw_layers(p, arena, 1.0)
    p.end()
    for layer, band, inside in (("wall", "wall_band", "open_water"), ("platform", "away_from_platform", "platform"),
                                ("near_platform", "far_from_platform", "near_platform")):
        x, y = _cut(arena, layer, band, inside)
        assert QColor(image.pixel(int(round(x)), int(round(y)))).value() == 0, layer
    px = 150 - 5 * 200 / 60  # the platform's edge (10 cm across) is drawn
    assert QColor(image.pixel(int(round(px)), 250)).value() > 0


@pytest.fixture
def wm_session(qapp):  # noqa: ARG001
    from vole.app.session import Session

    s = Session()
    s.set_assay_choice("water_maze")
    s.set_fit(WaterMazeFit(**POOL))
    return s


def test_arena_step_fields_change_the_fit_and_the_drawing(wm_session):
    from vole.app.page_arena import ArenaPage

    s = wm_session
    page = ArenaPage(s)
    try:
        page.refresh()
        assert not page.pool_box.isHidden() and page.quarters_box.isHidden()
        assert page.size_title.text() == "Real diameter of the pool (water's edge)"
        assert "water's edge" in page.length_hint.text()
        assert page.arm_cm.value() == 120.0
        assert [b.value() for b in page.pool_fields.values()] == [10.0, 20.0, 15.0]
        assert "pool 400 pixels across" in page.scale_label.text()
        page.pool_fields["platform_diameter_cm"].setValue(12.0)
        page.pool_fields["near_platform_cm"].setValue(30.0)
        page.pool_fields["wall_band_cm"].setValue(20.0)
        fit = s.fit
        assert (fit.platform_diameter_cm, fit.near_platform_cm, fit.wall_band_cm) == (12.0, 30.0, 20.0)
        layers = fit.to_arena().layers
        ppc = 400 / 120.0
        disc = layers["platform"]["platform"]
        assert np.hypot(*(disc - fit.platform).T).max() == pytest.approx(6.0 * ppc, rel=0.01)
        water = layers["wall"]["open_water"]
        assert np.hypot(*(water - fit.centre).T).max() == pytest.approx(200 - 20.0 * ppc, rel=0.01)
        page.arm_cm.setValue(0.0)  # no diameter: no scale, cannot continue
        assert not page.next_button.isEnabled()
    finally:
        page.shutdown()


def test_assay_step_shows_the_water_maze_entry_depth(qapp):  # noqa: ARG001
    from vole.app.page_assay import AssayPage
    from vole.app.session import Session

    s = Session()
    page = AssayPage(s)
    page.assay_buttons["water_maze"].click()
    assert s.entry_depth_cm == 0.0 and page.depth.value() == 0.0
    page.duration.setValue(2.0)  # touching another setting keeps the water maze's depth
    assert s.entry_depth_cm == 0.0
    assert "quadrant or platform" in page.rule_title.text()
    page.assay_buttons["open_field"].click()
    assert page.depth.value() == s.entry_depth_cm == 2.0


def test_results_tables_have_a_water_maze_entry():
    from vole.app.assays import ASSAYS
    from vole.app.page_results import (
        PATH_WORDS,
        RULE_HEADERS,
        RULE_MEASURES,
        RULE_UNITS,
        chosen_rule_row,
        scale_source,
    )

    assert len(RULE_HEADERS["water_maze"]) == 1 + len(RULE_MEASURES["water_maze"]) == 1 + len(RULE_UNITS["water_maze"])
    assert "platform" in PATH_WORDS["water_maze"] and "target" in PATH_WORDS["water_maze"]
    assert scale_source(WaterMazeFit(**POOL)) == "from a 120 cm pool"
    assert ASSAYS["water_maze"].place == "the quadrant or platform"
    assert chosen_rule_row("depth", 0.0) == 0  # the water maze's own rule: the body centre crosses the line
    assert chosen_rule_row("depth", 2.0) == 1
    assert chosen_rule_row("share", 0.0) == 2


def test_outline_check_moves_the_platform_with_the_pool():
    """The 'few pixels off' table: the moved pool keeps its platform and bands."""
    from vole.app.assays import ASSAYS
    from vole.app.page_results import outline_sensitivity
    from vole.tracks import FrameState, Tracks

    arena = water_maze((250, 250), 200, (350, 250), pool_diameter_cm=120.0)
    t = np.arange(600) / 10.0
    tracks = Tracks.empty(t)
    tracks.position[:, 0, 0] = np.stack([250 + 100 * np.cos(t / 5), 250 + 100 * np.sin(t / 5)], axis=1)
    tracks.state[:, 0] = FrameState.GOOD
    ids = ASSAYS["water_maze"].shift_measures
    out = outline_sensitivity(tracks, arena, BUILT_IN["water_maze"](), 0.0, ids)
    assert set(out) == set(ids)
    assert out["platform_crossings"]["value"] >= 1
    for v in out.values():
        assert v["min"] <= v["value"] <= v["max"] or math.isnan(v["value"])


def test_validate_words_for_the_quadrants():
    from vole.app.page_validate import zone_words

    arena = water_maze((250, 250), 200, (350, 250), pool_diameter_cm=120.0)
    assert zone_words(arena, "target") == "target quadrant"
    assert zone_words(arena, "adjacent_2") == "adjacent quadrant"
    assert zone_words(arena, "opposite") == "opposite quadrant"
    assert zone_words(arena, None) == "outside the pool"
