"""The headless pictures: path and heat map."""

import numpy as np
import pytest

from vole import plots
from vole.arena import plus_maze


@pytest.fixture
def arena():
    return plus_maze((100, 80), arm_length_px=60, arm_width_px=16, arm_length_cm=30.0)


def test_plots_module_does_not_import_qt():
    import subprocess
    import sys

    code = "import sys, vole.plots; print(any(m.startswith('PySide6') for m in sys.modules))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_path_picture_has_the_frame_shape_and_draws_only_found_positions(arena):
    frame = np.full((160, 200), 128, np.uint8)
    xy = np.array([[40, 80], [50, 80], [np.nan, np.nan], [150, 80], [160, 80]], float)
    t = np.arange(5) / 30.0
    zones = ["open_1", "open_1", None, "open_2", "open_2"]
    img = plots.path_picture(frame, arena, xy, t, zones)
    assert img.shape == (160, 200, 3) and img.dtype == np.uint8
    orange = np.array(plots.GROUP_COLOURS_BGR["open"])
    # a step between two found frames is drawn; nothing joins across the not-found frame
    assert np.abs(img[80, 45].astype(int) - orange).sum() < 60
    assert np.abs(img[80, 100].astype(int) - orange).sum() > 100


def test_heatmap_has_the_frame_shape(arena):
    frame = np.zeros((160, 200, 3), np.uint8)
    xy = np.tile([[100.0, 80.0]], (30, 1))
    img = plots.heatmap_picture(frame, arena, xy, np.arange(30) / 30.0)
    assert img.shape == (160, 200, 3) and img.dtype == np.uint8
    assert img[80, 100].sum() > img[80, 60].sum()  # brightest where the animal sat


def test_heatmap_weights_come_from_timestamps_not_frame_counts():
    # two places, the same number of frames each, but a dropped-frame gap after the first frame
    xy = np.array([[10, 10], [10, 10], [50, 50], [50, 50], [50, 50]], float)
    time_s = np.array([0.0, 0.5, 0.6, 0.7, 0.8])  # frame 0 stands for 0.5 s
    xy2 = np.array([[10, 10], [50, 50], [50, 50], [50, 50]], float)
    grid = plots.occupancy_grid((64, 64), xy2, np.array([0.0, 0.5, 0.6, 0.7]), cell_px=4)
    assert grid[2, 2] == pytest.approx(0.5)  # one frame, but half a second
    assert grid[12, 12] == pytest.approx(0.3)  # three frames, 0.1 s each
    full = plots.occupancy_grid((64, 64), xy, time_s, cell_px=4)
    assert full.sum() == pytest.approx(0.9)  # last frame takes the typical interval (0.1 s)


def test_occupancy_ignores_not_found_frames_and_the_outside_of_the_window():
    xy = np.array([[10, 10], [np.nan, np.nan], [10, 10], [10, 10]], float)
    t = np.array([0.0, 0.1, 0.2, 0.3])
    grid = plots.occupancy_grid((32, 32), xy, t, window_s=(0.0, 0.25), cell_px=4)
    assert grid.sum() == pytest.approx(0.2)  # frames 0 and 2; frame 3 is outside the window


def test_a_y_maze_has_one_colour_per_arm_in_the_pictures_and_in_the_application():
    from vole.app import theme
    from vole.arena import y_maze

    y = y_maze((100, 100), arm_length_px=60, arm_width_px=20, arm_length_cm=30.0)
    colours = {z: plots.zone_colour(y, z) for z in y.zone_names}
    assert len(set(colours.values())) == 4 and plots.OTHER_COLOUR_BGR not in colours.values()
    assert colours["centre"] == plots.GROUP_COLOURS_BGR["centre"]
    for zone in ("arm_a", "arm_b", "arm_c"):
        b, g, r = colours[zone]
        assert theme.ZONE_COLOURS[zone].lower() == f"#{r:02x}{g:02x}{b:02x}"
    # the path is drawn in the colour of the arm the animal is in
    frame = np.full((200, 200), 128, np.uint8)
    xy = np.array([[100, 60], [100, 40], [100, 30]], float)  # up arm A
    img = plots.path_picture(frame, y, xy, np.arange(3) / 30.0, ["arm_a"] * 3)
    assert np.abs(img[50, 100].astype(int) - np.array(colours["arm_a"])).sum() < 60
    # a plus maze is coloured by group as before
    p = plus_maze((100, 80), arm_length_px=60, arm_width_px=16)
    assert plots.zone_colour(p, "open_1") == plots.GROUP_COLOURS_BGR["open"]
