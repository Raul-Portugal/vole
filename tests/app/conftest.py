"""Shared fixtures for the application tests. Qt runs offscreen, without a display."""

from __future__ import annotations

import os
import sys
import time
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if "VOLE_CONFIG_DIR" not in os.environ:  # the tests' list of recent folders is not the user's
    import tempfile

    os.environ["VOLE_CONFIG_DIR"] = tempfile.mkdtemp(prefix="vole_config_")
if sys.platform == "win32" and Path("C:/Windows/Fonts").exists():
    os.environ.setdefault("QT_QPA_FONTDIR", "C:/Windows/Fonts")

import pytest  # noqa: E402

SYNTH_SECONDS = 5.0


@pytest.fixture(scope="session")
def qapp():
    from PySide6.QtWidgets import QApplication

    from vole.app import theme

    app = QApplication.instance() or QApplication([])
    theme.apply(app, "light")
    yield app
    # Threads and windows the tests leave behind crash Python's exit after every test has passed (a failed run on
    # continuous testing): stop the threads first, then delete the windows and Qt while both are still whole.
    from PySide6.QtCore import QCoreApplication, QEvent

    from vole.app.threads import stop_background_threads

    stop_background_threads()
    for widget in app.topLevelWidgets():
        widget.close()
        widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()
    app.shutdown()


def process_until(cond, timeout: float = 30.0) -> None:
    """Let Qt run until ``cond()`` is true."""
    from PySide6.QtWidgets import QApplication

    end = time.monotonic() + timeout
    while not cond():
        if time.monotonic() > end:
            raise TimeoutError("condition not met in time")
        QApplication.processEvents()
        time.sleep(0.01)


@pytest.fixture(scope="session")
def synth_maze(tmp_path_factory):
    """A short synthetic plus-maze video, its arena as a fit, and the truth."""
    from vole.app.arena_fit import PlusMazeFit
    from vole.synth import render_scenario, standard_scenarios

    out = tmp_path_factory.mktemp("app_synth")
    scenario = replace(standard_scenarios()["standard_plus_maze"], name="app_maze", duration_s=SYNTH_SECONDS)
    synth = render_scenario(scenario, out)
    # the synthetic maze: open arms up/down, 195 px arms, 32.6 px wide, centred at (319.5, 239.5)
    zones = synth.zones
    centre = zones["centre"].mean(axis=0)
    width = float(zones["centre"][:, 0].max() - zones["centre"][:, 0].min())
    length = float(zones["open_north"][:, 1].max() - zones["open_north"][:, 1].min())
    fit = PlusMazeFit(centre=tuple(centre), arm_width_px=width, open_axis="vertical",
                      arm_lengths_px={a: length for a in ("left", "right", "up", "down")},
                      arm_length_cm=length / synth.px_per_cm)
    animal_cm = 9.0
    return synth, fit, animal_cm


@pytest.fixture(scope="session")
def synth_tracks(synth_maze, tmp_path_factory):
    """The synthetic video analysed once in this process, saved like a worker would."""
    from vole.measures import elevated_plus_maze
    from vole.pipeline import analyse_video, save_analysis

    synth, fit, animal_cm = synth_maze
    arena = fit.to_arena()
    definition = replace(elevated_plus_maze(), duration_s=None)
    analysis = analyse_video(synth.video_path, arena, definition, animal_length_cm=animal_cm)
    out = tmp_path_factory.mktemp("app_saved")
    paths = save_analysis(analysis, arena, out)
    return analysis, paths


Y_SYNTH_SECONDS = 10.0


@pytest.fixture(scope="session")
def synth_y_maze(tmp_path_factory):
    """A short synthetic Y-maze video (arm A up, B lower right, C lower left), its arena as a fit."""
    from vole.app.arena_fit import YMazeFit
    from vole.synth import render_scenario, standard_scenarios

    out = tmp_path_factory.mktemp("app_synth_y")
    scenario = replace(standard_scenarios()["standard_y_maze"], name="app_y_maze", duration_s=Y_SYNTH_SECONDS,
                       seed=42)
    synth = render_scenario(scenario, out)
    zones = synth.zones
    centre = zones["centre"].mean(axis=0)  # the middle of the centre triangle
    arm_a = zones["arm_a"]
    width = float(arm_a[:, 0].max() - arm_a[:, 0].min())
    length = float(arm_a[:, 1].max() - arm_a[:, 1].min())
    fit = YMazeFit(centre=tuple(centre), arm_width_px=width, arm_lengths_px={k: length for k in "abc"},
                   rotation_deg=0.0, clockwise=True, arm_length_cm=length / synth.px_per_cm)
    return synth, fit, 9.0


@pytest.fixture(scope="session")
def synth_y_tracks(synth_y_maze, tmp_path_factory):
    """The synthetic Y-maze video tracked once in this process, saved like a worker would."""
    from vole.measures import y_maze_alternation
    from vole.pipeline import analyse_video, save_analysis

    synth, fit, animal_cm = synth_y_maze
    arena = fit.to_arena()
    definition = replace(y_maze_alternation(), duration_s=None)
    analysis = analyse_video(synth.video_path, arena, definition, animal_length_cm=animal_cm)
    out = tmp_path_factory.mktemp("app_saved_y")
    paths = save_analysis(analysis, arena, out)
    return analysis, paths
