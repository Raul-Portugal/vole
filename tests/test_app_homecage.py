"""The Home-cage study window, offscreen, on a tiny drawn cage (two files of 20 s): opening, adding a cage, the
files, tracking, quality, activity and the export."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if sys.platform == "win32" and Path("C:/Windows/Fonts").exists():
    os.environ.setdefault("QT_QPA_FONTDIR", "C:/Windows/Fonts")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from vole.homecage.study import Cage, HomeCageStudy, Mouse  # noqa: E402
from vole.homecage.workspace import CageArena, HomeCageWorkspace  # noqa: E402
from vole.synth.homecage import HomeCageSpec, render_homecage  # noqa: E402

ZONES = ("shelter", "nest", "food_window", "spout")


@pytest.fixture(scope="module")
def qapp():  # noqa: ANN201
    from PySide6.QtWidgets import QApplication

    from vole.app import theme

    app = QApplication.instance() or QApplication([])
    theme.apply(app, "light")
    yield app
    from vole.app.threads import stop_background_threads

    stop_background_threads()


def process_until(cond, timeout: float = 120.0) -> None:  # noqa: ANN001
    from PySide6.QtWidgets import QApplication

    end = time.monotonic() + timeout
    while not cond():
        if time.monotonic() > end:
            raise TimeoutError("condition not met in time")
        QApplication.processEvents()
        time.sleep(0.01)


@pytest.fixture(scope="module")
def drawn(tmp_path_factory):  # noqa: ANN001, ANN201
    d = tmp_path_factory.mktemp("cage_a")
    spec = HomeCageSpec(cage="a", seed=3, start="2026-12-01T20:00:00", n_files=2, period_s=3600.0, file_s=20.0,
                        awake_scale=3.0)
    render_homecage(spec, d)
    series = json.loads((d / "a_series.json").read_text())
    return d, spec, series


def _cage(d: Path, spec: HomeCageSpec) -> Cage:
    return Cage(name="A", folder=str(d), group="control", mice=[Mouse(name=m.name, mark=m.marks) for m in spec.mice])


def test_opens_empty_and_adds_a_cage(qapp, drawn, tmp_path):  # noqa: ANN001, ARG001
    from vole.app.homecage_window import CageDialog, HomeCageWindow

    d, spec, _ = drawn
    w = HomeCageWindow(tmp_path / "study")
    assert (tmp_path / "study" / "vole_homecage.json").exists()
    assert w.cage_list.count() == 0 and not w.tabs.isTabEnabled(1)
    # the dialog refuses what is missing, and builds the cage from what is typed
    dlg = CageDialog(w)
    with pytest.raises(ValueError):
        dlg.cage()
    dlg.name.setText("A")
    dlg.folder.setText(str(d))
    dlg.mouse_names[0].setText("m1")
    dlg.mouse_marks[0].setText("unmarked")
    with pytest.raises(ValueError):
        dlg.cage()  # one mouse alone is not a home-cage group
    dlg.mouse_names[1].setText("m1")
    with pytest.raises(ValueError):
        dlg.cage()  # two mice of one name
    dlg.mouse_names[1].setText("m2")
    assert dlg.cage().mice[0].mark == "unmarked" and len(dlg.cage().mice) == 2
    w.add_cage(_cage(d, spec))
    assert w.cage_list.count() == 1 and w.cage == "A" and w.tabs.isTabEnabled(1)
    assert HomeCageWorkspace(tmp_path / "study").study.cage("A").group == "control"  # saved
    # study settings are saved on change
    w.light_hours.setValue(10.0)
    w.bin_box.setCurrentIndex(w.bin_box.findData(30))
    s = HomeCageWorkspace(tmp_path / "study").study
    assert s.lights.light_hours == 10.0 and s.bin_minutes == 30
    # events from a CSV file
    ev = tmp_path / "events.csv"
    ev.write_text("start,kind,cage,note\n2026-12-01 21:30,cage_change,A,fresh bedding\n", encoding="utf-8")
    w.read_events(ev)
    w.read_events(ev)  # not added twice
    assert w.events_table.rowCount() == 1 and len(HomeCageWorkspace(tmp_path / "study").study.events) == 1
    w.ask = lambda _q: True
    w.remove_cage()
    assert w.cage_list.count() == 0
    w.close()


def test_a_cage_from_files_to_tables(qapp, drawn, tmp_path):  # noqa: ANN001, ARG001
    from vole.app.homecage_window import CageFloorDialog, HomeCageWindow

    d, spec, series = drawn
    HomeCageWorkspace(tmp_path / "study", HomeCageStudy(name="t", cages=[_cage(d, spec)]))
    w = HomeCageWindow(tmp_path / "study")
    w.show()
    assert w.cage == "A" and w.study_name.text() == "t"
    w.tabs.setCurrentIndex(1)
    assert w.files_table.rowCount() == 2 and w.files_table.item(0, 3).text() == "no"
    assert not w.track_button.isEnabled()  # no floor yet
    # the floor dialog on the first frame: clicks make the floor and a circle
    rgb = w.first_frame("A")
    assert rgb.ndim == 3
    fd = CageFloorDialog(rgb, None, w)
    for x, y in ((10, 10), (100, 10), (100, 80)):
        fd.click(x, y)
    fd.mode_buttons["shelter"].setChecked(True)
    fd.click(50, 40)
    fd.click(60, 40)
    a = fd.arena()
    assert len(a.floor) == 3 and a.zones["shelter"]["radius"] == pytest.approx(10.0)
    # the drawn cage's own floor and zones, as the dialog would keep them
    z = next(iter(series["files"][0]["zones"].values()))
    w.set_arena(CageArena(floor=z["floor"], px_per_cm=spec.px_per_cm, zones={k: z[k] for k in ZONES}))
    assert w.track_button.isEnabled() and "2 files" in w.track_button.text()
    w.start_tracking()
    assert w.busy == "tracking"
    process_until(lambda: not w.busy)
    assert "stopped" not in w.status.text(), w.status.text()
    assert [w.files_table.item(r, 3).text() for r in range(2)] == ["yes", "yes"]
    w.grab().save(str(tmp_path / "files.png"))
    # quality: one day line and a calendar row
    w.tabs.setCurrentIndex(3)
    assert "of 24 h recorded" in w.quality_lines.text() and len(w.calendar.days) == 1
    # activity: the tracked animals and their measures; the actogram has the two recorded bins
    w.tabs.setCurrentIndex(4)
    assert w.mouse_box.count() >= 1 and w.measure_box.currentData() == "distance_cm"
    assert w.actogram.grid.shape == (1, 24) and np.isfinite(w.actogram.grid).sum() == 2
    zone_rows = [w.measure_box.itemData(i) for i in range(w.measure_box.count())]
    assert "zone_shelter_s" in zone_rows
    # names: learning needs PyTorch; the button says so when it is missing
    w.tabs.setCurrentIndex(2)
    assert w.learn_button.isEnabled() == w.torch_ok
    # export
    w.export()
    process_until(lambda: not w.busy)
    assert w.exported["measures"].exists() and w.exported["quality"].exists()
    assert "homecage_measures.csv" in w.status.text()
    w.close()
