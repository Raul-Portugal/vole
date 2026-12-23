"""One study from videos to exported table through the window, with real workers, doing on the way what people do:
two files of one name, a decimal comma, a setting changed during a run, a video away when the work is opened again.
The exported tables are compared with the drawn truth each time.

The third review (docs/REVIEW-3.md) found that every critical fault lay between the steps, where the accuracy
harness and the tests of single pages do not look. This is the test that does."""

from __future__ import annotations

import csv
import shutil
from dataclasses import replace

import pytest

from vole.app.session import ARENA, ASSAY, CHECK, RESULTS, REVIEW, RUN, VALIDATE, VIDEOS

from .conftest import process_until

DISTANCE, OPEN = "Distance travelled (cm)", "Time in open arms (s)"


@pytest.fixture(scope="module")
def two_drawn(tmp_path_factory):
    """Two different drawn plus-maze videos, both called mouse1.mp4, in day1 and day2; their arena as a fit; and
    the measures of the drawn truth itself."""
    from vole.app.arena_fit import PlusMazeFit
    from vole.measures import compute_assay, elevated_plus_maze
    from vole.synth import render_scenario, standard_scenarios

    root = tmp_path_factory.mktemp("study")
    truth, fit = {}, None
    for k, day in enumerate(("day1", "day2")):
        scenario = replace(standard_scenarios()["standard_plus_maze"], name=f"study_{day}", duration_s=8.0, seed=5 + 6 * k)
        synth = render_scenario(scenario, root / "drawn")
        (root / day).mkdir()
        shutil.copy(synth.video_path, root / day / "mouse1.mp4")
        zones = synth.zones
        width = float(zones["centre"][:, 0].max() - zones["centre"][:, 0].min())
        length = float(zones["open_north"][:, 1].max() - zones["open_north"][:, 1].min())
        fit = PlusMazeFit(centre=tuple(zones["centre"].mean(axis=0)), arm_width_px=width, open_axis="vertical",
                          arm_lengths_px={a: length for a in ("left", "right", "up", "down")},
                          arm_length_cm=length / synth.px_per_cm)
        r = compute_assay(synth.truth, fit.to_arena(), replace(elevated_plus_maze(), duration_s=None))
        truth[f"{day}/mouse1.mp4"] = r
    return root, fit, truth


def _table(folder, name="measures_wide.csv"):  # noqa: ANN001, ANN202
    with open(folder / name, encoding="utf-8-sig", newline="") as f:
        return {r["video"]: r for r in csv.DictReader(f)}


def _type(box, text: str) -> None:  # noqa: ANN001
    from PySide6.QtTest import QTest

    box.lineEdit().clear()
    QTest.keyClicks(box.lineEdit(), text)
    box.interpretText()


def test_a_study_from_videos_to_table(qapp, two_drawn, tmp_path):
    from vole.app.page_results import export_all
    from vole.app.window import MainWindow
    from vole.corrections import set_point

    root, fit, truth = two_drawn
    videos = [root / "day1" / "mouse1.mp4", root / "day2" / "mouse1.mp4"]
    names = ["day1/mouse1.mp4", "day2/mouse1.mp4"]
    out = tmp_path / "results"

    windows = []  # kept until the end: a window that is thrown away while its threads still draw is not what is tested

    def open_window() -> MainWindow:
        windows.append(MainWindow())
        windows[-1].show()
        return windows[-1]

    window = open_window()
    s = window.session
    s.out_dir = out
    window.pages[VIDEOS].add_files(videos)
    process_until(lambda: all(v.ok for v in s.videos) and len(s.videos) == 2, 60)
    assert [v.name for v in s.videos] == names
    window.advance(VIDEOS)
    s.duration_min = 0.0  # the whole video
    window.advance(ASSAY)
    s.set_fit(replace(fit, arm_length_cm=None))
    window.pages[ARENA].refresh()
    _type(window.pages[ARENA].arm_cm, f"{fit.arm_length_cm:.1f}".replace(".", ","))  # a decimal comma
    assert s.fit.arm_length_cm == pytest.approx(fit.arm_length_cm, abs=0.06) and s.fit.open_axis == "vertical"
    window.advance(ARENA)
    s.set_check_done()
    assert window.go(RUN)
    run = window.pages[RUN]

    # a setting changed after Start: nothing made with the old one may come through
    run.start()
    process_until(lambda: any(r.status == "running" for r in s.results.values()), 120)
    right = s.fit.arm_length_cm
    s.set_fit(replace(s.fit, arm_length_cm=2 * right))
    process_until(lambda: not run.runner.busy and run._loading == 0, 240)
    assert not s.done_results() and all("changed while" in s.results[str(v)].message for v in videos)
    s.set_fit(replace(s.fit, arm_length_cm=right))
    window.pages[ARENA].refresh()
    window.advance(ARENA)
    s.set_check_done()
    assert window.go(RUN)
    run.start()
    process_until(lambda: len(s.done_results()) == 2 and not run.runner.busy, 240)
    for step in (RUN, REVIEW, VALIDATE):
        window.advance(step)
    assert window.current == RESULTS

    def check(folder, expected) -> None:  # noqa: ANN001
        table = _table(folder)
        assert sorted(table) == sorted(expected)
        for name in expected:
            values = truth[name].values
            assert float(table[name][DISTANCE]) == pytest.approx(values["distance_total"], rel=0.1), name
            assert float(table[name][OPEN]) == pytest.approx(values["open_time"], abs=0.5), name
            stem = name.replace("/", "_").removesuffix(".mp4")
            assert (folder / "videos" / stem / f"{stem}_run.json").is_file()

    export_all(s, out)
    check(out, names)
    assert truth[names[0]].values["distance_total"] != pytest.approx(truth[names[1]].values["distance_total"], rel=0.1)

    # a correction on the second video, then the window is closed and opened with that video away
    key = str(videos[1])
    r = s.results[key]
    xy = r.tracks.point("body_centre")[30]
    s.add_correction(key, set_point(int(r.tracks.frame[30]), float(xy[0]), float(xy[1])))
    window.close()
    away = videos[1].with_name("away.mp4")
    videos[1].rename(away)
    try:
        window = open_window()
        assert "kept" in " ".join(window.pages[VIDEOS].open_saved(out / "vole_session.json"))
        for step in (ARENA, CHECK, RUN, RESULTS):
            window.go(step)  # looking changes nothing
        assert len(window.session.done_results()) == 1
        export_all(window.session, tmp_path / "one_away")
        check(tmp_path / "one_away", names[:1])
        window.close()
    finally:
        away.rename(videos[1])

    # the video is back: everything is as it was left
    window = open_window()
    assert window.pages[VIDEOS].open_saved(out / "vole_session.json") == []
    assert len(window.session.results[key].corrections) == 1 and len(window.session.done_results()) == 2
    export_all(window.session, tmp_path / "again")
    check(tmp_path / "again", names)
    first, again = _table(out), _table(tmp_path / "again")
    assert first[names[0]] == again[names[0]]
    window.close()
