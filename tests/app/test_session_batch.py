"""What the session offers for batches: a folder of videos, animals and groups, the camera check,
the gallery worst first, and the group table (no windows)."""

from __future__ import annotations

import csv
import shutil

import pytest

from vole.app.saved_session import open_session, save_session
from vole.app.session import Session
from vole.tracks import load_tracks


@pytest.fixture
def three_videos(qapp, synth_maze, synth_tracks, tmp_path):
    """Three copies of the synthetic video in one folder (plus a file that is not a video), the
    first two analysed, the third failed."""
    from vole.video import build_index

    synth, fit, animal_cm = synth_maze
    _, paths = synth_tracks
    folder = tmp_path / "videos"
    folder.mkdir()
    for name in ("mouse_b.mp4", "Mouse_A.MP4", "mouse_c.avi"):
        shutil.copy(synth.video_path, folder / name)
    (folder / "notes.txt").write_text("not a video")
    (folder / "sub").mkdir()
    shutil.copy(synth.video_path, folder / "sub" / "elsewhere.mp4")
    s = Session()
    s.animal_length_cm = animal_cm
    s.out_dir = tmp_path / "results"
    added = s.add_folder(folder)
    for v in added:
        s.set_index(v.key, build_index(v.path))
    s.set_fit(type(fit)(**fit.__dict__))
    s.duration_min = 0.05
    tracks = load_tracks(paths["tracks"])
    keys = [v.key for v in added]
    for k in keys[:2]:
        s.set_tracks(k, tracks)
        s.results[k].paths = {name: str(path) for name, path in paths.items()}
    s.result(keys[2]).status, s.result(keys[2]).message = "error", "It could not be opened."
    return s, added


def test_a_folder_adds_its_videos_in_name_order_once(three_videos):
    s, added = three_videos
    assert [v.name for v in added] == ["Mouse_A.MP4", "mouse_b.mp4", "mouse_c.avi"]  # not the text file, not sub/
    assert s.add_folder(added[0].path.parent) == []  # already there


def test_animals_and_groups_are_kept_with_the_results_and_saved(three_videos):
    s, added = three_videos
    before = dict(s.results)
    seen = []
    s.changed.connect(seen.append)
    s.set_subject(added[0].key, animal=" M1 ", group="control")
    s.set_subject(added[1].key, group="knock-out", treatment="saline")
    assert seen == ["subjects", "subjects"] and s.results == before  # nothing is analysed again
    assert (added[0].animal, added[0].group, added[1].treatment) == ("M1", "control", "saline")
    assert s.groups() == ["control", "knock-out"]
    t = Session()
    open_session(t, save_session(s))
    assert [(v.animal, v.group, v.treatment) for v in t.videos] == [("M1", "control", ""), ("", "knock-out", "saline"),
                                                                   ("", "", "")]


def test_the_gallery_puts_the_worst_first(three_videos):
    s, added = three_videos
    cards = s.gallery()
    assert [c.name for c in cards][0] == "mouse_c.avi" and cards[0].status == "error"
    assert cards[0].message == "It could not be opened."
    assert all(c.status == "done" and c.found_share is not None and c.found_share > 0.9 for c in cards[1:])
    s.results.pop(added[2].key)
    assert s.gallery()[0].status == "waiting"  # not yet analysed comes before the finished ones
    assert [v.name for v in s.unfinished_videos()] == ["mouse_c.avi"]


def test_the_group_table_has_a_row_per_video_and_statistics_per_group(three_videos, tmp_path):
    s, added = three_videos
    s.set_subject(added[0].key, animal="M1", group="control")
    s.set_subject(added[1].key, animal="M2", group="control")
    s.set_subject(added[2].key, animal="M3", group="treated")
    path = s.write_group_table(tmp_path / "group.csv")
    with path.open(encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    head = rows[0]
    assert head[:4] == ["video", "animal", "group", "status"]  # no column of the user's own: none in the table
    assert "Time in open arms (s)" in head and head[-1] == "Share of the test with a position"
    assert [r[:4] for r in rows[1:4]] == [["Mouse_A.MP4", "M1", "control", "done"],
                                         ["mouse_b.mp4", "M2", "control", "done"],
                                         ["mouse_c.avi", "M3", "treated", "could not be analysed"]]
    col = head.index("Time in open arms (s)")
    value = float(rows[1][col])
    assert value == pytest.approx(s.results[added[0].key].analysis.result.values["open_time"], rel=1e-5)
    assert rows[3][col] == ""  # a failed video has empty cells, never zeros
    stats = {(r[0], r[2]): r for r in rows[4:]}
    assert set(stats) == {("mean of group", "control"), ("SD of group", "control"), ("n of group", "control")}
    assert float(stats[("mean of group", "control")][col]) == pytest.approx(value, rel=1e-5)
    assert float(stats[("SD of group", "control")][col]) == pytest.approx(0.0, abs=1e-9)
    assert stats[("n of group", "control")][col] == "2"
    # a corrected or re-started video shows its corrected numbers, as on screen
    r = s.results[added[0].key]
    s.set_start(added[0].key, r.analysis.result.window_s[0] + 0.3)
    rows2, _, _ = s.group_rows()
    assert rows2[0]["open_time"] == r.analysis.result.values["open_time"]


def test_the_camera_check_is_kept_per_video_against_the_fitted_one(three_videos):
    from vole.batch import CameraCheck, camera_check

    s, added = three_videos
    assert s.videos_to_compare() == []  # no reference yet
    s.set_camera_reference(added[0].key)
    assert [v.key for v in s.videos_to_compare()] == [added[1].key, added[2].key]
    same = camera_check(added[0].path, added[1].path)
    assert not same.moved and same.distance_px < 1.0
    s.set_camera_check(added[1].key, same)
    s.set_camera_check(added[2].key, CameraCheck(str(added[2].path), (6.0, -4.0), 7.2, 0.9, True, "moved"))
    assert s.videos_to_compare() == []
    assert [v.key for v, _ in s.moved_videos()] == [added[2].key]
    s.remove_video(added[2].key)
    assert s.moved_videos() == []
    s.set_camera_reference(added[1].key)  # the maze is now fitted on another video: compare again
    assert s.camera_checks == {} and [v.key for v in s.videos_to_compare()] == [added[0].key]
    t = Session()
    open_session(t, save_session(s))
    assert t.camera_reference == added[1].key



def test_the_group_table_with_the_users_own_columns_and_means_per_one_of_them(three_videos, tmp_path):
    s, added = three_videos
    s.add_column("Sex")
    s.set_subject(added[0].key, animal="M1", group="control")
    s.set_subject(added[1].key, animal="M2", group="treated")
    s.set_column_value(added[0].key, "Sex", "F")
    s.set_column_value(added[1].key, "Sex", "F")
    s.set_summary_by("Sex")
    with s.write_group_table(tmp_path / "g.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    assert rows[0][:5] == ["video", "animal", "group", "Sex", "status"]
    assert rows[1][:5] == ["Mouse_A.MP4", "M1", "control", "F", "done"]
    stats = {(r[0], r[3]) for r in rows[4:]}
    assert ("mean of Sex", "F") in stats and ("n of Sex", "F") in stats
    with pytest.raises(ValueError):
        s.add_column("sex")
    from vole.app.saved_session import open_session, save_session
    from vole.app.session import Session

    t = Session()
    open_session(t, save_session(s, tmp_path / "saved" / "vole_session.json"))
    assert t.extra_columns == ["Sex"] and t.summary_by == "Sex" and t.videos[0].extra == {"Sex": "F"}
    s.remove_column("Sex")
    assert s.extra_columns == [] and s.summary_by == "" and added[0].extra == {}
