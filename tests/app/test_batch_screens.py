"""The batch parts of the screens: a folder of videos with animals and groups, the camera card on
the Arena step, the gallery and the group table on the Results step (offscreen)."""

from __future__ import annotations

import csv
import shutil

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QLineEdit

from tests.app.conftest import process_until
from vole.app.session import Session


@pytest.fixture
def three_videos(qapp, synth_maze, synth_tracks, tmp_path):
    """Three copies of the synthetic video, the first two analysed, the third failed."""
    from vole.tracks import load_tracks
    from vole.video import build_index

    synth, fit, animal_cm = synth_maze
    _, paths = synth_tracks
    folder = tmp_path / "videos"
    folder.mkdir()
    for name in ("mouse_b.mp4", "Mouse_A.MP4", "mouse_c.avi"):
        shutil.copy(synth.video_path, folder / name)
    s = Session()
    s.animal_length_cm = animal_cm
    s.out_dir = tmp_path / "results"
    added = s.add_folder(folder)
    for v in added:
        s.set_index(v.key, build_index(v.path))
    s.set_fit(type(fit)(**fit.__dict__))
    s.duration_min = 0.05
    tracks = load_tracks(paths["tracks"])
    for v in added[:2]:
        s.set_tracks(v.key, tracks)
        s.results[v.key].paths = {name: str(path) for name, path in paths.items()}
    s.result(added[2].key).status, s.result(added[2].key).message = "error", "It could not be opened."
    return s, added, folder


# ---------------------------------------------------------------------- Videos step
def test_the_folder_button_path_adds_and_reads_every_video(qapp, three_videos, tmp_path):
    from vole.app.page_videos import VideosPage

    _, _, folder = three_videos
    s = Session()
    page = VideosPage(s)
    page.add_folder(folder)
    assert [v.name for v in s.videos] == ["Mouse_A.MP4", "mouse_b.mp4", "mouse_c.avi"]
    process_until(lambda: not any(v.loading for v in s.videos), timeout=60)
    assert page.table.rowCount() == 3 and all(v.index is not None for v in s.videos)
    page.add_folder(folder)  # nothing new
    assert "No new videos" in page.status.text()
    assert page.folder_button.text() == "Add a folder…"


def test_typing_an_animal_and_group_reaches_the_session_and_survives_a_refresh(qapp, three_videos):
    from vole.app.page_videos import ANIMAL, GROUP, VideosPage

    s, added, _ = three_videos
    page = VideosPage(s)
    assert "one row per animal" in page.subject_hint.text()
    page.table.item(0, ANIMAL).setText("M1")
    page.table.item(0, GROUP).setText("control")
    page.table.item(1, GROUP).setText("control")
    assert not page.summary_by.isVisibleTo(page)  # no column of the user's own yet: means per group only
    assert page.add_column("Treatment") and not page.add_column("group")  # a fixed column's name is refused
    TREATMENT = page.column_of("Treatment")
    page.table.item(1, TREATMENT).setText("saline")
    assert (added[0].animal, added[0].group, added[1].treatment) == ("M1", "control", "saline")
    assert page.add_column("Sex")
    page.table.item(0, page.column_of("Sex")).setText("F")
    assert added[0].extra == {"Sex": "F"} and page.table.horizontalHeaderItem(page.notes_col()).text() == "Notes"
    assert s.groups() == ["control"]
    page.refresh()
    s.changed.emit("results")  # something else changed: the table is filled again
    assert page.table.item(0, ANIMAL).text() == "M1" and page.table.item(1, TREATMENT).text() == "saline"
    flags = page.table.item(0, GROUP).flags()
    assert flags & Qt.ItemFlag.ItemIsEditable and not page.table.item(0, 0).flags() & Qt.ItemFlag.ItemIsEditable
    # an editor open in a cell is not closed by a refresh
    page.table.editItem(page.table.item(2, GROUP))
    page.refresh()
    assert page.table.findChildren(QLineEdit)


def test_the_group_editor_suggests_groups_already_used(qapp, three_videos):
    from vole.app.page_videos import GROUP, VideosPage

    s, added, _ = three_videos
    s.set_subject(added[0].key, group="knock-out")
    page = VideosPage(s)
    editor = page.table.itemDelegateForColumn(GROUP).createEditor(page.table, None, None)
    assert editor.completer().model().stringList() == ["knock-out"]


# ---------------------------------------------------------------------- Arena step
def test_the_arena_card_says_same_place_for_copies_of_one_video(qapp, three_videos):
    from vole.app.page_arena import ArenaPage, same_place_words

    s, added, _ = three_videos
    page = ArenaPage(s)
    page.refresh()
    assert s.camera_reference == added[0].key
    process_until(lambda: not s.videos_to_compare() and page._camera_running is None, timeout=90)
    page._show_camera()
    assert not page.camera_box.isHidden()
    assert page.camera_words.text() == same_place_words(3) == (
        "The camera and maze are in the same place in all 3 videos (within 3 pixels).")
    assert not page.camera_warning.isVisibleTo(page) and s.moved_videos() == []


def test_the_arena_card_lists_a_moved_video_and_the_advice(qapp, three_videos):
    from vole.app.page_arena import MOVED_ADVICE, ArenaPage
    from vole.batch import CameraCheck

    s, added, _ = three_videos
    page = ArenaPage(s)
    page.refresh()
    process_until(lambda: not s.videos_to_compare() and page._camera_running is None, timeout=90)
    s.set_camera_check(added[2].key, CameraCheck(str(added[2].path), (6.0, -4.0), 7.2, 0.9, True,
                                                 "It is 7 pixels right of the first video."))
    page._show_camera()
    text = page.camera_warning.text()
    assert page.camera_warning.isVisibleTo(page)
    assert "mouse_c.avi: It is 7 pixels right of the first video." in text and MOVED_ADVICE in text
    assert "Mouse_A" not in text and "mouse_b" not in text


def test_the_arena_card_waits_while_comparing_and_ignores_a_stale_answer(qapp, three_videos):
    from vole.app.page_arena import COMPARING, ArenaPage
    from vole.batch import CameraCheck

    s, added, _ = three_videos
    page = ArenaPage(s)
    page.refresh()
    assert page._camera_running == added[0].key
    assert page.camera_words.text() == COMPARING
    # flipping to another video to check the fit does not change what is compared with what
    page.chooser.combo.setCurrentIndex(1)
    assert s.camera_reference == added[0].key
    process_until(lambda: page._camera_running is None and not s.videos_to_compare(), timeout=120)
    assert s.camera_reference == added[0].key
    assert set(s.camera_checks) == {added[1].key, added[2].key}
    assert all(isinstance(c, CameraCheck) for c in s.camera_checks.values())


def test_the_arena_card_is_hidden_for_one_video(qapp, three_videos):
    from vole.app.page_arena import ArenaPage

    s, added, _ = three_videos
    s.remove_video(added[2].key)
    s.remove_video(added[1].key)
    page = ArenaPage(s)
    page.refresh()
    assert page.camera_box.isHidden() and page._camera_running is None


# ---------------------------------------------------------------------- Results step
def test_the_gallery_shows_the_worst_first_and_a_click_selects_the_video(qapp, three_videos):
    from vole.app.page_results import ResultsPage

    s, added, _ = three_videos
    s.set_subject(added[0].key, animal="M1", group="control")
    page = ResultsPage(s)
    page.show()
    page.refresh()
    assert [t.key for t in page.tile_widgets][0] == added[2].key  # the failed one is first
    assert len(page.tile_widgets) == 3
    first = page.tile_widgets[0]
    words = [w.text() for w in first.findChildren(QLabel)]
    assert "It could not be opened." in words and "mouse_c.avi" in words
    done = next(t for t in page.tile_widgets if t.key == added[0].key)
    words = [w.text() for w in done.findChildren(QLabel)]
    assert "M1 · control" in words
    assert any(w.startswith("Position found in ") and w.endswith("% of the test") for w in words)
    assert any(w.endswith("% marked for a look") for w in words)
    process_until(lambda: all(k in page._tile_pictures for k in (added[0].key, added[1].key)), timeout=60)
    assert not done.picture.pixmap().isNull() and done.picture.pixmap().width() <= 160
    # clicking the tile of the second video shows it in the rest of the page
    page.tile_widgets[-1].clicked.emit(page.tile_widgets[-1].key)
    assert page.chooser.key() == page.tile_widgets[-1].key == page.key
    page.tile_widgets[1].clicked.emit(page.tile_widgets[1].key)
    assert page.key == page.tile_widgets[1].key
    page.hide()


def test_the_group_table_button_path_writes_the_file_and_says_where(qapp, three_videos, tmp_path):
    from vole.app.page_results import ResultsPage

    s, added, _ = three_videos
    s.set_subject(added[0].key, animal="M1", group="control")
    s.set_subject(added[1].key, animal="M2", group="control")
    page = ResultsPage(s)
    target = tmp_path / "out" / "group_table.csv"
    target.parent.mkdir()
    page.write_group_table(target)
    assert str(target) in page.status.text()
    with target.open(encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    assert rows[0][:3] == ["video", "animal", "group"] and rows[1][1] == "M1"
    page.write_group_table(target.parent)  # a folder, not a file
    assert "could not be saved" in page.status.text()


def test_export_results_writes_the_group_table_too(qapp, three_videos, tmp_path):
    from vole.app.page_results import export_all

    s, _, _ = three_videos
    written = export_all(s, tmp_path / "exported")
    assert "group_table.csv" in {p.name for p in written} and (tmp_path / "exported" / "group_table.csv").exists()
