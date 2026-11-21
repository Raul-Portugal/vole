"""The Videos step: typing in the table like a spreadsheet, earlier work offered again."""

from __future__ import annotations

import json

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QTableWidgetItem

from vole.app import recent
from vole.app.page_videos import SubjectTable


def _table(rows: int = 4, cols: int = 3) -> SubjectTable:
    t = SubjectTable(rows, cols)
    for r in range(rows):
        for c in range(cols):
            item = QTableWidgetItem("")
            flags = Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsEnabled
            if c > 0:  # the first column, like the video's name, cannot be typed in
                flags |= Qt.ItemFlag.ItemIsEditable
            item.setFlags(flags)
            t.setItem(r, c, item)
    return t


def test_enter_moves_down_and_shift_enter_up(qapp):
    t = _table()
    t.setCurrentCell(1, 1)
    t.keyPressEvent(QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Return, Qt.KeyboardModifier.NoModifier))
    assert (t.currentRow(), t.currentColumn()) == (2, 1)
    t.keyPressEvent(QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Return, Qt.KeyboardModifier.ShiftModifier))
    assert (t.currentRow(), t.currentColumn()) == (1, 1)


def test_paste_a_block_and_fill_down(qapp):
    t = _table()
    t.setCurrentCell(0, 1)
    t.paste("Rex\tsaline\r\nTom\tdrug\r\n")
    assert [t.item(r, 1).text() for r in range(2)] == ["Rex", "Tom"]
    assert [t.item(r, 2).text() for r in range(2)] == ["saline", "drug"]
    t.setCurrentCell(0, 0)
    t.paste("x\ty")  # the first column is not editable: only the second cell takes a value
    assert t.item(0, 0).text() == "" and t.item(0, 1).text() == "y"
    t.clearSelection()
    for r in range(4):
        t.item(r, 2).setSelected(True)
    t.fill_down()
    assert [t.item(r, 2).text() for r in range(4)] == ["saline"] * 4
    t.clearSelection()
    t.item(3, 1).setSelected(True)
    t.item(2, 1).setSelected(True)
    t.selectionModel().setCurrentIndex(t.model().index(2, 1), t.selectionModel().SelectionFlag.NoUpdate)
    t.paste("A")  # one value: into every selected cell
    assert t.item(2, 1).text() == "A" and t.item(3, 1).text() == "A"


def test_recent_folders_list_only_existing_saved_work(tmp_path, monkeypatch):
    monkeypatch.setenv("VOLE_CONFIG_DIR", str(tmp_path / "config"))
    a, b = tmp_path / "a" / "vole_results", tmp_path / "b" / "vole_results"
    for f in (a, b):
        f.mkdir(parents=True)
        (f / recent.SAVED_NAME).write_text(json.dumps({}), encoding="utf-8")
    recent.remember(a)
    recent.remember(b)
    recent.remember(a)  # opened again: first, once
    assert recent.recent() == [a.resolve(), b.resolve()]
    (b / recent.SAVED_NAME).unlink()
    assert recent.recent() == [a.resolve()]
    assert recent.saved_work_in(a) == a / recent.SAVED_NAME and recent.saved_work_in(b) is None


def test_videos_page_offers_earlier_work(qapp, tmp_path, monkeypatch):
    from vole.app.page_videos import VideosPage
    from vole.app.session import Session

    monkeypatch.setenv("VOLE_CONFIG_DIR", str(tmp_path / "config"))
    folder = tmp_path / "study" / "vole_results"
    folder.mkdir(parents=True)
    (folder / recent.SAVED_NAME).write_text("{}", encoding="utf-8")
    recent.remember(folder)
    page = VideosPage(Session())
    assert page.open_button.isEnabled()  # never greyed out any more
    assert [b.toolTip() for b in page.recent_buttons] == [str(folder.resolve())]
    assert not page.recent_title.isHidden()
