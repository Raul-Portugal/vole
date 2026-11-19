"""Step 1: which videos to analyse."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor, QDragEnterEvent, QDropEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCompleter,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLineEdit,
    QPushButton,
    QStyledItemDelegate,
    QTableWidget,
    QTableWidgetItem,
)

from . import theme
from .session import Session, format_duration
from .threads import run_in_thread
from .widgets import Page, card, label

VIDEO_FILTER = "Videos (*.mp4 *.avi *.mov *.mkv *.wmv *.mpg *.mpeg *.m4v);;All files (*)"


def open_error_message(exc: BaseException, name: str) -> str:
    """What to tell the user when a video cannot be opened."""
    from vole.video import VideoError

    if isinstance(exc, VideoError):
        return f"{exc} Check that the file plays in a video player; if it does, try converting it to MP4."
    if isinstance(exc, PermissionError):
        return f"{name} could not be read: this computer does not allow access to it. Copy it to a folder you own."
    return f"{name} could not be opened ({exc}). Check that it is a video file and that it is not damaged."


COLUMNS = ["Video", "Length", "Picture size", "Animal", "Group", "Treatment", "Notes"]
ANIMAL, GROUP, TREATMENT, NOTES = 3, 4, 5, 6
SUBJECT_FIELDS = {ANIMAL: "animal", GROUP: "group", TREATMENT: "treatment"}
SUBJECT_HINT = ("Name the animal and its group to get a table with one row per animal and the mean of "
                "each group (Results step). Optional. For tail suspension with several mice in one video, type "
                "their names or groups separated by commas, left to right.")
SOCIAL_SUBJECT_HINT = ("Animals sharing the arena: in the Animal column type their names separated by commas, one per "
                       "animal (for example: Rex, Tom). Groups and treatments: one for all, or one per animal, "
                       "separated by commas. Without names they are called Animal 1, Animal 2 ...")


def social_names_problem(session: Session, v) -> str:  # noqa: ANN001 - VideoEntry
    """For animals sharing an arena: plain words when the names typed do not fit the number of animals."""
    if not session.is_social or not v.animal.strip():
        return ""
    n = session.compartment_count()
    typed = [a.strip() for a in v.animal.split(",")]
    if len(typed) == n and all(typed) and len(set(typed)) == n:
        return ""
    numbered = ", ".join(f"Animal {k + 1}" for k in range(n))
    if len(set(typed)) != len(typed) and len(typed) == n:
        return f"two animals have the same name, so they are called {numbered}"
    return (f"{len(typed)} name{'s' if len(typed) != 1 else ''} typed for {n} animals, so they are called "
            f"{numbered}; type one name per animal, separated by commas")


class GroupDelegate(QStyledItemDelegate):
    """Typing a group suggests the groups already used."""

    def __init__(self, groups, parent=None) -> None:  # noqa: ANN001
        super().__init__(parent)
        self._groups = groups

    def createEditor(self, parent, option, index):  # noqa: ANN001, ANN201
        editor = QLineEdit(parent)
        completer = QCompleter(self._groups(), editor)
        completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        editor.setCompleter(completer)
        return editor


class VideosPage(Page):
    def __init__(self, session: Session) -> None:
        super().__init__("What do you want to analyse?",
                         "Add the videos of your maze tests (elevated plus maze or Y-maze; you choose "
                         "the test in the next step). You can also drop video files onto this window.")
        self.session = session
        self.setAcceptDrops(True)

        drop, dl = card(margins=24)
        dl.addWidget(label("Add videos", "sectionTitle"))
        dl.addWidget(label("Each video should show one test from above. All videos analysed together "
                           "should be filmed with the same camera position, so one arena fits them all.",
                           "muted"))
        row = QHBoxLayout()
        self.add_button = QPushButton("Add videos…")
        self.add_button.setObjectName("primary")
        self.add_button.clicked.connect(self.choose_files)
        row.addWidget(self.add_button)
        self.folder_button = QPushButton("Add a folder…")
        self.folder_button.setToolTip("Add every video in a folder (not its subfolders)")
        self.folder_button.clicked.connect(self.choose_folder)
        row.addWidget(self.folder_button)
        row.addWidget(label("or drop files here", "muted", wrap=False))
        row.addStretch(1)
        self.open_button = QPushButton("Open saved work…")
        self.open_button.setToolTip("Your work is saved as you go, as vole_session.json in the results "
                                    "folder. Open it to carry on where you stopped.")
        self.open_button.clicked.connect(self.choose_saved)
        row.addWidget(self.open_button)
        dl.addLayout(row)
        self.body_layout.addWidget(drop)

        listing, ll = card()
        ll.addWidget(label("Your videos", "sectionTitle"))
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.DoubleClicked
                                   | QAbstractItemView.EditTrigger.EditKeyPressed
                                   | QAbstractItemView.EditTrigger.AnyKeyPressed)
        self.table.setWordWrap(True)
        self.table.setShowGrid(False)
        head = self.table.horizontalHeader()
        head.setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
        head.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        head.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        for c in (ANIMAL, GROUP, TREATMENT):
            head.setSectionResizeMode(c, QHeaderView.ResizeMode.Interactive)
            self.table.setColumnWidth(c, 110)
        head.setSectionResizeMode(NOTES, QHeaderView.ResizeMode.Stretch)
        self.table.setColumnWidth(0, 250)
        self.table.setItemDelegateForColumn(GROUP, GroupDelegate(self.session.groups, self.table))
        self.table.itemChanged.connect(self._subject_edited)
        self.table.setMinimumHeight(220)
        ll.addWidget(self.table)
        self.subject_hint = label(SUBJECT_HINT, "muted")
        ll.addWidget(self.subject_hint)
        self.empty_hint = label("No videos yet.", "muted")
        ll.addWidget(self.empty_hint)
        rr = QHBoxLayout()
        self.remove_button = QPushButton("Remove selected")
        self.remove_button.clicked.connect(self.remove_selected)
        rr.addWidget(self.remove_button)
        rr.addStretch(1)
        ll.addLayout(rr)
        self.body_layout.addWidget(listing)
        self.body_layout.addStretch(1)

        self.status = label("", "muted")
        self.bar.addWidget(self.status, 1)
        self.next_button = QPushButton("Continue")
        self.next_button.setObjectName("primary")
        self.bar.addWidget(self.next_button)
        session.changed.connect(self._session_changed)
        self.refresh()

    # ------------------------------------------------------------------ saved work
    def choose_saved(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open saved work", "", "Saved work (vole_session.json)")
        if path:
            self.open_saved(Path(path))

    def open_saved(self, path: Path) -> list[str]:
        """Open a saved session into this (empty) one; the words say what could not be restored."""
        from PySide6.QtCore import Qt
        from PySide6.QtGui import QGuiApplication

        from .saved_session import SessionFileError, open_session

        QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            problems = open_session(self.session, path)
        except SessionFileError as exc:
            problems = [str(exc)]
        finally:
            QGuiApplication.restoreOverrideCursor()
        self.refresh()
        self.status.setText(" ".join(problems) if problems else f"Opened the work saved in {path.parent}.")
        return problems

    # ------------------------------------------------------------------ adding
    def choose_files(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(self, "Choose videos", "", VIDEO_FILTER)
        self.add_files([Path(f) for f in files])

    def choose_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Choose a folder of videos")
        if folder:
            self.add_folder(Path(folder))

    def add_folder(self, folder: Path) -> None:
        """Add every video in the folder (not its subfolders) and read each one."""
        added = self.session.add_folder(Path(folder))
        for entry in added:
            self._index(entry.key, entry.path)
        if not added:
            self.status.setText(f"No new videos in {Path(folder).name or folder}.")

    def add_files(self, paths: list[Path]) -> None:
        for path in paths:
            entry = self.session.add_video(Path(path))
            if entry is not None:
                self._index(entry.key, entry.path)

    def _subject_edited(self, item: QTableWidgetItem) -> None:
        field = SUBJECT_FIELDS.get(item.column())
        first = self.table.item(item.row(), 0)
        key = first.data(Qt.ItemDataRole.UserRole) if first is not None else None
        if field is not None and key is not None:
            self.session.set_subject(key, **{field: item.text()})

    def _session_changed(self, what: str) -> None:
        if what == "subjects":  # typed in this table: it already shows it; only the notes may change
            self._show_notes()
            return
        self.refresh()

    def _note_of(self, v) -> tuple[str, bool]:  # noqa: ANN001 - VideoEntry
        """The Notes cell of a video, and whether it is a problem to show in the warning colour."""
        if v.loading:
            return "", False
        if v.error:
            return v.error, True
        problems = self.session.label_problems(v.key)
        names = social_names_problem(self.session, v)
        if names:
            problems = [names, *problems]
        if problems:  # a group or treatment list that does not fit the number of mice, said while typing
            return "; ".join(p[:1].upper() + p[1:] for p in problems) + ".", True
        return v.note or "Frame timing is regular.", False

    def _show_notes(self) -> None:
        t = theme.current()
        self.table.blockSignals(True)
        for r, v in enumerate(self.session.videos):
            item = self.table.item(r, NOTES)
            if item is None:
                continue
            text, problem = self._note_of(v)
            if item.text() != text:
                item.setText(text)
                item.setToolTip(text)
            item.setForeground(_brush(t.error_text) if problem else QBrush())
        self.table.blockSignals(False)

    def _index(self, key: str, path: Path) -> None:
        def work():
            from vole.video import build_index

            return build_index(path)

        run_in_thread(work, lambda index: self.session.set_index(key, index),
                      lambda exc, _tb: self.session.set_index(key, None, open_error_message(exc, path.name)))

    def remove_selected(self) -> None:
        rows = sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True)
        keys = [self.session.videos[r].key for r in rows if r < len(self.session.videos)]
        for key in keys:
            self.session.remove_video(key)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        paths = [Path(u.toLocalFile()) for u in event.mimeData().urls() if u.isLocalFile()]
        self.add_files([p for p in paths if p.is_file()])
        event.acceptProposedAction()

    # ------------------------------------------------------------------ display
    def refresh(self) -> None:
        videos = self.session.videos
        self.open_button.setEnabled(not videos)  # saved work opens into an empty session
        self.table.blockSignals(True)  # filling the table is not the user typing
        self.table.setRowCount(len(videos))
        t = theme.current()
        for r, v in enumerate(videos):
            note, problem = self._note_of(v)
            if v.loading:
                cells = [v.name, "Reading…", "", "", "", "", ""]
            elif v.error:
                cells = [v.name, "", "", "", "", "", note]
            else:
                cells = [v.name, format_duration(v.duration_s), f"{v.index.width} × {v.index.height}",
                         "", "", "", note]
            subject = {ANIMAL: v.animal, GROUP: v.group, TREATMENT: v.treatment}
            for c, text in enumerate(cells):
                text = subject.get(c, text)
                item = self.table.item(r, c)
                if item is None:
                    item = QTableWidgetItem(text)
                    self.table.setItem(r, c, item)
                elif item.text() != text:
                    item.setText(text)  # an unchanged cell is left alone, so typing is not interrupted
                flags = Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsEnabled
                if c in SUBJECT_FIELDS and not v.error:
                    flags |= Qt.ItemFlag.ItemIsEditable
                item.setFlags(flags)
                item.setToolTip(text if c in (0, NOTES) else "")
                if c == 0:
                    item.setData(Qt.ItemDataRole.UserRole, v.key)
                if c == NOTES:
                    item.setForeground(_brush(t.error_text) if problem else QBrush())
        self.table.blockSignals(False)
        self.table.resizeRowsToContents()
        self.empty_hint.setVisible(not videos)
        self.subject_hint.setText(SOCIAL_SUBJECT_HINT if self.session.is_social else SUBJECT_HINT)
        animal_head = self.table.horizontalHeaderItem(ANIMAL)
        if animal_head is not None:
            animal_head.setToolTip("Names separated by commas, one per animal" if self.session.is_social else "")
        self.remove_button.setEnabled(bool(videos))
        loading = sum(v.loading for v in videos)
        good = len(self.session.good_videos)
        if loading:
            self.status.setText(f"Reading {loading} video{'s' if loading > 1 else ''}…")
        elif good:
            self.status.setText(f"{good} video{'s' if good > 1 else ''} ready.")
        else:
            self.status.setText("Add at least one video to continue.")
        self.next_button.setEnabled(self.session.is_complete(0))


def _brush(colour: str) -> QBrush:
    return QBrush(QColor(colour))
