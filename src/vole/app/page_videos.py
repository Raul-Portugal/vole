"""Step 1: which videos to analyse."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QModelIndex, Qt
from PySide6.QtGui import (
    QBrush,
    QColor,
    QDragEnterEvent,
    QDropEvent,
    QGuiApplication,
    QKeyEvent,
    QKeySequence,
)
from PySide6.QtWidgets import (
    QAbstractItemDelegate,
    QAbstractItemView,
    QComboBox,
    QCompleter,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QStyledItemDelegate,
    QTableWidget,
    QTableWidgetItem,
)

from . import recent, theme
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


BASE_COLUMNS = ["Video", "Length", "Picture size", "Animal", "Group"]
COLUMNS = [*BASE_COLUMNS, "Notes"]  # without columns of the user's own
ANIMAL, GROUP, NOTES = 3, 4, 5  # NOTES moves right by one for each column the user adds
FIRST_EXTRA = 5
SUBJECT_FIELDS = {ANIMAL: "animal", GROUP: "group"}
SUBJECT_HINT = ("Name the animal and its group to get a table with one row per animal and the mean of "
                "each group (Results step). Optional. Add a column for anything else that describes the animals "
                "(sex, genotype, dose, day): it goes into every table, and the means can be taken per its values "
                "instead. For tail suspension with several mice in one video, type their names or groups "
                "separated by commas, left to right.")
KEYS_HINT = (" Typing: Enter goes down, Tab goes right; paste a column copied from a spreadsheet; Ctrl+D "
             "fills the selected cells down.")
SOCIAL_SUBJECT_HINT = ("Animals sharing the arena: in the Animal column type their names separated by commas, one per "
                       "animal (for example: Rex, Tom). Groups and other columns: one for all, or one per animal, "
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


class SubjectTable(QTableWidget):
    """The video table, typed in like a spreadsheet: Enter moves down, Tab moves right (Shift goes
    back), a block copied from a spreadsheet can be pasted, Ctrl+D fills the selection down."""

    def closeEditor(self, editor, hint) -> None:  # noqa: ANN001
        # Enter while typing submits the cell; go to the cell below, as in a spreadsheet
        down = hint == QAbstractItemDelegate.EndEditHint.SubmitModelCache
        super().closeEditor(editor, QAbstractItemDelegate.EndEditHint.NoHint if down else hint)
        if down:
            self.step(1)

    def step(self, rows: int) -> None:
        cur = self.currentIndex()
        if not cur.isValid():
            return
        r = cur.row() + rows
        if 0 <= r < self.rowCount():
            self.setCurrentCell(r, cur.column())

    def keyPressEvent(self, event: QKeyEvent) -> None:
        editing = self.state() == QAbstractItemView.State.EditingState
        if not editing and event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.step(-1 if event.modifiers() & Qt.KeyboardModifier.ShiftModifier else 1)
            return
        if not editing and event.matches(QKeySequence.StandardKey.Paste):
            self.paste(QGuiApplication.clipboard().text())
            return
        if event.key() == Qt.Key.Key_D and event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.fill_down()
            return
        if not editing and event.key() == Qt.Key.Key_Delete:
            for item in self.selectedItems():
                if item.flags() & Qt.ItemFlag.ItemIsEditable:
                    item.setText("")
            return
        super().keyPressEvent(event)

    def _set(self, r: int, c: int, text: str) -> None:
        item = self.item(r, c)
        if item is not None and item.flags() & Qt.ItemFlag.ItemIsEditable and item.text() != text:
            item.setText(text)

    def paste(self, text: str) -> None:
        """A block of text (tabs between cells, a line per row) from the current cell on; a single
        value goes into every selected cell."""
        cur = self.currentIndex()
        if not cur.isValid() or not text:
            return
        rows = [line.split("\t") for line in text.replace("\r\n", "\n").rstrip("\n").split("\n")]
        if len(rows) == 1 and len(rows[0]) == 1:
            for ix in self.selectedIndexes() or [cur]:
                self._set(ix.row(), ix.column(), rows[0][0].strip())
            return
        for i, cells in enumerate(rows):
            for j, value in enumerate(cells):
                r, c = cur.row() + i, cur.column() + j
                if r < self.rowCount() and c < self.columnCount():
                    self._set(r, c, value.strip())

    def fill_down(self) -> None:
        """Each selected column gets the value of its top selected cell."""
        by_col: dict[int, list[QModelIndex]] = {}
        for ix in self.selectedIndexes():
            by_col.setdefault(ix.column(), []).append(ix)
        for col, ixs in by_col.items():
            ixs.sort(key=lambda ix: ix.row())
            top = self.item(ixs[0].row(), col)
            if top is None:
                continue
            for ix in ixs[1:]:
                self._set(ix.row(), col, top.text())


class VideosPage(Page):
    def __init__(self, session: Session) -> None:
        super().__init__("What do you want to analyse?",
                         "Add the videos of your tests (mazes, open field, swim or tail suspension, social "
                         "and object tests, and others); you choose the test in the next step. You can also "
                         "drop video files onto this window.")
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
        # saved work found for the videos just added (their results folder already holds some)
        self.found_row = QHBoxLayout()
        self.found_words = label("", "warning")
        self.found_row.addWidget(self.found_words, 1)
        self.found_button = QPushButton("Open that work")
        self.found_button.clicked.connect(self._open_found)
        self.found_row.addWidget(self.found_button)
        dl.addLayout(self.found_row)
        self._found: Path | None = None
        # the results folders worked in lately, offered while the list is empty
        self.recent_title = label("Carry on with earlier work", "sectionTitle")
        dl.addWidget(self.recent_title)
        self.recent_list = QHBoxLayout()
        dl.addLayout(self.recent_list)
        self.recent_buttons: list[QPushButton] = []
        self.body_layout.addWidget(drop)

        # a first try without one's own videos: the example shipped with Vole (vole.example)
        self.example_card, el = card(margins=24)
        el.addWidget(label("New to Vole?", "sectionTitle"))
        el.addWidget(label("Try it on an example: a 5.5-minute elevated plus maze recording shared by Sturman et al. "
                           "(2020, CC BY 4.0). It is copied to your Documents folder (Vole example), so its results "
                           "are yours. The guide above each step says what to do; Help (F1) says more.", "muted"))
        er = QHBoxLayout()
        self.example_button = QPushButton("Try the example video")
        self.example_button.setObjectName("primary")
        self.example_button.clicked.connect(self.add_example)
        er.addWidget(self.example_button)
        er.addStretch(1)
        el.addLayout(er)
        self.body_layout.addWidget(self.example_card)

        listing, ll = card()
        ll.addWidget(label("Your videos", "sectionTitle"))
        self.table = SubjectTable(0, len(COLUMNS))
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
        for c in (ANIMAL, GROUP):
            head.setSectionResizeMode(c, QHeaderView.ResizeMode.Interactive)
            self.table.setColumnWidth(c, 110)
        head.setSectionResizeMode(NOTES, QHeaderView.ResizeMode.Stretch)
        self.table.setColumnWidth(0, 250)
        self.table.setItemDelegateForColumn(GROUP, GroupDelegate(self.session.groups, self.table))
        head.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        head.customContextMenuRequested.connect(self._header_menu)
        self._columns_shown: list[str] = []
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
        self.add_column_button = QPushButton("Add a column…")
        self.add_column_button.setToolTip("A column of your own to describe the animals: sex, genotype, dose, day … "
                                          "(right-click a column's title to remove it)")
        self.add_column_button.clicked.connect(self.ask_column)
        rr.addWidget(self.add_column_button)
        rr.addStretch(1)
        self.summary_words = label("Means per", "muted", wrap=False)
        rr.addWidget(self.summary_words)
        self.summary_by = QComboBox()
        self.summary_by.setToolTip("The group table on the Results step gives the mean, SD and n per value of this "
                                   "column")
        self.summary_by.currentIndexChanged.connect(self._summary_chosen)
        rr.addWidget(self.summary_by)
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
            self.open_saved(Path(path), ask=True)

    def _clear_for_opening(self) -> bool:
        """Saved work opens into an empty session: with videos in the list, ask before setting them
        aside (work already done on them stays saved in their results folder)."""
        if not self.session.videos:
            return True
        answer = QMessageBox.question(
            self, "Open saved work",
            "Open the saved work instead of the videos in the list now? Work already done on them stays "
            "saved in their results folder and can be opened again.")
        return answer == QMessageBox.StandardButton.Yes

    def _clear(self) -> None:
        for v in list(self.session.videos):
            self.session.remove_video(v.key)

    def _open_found(self) -> None:
        if self._found is not None:
            self.open_saved(self._found)

    def open_saved(self, path: Path, ask: bool = False) -> list[str]:
        """Open saved work; videos already in the list are set aside first (after asking, with
        ``ask``). The words say what could not be restored."""
        if ask and not self._clear_for_opening():
            return []
        self._clear()
        from .saved_session import SessionFileError, open_session

        self._found = None
        QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            problems = open_session(self.session, path)
        except SessionFileError as exc:
            problems = [str(exc)]
        finally:
            QGuiApplication.restoreOverrideCursor()
        if self.session.videos:
            recent.remember(path.parent)
        self.refresh()
        self.status.setText(" ".join(problems) if problems else f"Opened the work saved in {path.parent}.")
        return problems

    # ------------------------------------------------------------------ adding
    def add_example(self, folder: Path | None = None) -> bool:
        """Copy the example video to the user's documents (or ``folder``) and add it."""
        from vole import example

        try:
            path = example.copy_example(folder)
        except OSError as exc:
            self.status.setText(f"The example could not be copied: {exc}")
            return False
        self.add_files([path])
        entry = next((v for v in self.session.videos if v.path == path), None)
        if entry is not None and not entry.animal:
            self.session.set_subject(entry.key, animal=example.ANIMAL)
        return True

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

    # ------------------------------------------------------------------ the user's own columns
    def notes_col(self) -> int:
        return FIRST_EXTRA + len(self.session.extra_columns)

    def column_of(self, name: str) -> int:
        return FIRST_EXTRA + self.session.extra_columns.index(name)

    def ask_column(self) -> None:
        from PySide6.QtWidgets import QInputDialog

        name, ok = QInputDialog.getText(self, "Add a column", "Name of the column (for example: Sex, Genotype, Dose):")
        if ok:
            self.add_column(name)

    def add_column(self, name: str) -> bool:
        try:
            self.session.add_column(name)
        except ValueError as exc:
            self.status.setText(str(exc)[:1].upper() + str(exc)[1:] + ".")
            return False
        return True

    def _header_menu(self, pos) -> None:  # noqa: ANN001
        from PySide6.QtWidgets import QMenu

        col = self.table.horizontalHeader().logicalIndexAt(pos)
        extras = self.session.extra_columns
        if not FIRST_EXTRA <= col < FIRST_EXTRA + len(extras):
            return
        name = extras[col - FIRST_EXTRA]
        menu = QMenu(self)
        act = menu.addAction(f"Remove the column {name}")
        if menu.exec(self.table.horizontalHeader().mapToGlobal(pos)) is act:
            answer = QMessageBox.question(self, "Remove a column",
                                          f"Remove the column {name} and what is typed in it?")
            if answer == QMessageBox.StandardButton.Yes:
                self.session.remove_column(name)

    def _summary_chosen(self) -> None:
        name = self.summary_by.currentData()
        if name is not None and name != self.session.summary_by:
            self.session.set_summary_by(name)

    def _show_columns(self) -> None:
        """The table's columns: the fixed ones, the user's, then the notes."""
        extras = list(self.session.extra_columns)
        if extras != self._columns_shown or self.table.columnCount() != len(BASE_COLUMNS) + len(extras) + 1:
            self._columns_shown = extras
            self.table.setColumnCount(len(BASE_COLUMNS) + len(extras) + 1)
            self.table.setHorizontalHeaderLabels([*BASE_COLUMNS, *extras, "Notes"])
            head = self.table.horizontalHeader()
            for c in range(FIRST_EXTRA, FIRST_EXTRA + len(extras)):
                head.setSectionResizeMode(c, QHeaderView.ResizeMode.Interactive)
                self.table.setColumnWidth(c, 110)
            head.setSectionResizeMode(self.notes_col(), QHeaderView.ResizeMode.Stretch)
            self.table.setRowCount(0)  # filled again below, cell by cell
        self.summary_by.blockSignals(True)
        self.summary_by.clear()
        self.summary_by.addItem("Group", "")
        for c in extras:
            self.summary_by.addItem(c, c)
        self.summary_by.setCurrentIndex(max(self.summary_by.findData(self.session.summary_by), 0))
        self.summary_by.blockSignals(False)
        for w in (self.summary_words, self.summary_by):
            w.setVisible(bool(extras))

    def _subject_edited(self, item: QTableWidgetItem) -> None:
        field = SUBJECT_FIELDS.get(item.column())
        first = self.table.item(item.row(), 0)
        key = first.data(Qt.ItemDataRole.UserRole) if first is not None else None
        if key is None:
            return
        if field is not None:
            self.session.set_subject(key, **{field: item.text()})
        elif FIRST_EXTRA <= item.column() < self.notes_col():
            self.session.set_column_value(key, self.session.extra_columns[item.column() - FIRST_EXTRA], item.text())

    def _session_changed(self, what: str) -> None:
        if what in ("behaviour_checks",):
            return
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
            item = self.table.item(r, self.notes_col())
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
    def _show_recent(self) -> None:
        """Earlier results folders, offered while the list is empty."""
        while self.recent_list.count():
            item = self.recent_list.takeAt(0)
            if item.widget() is not None:
                item.widget().hide()  # at once: out of its layout it would show at a default size until deleted
                item.widget().deleteLater()
        self.recent_buttons = []
        folders = [] if self.session.videos else recent.recent(4)
        for folder in folders:
            b = QPushButton(f"{folder.parent.name}/{folder.name}" if folder.parent.name else folder.name)
            b.setToolTip(str(folder))
            b.clicked.connect(lambda _=False, f=folder: self.open_saved(f / recent.SAVED_NAME))
            self.recent_list.addWidget(b)
            self.recent_buttons.append(b)
        self.recent_list.addStretch(1)
        self.recent_title.setVisible(bool(folders))

    def _look_for_saved_work(self) -> None:
        """Videos just added whose results folder already holds saved work: offer to open it."""
        found = None
        if self.session.good_videos and not self.session.results and not self.session.confirmed:
            found = recent.saved_work_in(self.session.out_dir or self.session.default_out_dir())
        self._found = found
        if found is not None:
            self.found_words.setText(f"Work saved earlier was found in {found.parent}. Open it to carry on where "
                                     "you stopped, or go on to start afresh.")
        for w in (self.found_words, self.found_button):
            w.setVisible(found is not None)

    def refresh(self) -> None:
        videos = self.session.videos
        self._show_recent()
        self._look_for_saved_work()
        self._show_columns()
        notes_col = self.notes_col()
        extras = self.session.extra_columns
        self.table.blockSignals(True)  # filling the table is not the user typing
        self.table.setRowCount(len(videos))
        t = theme.current()
        for r, v in enumerate(videos):
            note, problem = self._note_of(v)
            blank = [""] * (2 + len(extras))
            if v.loading:
                cells = [v.name, "Reading…", "", *blank, ""]
            elif v.error:
                cells = [v.name, "", "", *blank, note]
            else:
                cells = [v.name, format_duration(v.duration_s), f"{v.index.width} × {v.index.height}", *blank, note]
            subject = {ANIMAL: v.animal, GROUP: v.group,
                       **{FIRST_EXTRA + i: self.session.column_value(v, c) for i, c in enumerate(extras)}}
            for c, text in enumerate(cells):
                text = subject.get(c, text)
                item = self.table.item(r, c)
                if item is None:
                    item = QTableWidgetItem(text)
                    self.table.setItem(r, c, item)
                elif item.text() != text:
                    item.setText(text)  # an unchanged cell is left alone, so typing is not interrupted
                flags = Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsEnabled
                if c in subject and not v.error:
                    flags |= Qt.ItemFlag.ItemIsEditable
                item.setFlags(flags)
                item.setToolTip(text if c in (0, notes_col) else "")
                if c == 0:
                    item.setData(Qt.ItemDataRole.UserRole, v.key)
                if c == notes_col:
                    item.setForeground(_brush(t.error_text) if problem else QBrush())
        self.table.blockSignals(False)
        self.table.resizeRowsToContents()
        self.empty_hint.setVisible(not videos)
        from vole.example import example_path

        self.example_card.setVisible(not videos and example_path() is not None)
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
