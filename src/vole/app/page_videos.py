"""Step 1: which videos to analyse."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtGui import QBrush, QColor, QDragEnterEvent, QDropEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QPushButton,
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
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Video", "Length", "Picture size", "Notes"])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setWordWrap(True)
        self.table.setShowGrid(False)
        head = self.table.horizontalHeader()
        head.setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
        head.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        head.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        head.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.table.setColumnWidth(0, 340)
        self.table.setMinimumHeight(220)
        ll.addWidget(self.table)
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
        session.changed.connect(lambda _: self.refresh())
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

    def add_files(self, paths: list[Path]) -> None:
        for path in paths:
            entry = self.session.add_video(Path(path))
            if entry is not None:
                self._index(entry.key, entry.path)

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
        self.table.setRowCount(len(videos))
        t = theme.current()
        for r, v in enumerate(videos):
            if v.loading:
                cells = [v.name, "Reading…", "", ""]
            elif v.error:
                cells = [v.name, "", "", v.error]
            else:
                cells = [v.name, format_duration(v.duration_s), f"{v.index.width} × {v.index.height}",
                         v.note or "Frame timing is regular."]
            for c, text in enumerate(cells):
                item = QTableWidgetItem(text)
                item.setToolTip(text if c in (0, 3) else "")
                if c == 3 and v.error:
                    item.setForeground(_brush(t.error_text))
                self.table.setItem(r, c, item)
        self.table.resizeRowsToContents()
        self.empty_hint.setVisible(not videos)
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
