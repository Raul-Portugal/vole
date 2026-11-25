"""The help window: a list of topics on the left, the topic on the right (words in ``help_text``)."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QListWidget,
    QListWidgetItem,
    QTextBrowser,
    QWidget,
)

from .help_text import TOPICS


class HelpWindow(QDialog):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Vole help")
        self.setWindowFlag(Qt.WindowType.WindowContextHelpButtonHint, False)
        self.resize(900, 620)
        lay = QHBoxLayout(self)
        self.topics = QListWidget()
        self.topics.setFixedWidth(220)
        for key, title, _ in TOPICS:
            item = QListWidgetItem(title)
            item.setData(Qt.ItemDataRole.UserRole, key)
            self.topics.addItem(item)
        lay.addWidget(self.topics)
        self.text = QTextBrowser()
        self.text.setOpenExternalLinks(True)
        lay.addWidget(self.text, 1)
        self.topics.currentRowChanged.connect(self._show_row)
        self.topics.setCurrentRow(0)

    def _show_row(self, row: int) -> None:
        if 0 <= row < len(TOPICS):
            _, title, body = TOPICS[row]
            self.text.setHtml(f"<h2>{title.lstrip('0123456789 ')}</h2>{body}")

    def show_topic(self, key: str) -> None:
        for row, (k, _, _) in enumerate(TOPICS):
            if k == key:
                self.topics.setCurrentRow(row)
                return

    def current_key(self) -> str:
        return TOPICS[self.topics.currentRow()][0]
