"""The card for tracking by hand (clicking the animal on every few seconds of video, blind to the tracking) and
how far the tracking was from those marks. It lives on the Validate step, beside the two-minute check: both
measure the tracking against the user's own blind marks (second review, 2026-11-24: on Review it duplicated
the check, and Review is for watching and fixing)."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtWidgets import QPushButton, QWidget

from .session import Session
from .widgets import card, label


class HandTrackingCard(QWidget):
    """``key()`` gives the video on show; ``before()`` is called before the window opens (pause a player)."""

    def __init__(self, session: Session, key: Callable[[], str | None],
                 before: Callable[[], None] | None = None) -> None:
        super().__init__()
        from PySide6.QtWidgets import QVBoxLayout

        self.session = session
        self._key = key
        self._before = before
        self._kept: dict[str, dict] = {}  # marks made so far, per video, while the application runs
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        box, hl = card(margins=14)
        outer.addWidget(box)
        hl.addWidget(label("More frames: track by hand", "sectionTitle"))
        hl.addWidget(label("Optional. Click the animal on every 0.5 to 5 seconds of the analysis window, on frames "
                           "shown without the tracking, to see how far the tracking is from your marks over the "
                           "whole test (the check above uses twenty frames).", "muted"))
        self.button = QPushButton("Track by hand")
        self.button.setToolTip("Mark the animal's body centre on every 0.5, 1, 2 or 5 seconds of the analysis window")
        self.button.clicked.connect(self.track)
        hl.addWidget(self.button)
        self.words = label("", "")
        self.words.setVisible(False)
        hl.addWidget(self.words)
        self.forget_button = QPushButton("Discard the hand tracking")
        self.forget_button.setToolTip("Forget the marks you made by hand on this video")
        self.forget_button.clicked.connect(self.discard)
        self.forget_button.setVisible(False)
        hl.addWidget(self.forget_button)
        session.changed.connect(lambda _what: self.update_words())

    def track(self) -> None:
        """Open the window where the user clicks the animal on every Nth frame."""
        from PySide6.QtWidgets import QDialog

        from .mark_by_hand import MarkByHandDialog

        key = self._key()
        r = self.session.results.get(key) if key else None
        entry = self.session.video(key) if key else None
        if r is None or entry is None or r.analysis is None or r.tracks is None:
            return
        if self._before is not None:
            self._before()
        kept = self._kept.get(key, {})
        dialog = MarkByHandDialog(entry.path, entry.index, r.tracks, tuple(r.analysis.result.window_s),
                                  marks=kept.get("marks"), every_s=kept.get("every_s", 1.0), parent=self)
        accepted = dialog.exec() == QDialog.DialogCode.Accepted
        self._kept[key] = {"marks": dict(dialog.marks), "every_s": dialog.every_s}
        if accepted and dialog.result is not None:
            self.session.set_manual_tracks(key, dialog.result)
        self.update_words()

    def discard(self) -> None:
        key = self._key()
        if key is None:
            return
        self.session.set_manual_tracks(key, None)
        self._kept.pop(key, None)
        self.update_words()

    def update_words(self) -> None:
        from .page_review import track_comparison_words

        key = self._key()
        r = self.session.results.get(key) if key else None
        words = track_comparison_words(r.track_comparison) if r is not None else ""
        self.words.setText(words)
        self.words.setVisible(bool(words))
        has = r is not None and r.manual_tracks is not None
        self.forget_button.setVisible(has)
        self.button.setText("Track by hand again" if has else "Track by hand")
