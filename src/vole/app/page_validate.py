"""Step 7: the two-minute check. The user clicks the animal on about 30 frames of their own video,
shown without any mark of the tracking, and sees how far the tracking was from their clicks."""

from __future__ import annotations

from typing import Any

import numpy as np
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QImage, QKeyEvent, QPainter
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QHeaderView,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .assays import arm_letters, group_sequences
from .page_arena import VideoChooser
from .session import Session, VideoResult, format_duration
from .threads import FrameDecoder
from .widgets import FrameView, Page, card, draw_animal, draw_arena, draw_cross, label, zone_group

ZONE_WORDS = {"open": "open arm", "closed": "closed arm", "centre": "centre", "wall": "near the walls",
              "light": "light compartment", "dark": "dark compartment"}  # by zone group
Y_ZONE_WORDS = {"arm_a": "arm A", "arm_b": "arm B", "arm_c": "arm C", "centre": "centre"}
STATE_WORDS = {"good": "found", "doubtful": "worth a look", "not_found": "not found", "not_analysed": "not found",
               "corrected": "found", "interpolated": "found"}
VIEW_MARGIN_PX = 24  # picture pixels around the maze in the check view


def zone_words(arena, zone: str | None) -> str:  # noqa: ANN001
    if zone is None:
        return "outside the pool" if getattr(arena, "kind", "") == "water_maze" else "outside the maze"
    if getattr(arena, "kind", "") == "y_maze":  # the arms are told apart
        return Y_ZONE_WORDS.get(zone, zone.replace("_", " "))
    if getattr(arena, "kind", "") == "zero_maze":
        return {"open": "open quarter", "closed": "closed quarter"}.get(zone_group(arena, zone), zone)
    if getattr(arena, "kind", "") == "water_maze":  # a quadrant; both adjacent ones read the same
        return {"target": "target quadrant", "adjacent": "adjacent quadrant",
                "opposite": "opposite quadrant"}.get(zone_group(arena, zone), zone.replace("_", " "))
    return ZONE_WORDS.get(zone_group(arena, zone), zone.replace("_", " "))


class ValidatePage(Page):
    def __init__(self, session: Session) -> None:
        super().__init__("Validate", "Check the tracking against your own eyes. Click the middle of the "
                                     "animal's body on each picture; it takes about two minutes.", scroll=False)
        self.session = session
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.key: str | None = None
        self._tracks = None  # the tracker's tracks of the video on show (a new run replaces them)
        self.decoder: FrameDecoder | None = None
        self.frames: list = []  # the CheckFrames of the video on show
        self.pos = 0  # which of them is on show during the check
        self.mode = "check"  # or "result"
        self.shown_frame: int | None = None  # the video frame whose picture is on show
        self._wanted: int | None = None
        self.selected: dict[str, Any] | None = None  # the row of the result table on show
        self.table_rows: list[dict[str, Any]] = []

        row = QHBoxLayout()
        row.setSpacing(16)
        left = QVBoxLayout()
        left.setSpacing(8)
        self.view = FrameView()
        self.view.overlays.append(self._draw_overlay)
        self.view.picked.connect(self.click)
        left.addWidget(self.view, 1)
        self.view_words = label("", "muted")
        left.addWidget(self.view_words)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Time", "Apart", "Your zone", "Tracked zone", "Tracking said"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setShowGrid(False)
        self.table.setMinimumHeight(150)
        self.table.setMaximumHeight(230)
        th = self.table.horizontalHeader()
        th.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        for c in range(5):
            th.setSectionResizeMode(c, QHeaderView.ResizeMode.Stretch if c == 4 else
                                    QHeaderView.ResizeMode.ResizeToContents)
        self.table.itemSelectionChanged.connect(self._row_selected)
        left.addWidget(self.table)
        row.addLayout(left, 1)

        side_inner = QWidget()
        side = QVBoxLayout(side_inner)
        side.setContentsMargins(0, 0, 6, 0)
        side.setSpacing(12)
        vids, vl = card(margins=14)
        vl.addWidget(label("Video", "sectionTitle"))
        self.chooser = VideoChooser()
        self.chooser.combo.currentIndexChanged.connect(lambda _: self._open())
        vl.addWidget(self.chooser)
        side.addWidget(vids)

        self.panels = QStackedWidget()
        self.panels.addWidget(self._check_panel())
        self.panels.addWidget(self._result_panel())
        side.addWidget(self.panels)
        side.addWidget(self._score_panel())
        side.addStretch(1)
        self.side_scroll = scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(side_inner)
        scroll.setFixedWidth(340)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        row.addWidget(scroll)
        self.body_layout.addLayout(row, 1)

        self.status = label("", "muted")
        self.bar.addWidget(self.status, 1)
        self.next_button = QPushButton("Continue")
        self.next_button.setObjectName("primary")
        self.bar.addWidget(self.next_button)
        session.changed.connect(self._session_changed)
        self._set_mode("check")

    def _check_panel(self) -> QWidget:
        box, cl = card(margins=14)
        cl.addWidget(label("Where is the animal?", "sectionTitle"))
        self.progress = label("", "", wrap=False)
        self.progress.setObjectName("bigNumber")
        cl.addWidget(self.progress)
        cl.addWidget(label("Click the middle of the animal's body, not the head or the tail. The tracking "
                           "is hidden on purpose, so that it cannot sway you.", "muted"))
        self.no_animal_button = QPushButton("No animal in view   (N)")
        self.no_animal_button.setToolTip("No animal can be seen on this picture (key N)")
        self.no_animal_button.clicked.connect(self.no_animal)
        self.cannot_tell_button = QPushButton("Can't tell   (S)")
        self.cannot_tell_button.setToolTip("You cannot judge this picture; it is left out (key S)")
        self.cannot_tell_button.clicked.connect(self.cannot_tell)
        self.back_button = QPushButton("Back   (Backspace)")
        self.back_button.setToolTip("Go back to the previous picture to change your answer (key Backspace)")
        self.back_button.clicked.connect(self.back)
        for b in (self.no_animal_button, self.cannot_tell_button, self.back_button):
            cl.addWidget(b)
        self.answer_words = label("", "muted")
        cl.addWidget(self.answer_words)
        return box

    def _score_panel(self) -> QWidget:
        box, sl = card(margins=14)
        sl.addWidget(label("Compare with your own scoring", "sectionTitle"))
        sl.addWidget(label("Optional. Score where the animal is by hand while the video plays, and see "
                           "how closely the software agrees with you.", "muted"))
        self.score_button = QPushButton("Score this video by hand")
        self.score_button.clicked.connect(self.score_by_hand)
        sl.addWidget(self.score_button)
        self.score_words = label("", "")
        self.score_words.setVisible(False)
        sl.addWidget(self.score_words)
        self.score_forget_button = QPushButton("Forget my scoring")
        self.score_forget_button.clicked.connect(lambda: self.set_score(None))
        self.score_forget_button.setVisible(False)
        sl.addWidget(self.score_forget_button)
        return box

    def score_by_hand(self) -> None:
        """Open the scoring window for the video on show; keep the scoring if the user finishes."""
        from PySide6.QtWidgets import QDialog

        from .score_by_hand import ScoreByHandDialog

        r = self._result()
        entry = self.session.video(self.key) if self.key else None
        if r is None or entry is None or r.analysis is None:
            return
        dialog = ScoreByHandDialog(entry.path, entry.index, tuple(r.analysis.result.window_s),
                                   scheme=self.session.scoring_scheme(), parent=self)
        if dialog.exec() == QDialog.DialogCode.Accepted and dialog.layer is not None:
            self.set_score(dialog.layer)
        self.setFocus()

    def set_score(self, layer) -> None:  # noqa: ANN001
        if self.key is not None:
            self.session.set_manual_score(self.key, layer)

    def _show_score(self) -> None:
        from vole.scoring import comparison_words, sequence_words

        r = self._result()
        c = r.score_comparison if r is not None else None
        self.score_words.setVisible(c is not None)
        self.score_forget_button.setVisible(r is not None and r.manual_score is not None)
        self.score_button.setText("Score this video again" if r is not None and r.manual_score is not None
                                  else "Score this video by hand")
        if c is not None:
            text = arm_letters(comparison_words(c, self.session.zone_words()))
            if r.sequence_comparison is not None:
                text += " " + group_sequences(sequence_words(r.sequence_comparison))
            self.score_words.setText(text)

    def _result_panel(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(12)
        box, rl = card(margins=14)
        rl.addWidget(label("How close the tracking was", "sectionTitle"))
        self.result_words = label("", "")
        rl.addWidget(self.result_words)
        self.calm = label("Nothing stood out on these frames.", "muted")
        rl.addWidget(self.calm)
        from vole.validation import LIMITS

        rl.addWidget(label(LIMITS, "muted"))
        lay.addWidget(box)
        self.warnings_box = QWidget()
        self.warnings_layout = QVBoxLayout(self.warnings_box)
        self.warnings_layout.setContentsMargins(0, 0, 0, 0)
        self.warnings_layout.setSpacing(8)
        lay.addWidget(self.warnings_box)
        again, al = card(margins=14)
        al.addWidget(label("Pick a row of the table to see that picture with both marks: your mark as a "
                           "white cross, the tracking's body centre and outline in blue-green.", "muted"))
        self.again_button = QPushButton("Check again")
        self.again_button.setToolTip("Throw away your answers for this video and start the check again")
        self.again_button.clicked.connect(self.check_again)
        self.next_video_button = QPushButton("Check the next video")
        self.next_video_button.clicked.connect(self.next_video)
        al.addWidget(self.again_button)
        al.addWidget(self.next_video_button)
        lay.addWidget(again)
        return w

    # ------------------------------------------------------------------ opening
    def refresh(self) -> None:
        self._fill_chooser()
        r = self._result()
        stale = (r is not None and r.validation is None and self.key is not None
                 and self.session.check_frames(self.key) != self.frames)  # the test's start was moved
        if self.chooser.key() != self.key or (r is not None and r.tracks is not self._tracks) or stale:
            self._open()
        self._show_score()
        self._update_bar()
        self.setFocus()

    def _fill_chooser(self) -> None:
        self.chooser.set_items([(v.key, v.name + ("  ✓" if r.validation is not None else ""))
                                for v, r in self.session.done_results()])

    def _session_changed(self, what: str) -> None:
        if what in ("validation", "results", "measures"):
            self._fill_chooser()
            self._update_bar()
        if what in ("manual", "measures", "results"):
            self._show_score()

    def _result(self) -> VideoResult | None:
        return self.session.results.get(self.key) if self.key else None

    def _open(self) -> None:
        key = self.chooser.key()
        entry = self.session.video(key) if key else None
        r = self.session.results.get(key) if key else None
        if entry is None or r is None or r.tracks is None or r.analysis is None:
            return
        self.key, self._tracks = key, r.tracks
        if self.decoder is not None:
            self.decoder.stop()
        self.decoder = FrameDecoder(entry.path, entry.index, self)
        self.decoder.frame_ready.connect(self._show_frame)
        self.decoder.start()
        self.shown_frame = self._wanted = None
        self.view.set_image(None)
        arena = self.session.arena()
        if arena is not None:
            pts = np.concatenate(list(arena.zones.values()))
            (x0, y0) = np.maximum(pts.min(axis=0) - VIEW_MARGIN_PX, 0)
            (x1, y1) = np.minimum(pts.max(axis=0) + VIEW_MARGIN_PX, (entry.index.width, entry.index.height))
            self.view.set_view(QRectF(x0, y0, x1 - x0, y1 - y0))
        self.frames = self.session.check_frames(key)
        if r.validation is not None:
            self.show_result()
        else:
            unanswered = [i for i, f in enumerate(self.frames) if f.frame not in r.answers]
            self.pos = unanswered[0] if unanswered else len(self.frames)
            if self.pos >= len(self.frames) and self.frames:
                self.finish()
            else:
                self._set_mode("check")
                self._show_check_frame()

    def _set_mode(self, mode: str) -> None:
        self.mode = mode
        self.panels.setCurrentIndex(0 if mode == "check" else 1)
        self.table.setVisible(mode == "result")
        self.view.set_picking(mode == "check")
        self.selected = None
        if mode == "check":
            self.view_words.setText("")

    def _request(self, frame: int) -> None:
        self._wanted = frame
        if self.decoder is not None:
            self.decoder.request(frame)
        self.view.update()

    def _show_frame(self, frame: int, image: QImage) -> None:
        if frame != self._wanted:
            return  # an older request
        self.shown_frame = frame
        self.view.set_image(image)

    def _update_bar(self) -> None:
        done = self.session.done_results()
        n, checked = len(done), self.session.checked_videos()
        self.status.setText(f"{checked} of {n} video{'s' if n != 1 else ''} checked")
        if n and checked == n:
            self.next_button.setText("Continue")
        elif checked == 0:
            self.next_button.setText("Continue without checking")
        else:
            self.next_button.setText("Continue without checking the rest")
        unchecked = [v for v, r in done if r.validation is None and v.key != self.key]
        self.next_video_button.setVisible(bool(unchecked))

    # ------------------------------------------------------------------ the check
    def current_frame(self):  # noqa: ANN201
        return self.frames[self.pos] if 0 <= self.pos < len(self.frames) else None

    def _show_check_frame(self) -> None:
        f = self.current_frame()
        if f is None:
            return
        self.progress.setText(f"Picture {self.pos + 1} of {len(self.frames)}")
        self.back_button.setEnabled(self.pos > 0)
        r = self._result()
        earlier = r.answers.get(f.frame) if r is not None else None
        if earlier is None:
            self.answer_words.setText("")
        else:
            from vole.validation import CANNOT_TELL, NO_ANIMAL

            said = {NO_ANIMAL: "no animal in view", CANNOT_TELL: "can't tell"}.get(earlier.verdict)
            self.answer_words.setText(f"Your earlier answer: {said}. Answer again to change it." if said else
                                      "Your earlier mark is the small cross. Click again to change it.")
        self._request(f.frame)

    def _answer(self, verdict: str, x: float | None = None, y: float | None = None) -> None:
        from vole.validation import Answer

        f = self.current_frame()
        if self.mode != "check" or f is None or self.key is None:
            return
        if self.shown_frame != f.frame:
            return  # the picture is not on screen yet: an answer now would be a guess
        self.session.set_answer(self.key, Answer(f.frame, f.reason, verdict, x, y))
        self.pos += 1
        if self.pos >= len(self.frames):
            self.finish()
        else:
            self._show_check_frame()

    def click(self, x: float, y: float) -> None:
        from vole.validation import POSITION

        self._answer(POSITION, x, y)

    def no_animal(self) -> None:
        from vole.validation import NO_ANIMAL

        self._answer(NO_ANIMAL)

    def cannot_tell(self) -> None:
        from vole.validation import CANNOT_TELL

        self._answer(CANNOT_TELL)

    def back(self) -> None:
        if self.mode != "check" or self.pos <= 0:
            return
        self.pos -= 1
        self._show_check_frame()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if self.mode == "check" and event.key() == Qt.Key.Key_N:
            self.no_animal()
        elif self.mode == "check" and event.key() == Qt.Key.Key_S:
            self.cannot_tell()
        elif self.mode == "check" and event.key() == Qt.Key.Key_Backspace:
            self.back()
        else:
            super().keyPressEvent(event)

    def finish(self) -> None:
        if self.key is None:
            return
        self.session.finish_check(self.key)
        self.show_result()

    def check_again(self) -> None:
        if self.key is None:
            return
        self.session.restart_check(self.key)
        self.frames = self.session.check_frames(self.key)
        self.pos = 0
        self._set_mode("check")
        self._show_check_frame()
        self.setFocus()

    def next_video(self) -> None:
        done = self.session.done_results()
        keys = [v.key for v, _ in done]
        start = keys.index(self.key) if self.key in keys else -1
        for k in keys[start + 1:] + keys[:start + 1]:
            if self.session.results[k].validation is None:
                self.chooser.combo.setCurrentIndex(self.chooser.combo.findData(k))
                self.setFocus()
                return

    # ------------------------------------------------------------------ the result
    def show_result(self) -> None:
        from vole.validation import words

        r = self._result()
        if r is None or r.validation is None:
            return
        self._set_mode("result")
        summary = r.validation
        self.result_words.setText(words(summary))
        while self.warnings_layout.count():
            item = self.warnings_layout.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        attention = summary.get("attention") or []
        for sentence in attention:
            self.warnings_layout.addWidget(label(sentence, "warning"))
        self.calm.setVisible(not attention)
        self._fill_table(summary)
        self._update_bar()
        if self.table.rowCount():
            self.table.selectRow(0)

    def _fill_table(self, summary: dict[str, Any]) -> None:
        from vole.validation import CANNOT_TELL, NO_ANIMAL

        arena = self.session.arena()
        scale = summary.get("px_per_cm")
        unit = "cm" if scale else "pixels"
        self.table.setHorizontalHeaderItem(1, QTableWidgetItem(f"Apart ({unit})"))
        rows = sorted(summary["frames"], key=lambda f: -(f["error_px"] if f["error_px"] is not None else -1.0))
        self.table_rows = rows
        self.table.setRowCount(len(rows))
        for i, f in enumerate(rows):
            if f["error_px"] is None:
                distance = ""
            else:
                distance = f"{f['error_px'] / scale:.2f}" if scale else f"{f['error_px']:.1f}"
            if f["verdict"] == NO_ANIMAL:
                yours = "no animal"
            elif f["verdict"] == CANNOT_TELL:
                yours = "can't tell"
            else:
                yours = zone_words(arena, f["zone_clicked"])
            tracked = zone_words(arena, f["zone_tracked"]) if f["tracked_x"] is not None else "no position"
            said = STATE_WORDS.get(f["state"] or "", "not found")
            t = f["time_s"]
            cells = [format_duration(t) if t is not None else "", distance, yours, tracked, said]
            for c, text in enumerate(cells):
                item = QTableWidgetItem(text)
                if c in (0, 1):
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.table.setItem(i, c, item)
        self.table.resizeRowsToContents()

    def _row_selected(self) -> None:
        rows = {i.row() for i in self.table.selectedIndexes()}
        if self.mode != "result" or not rows:
            return
        f = self.table_rows[min(rows)]
        self.selected = f
        bits = []
        if f["error_px"] is not None:
            scale = self._result().validation.get("px_per_cm") if self._result() else None
            bits.append(f"{f['error_px'] / scale:.2f} cm apart" if scale else f"{f['error_px']:.1f} pixels apart")
        t = f["time_s"]
        when = f"At {format_duration(t)}" if t is not None else "This picture"
        self.view_words.setText(f"{when}: your mark and the tracking are {bits[0]}." if bits else
                                f"{when}: {self._no_distance_words(f)}")
        self._request(int(f["frame"]))

    @staticmethod
    def _no_distance_words(f: dict[str, Any]) -> str:
        from vole.validation import CANNOT_TELL, NO_ANIMAL

        if f["verdict"] == NO_ANIMAL:
            return ("you saw no animal; the tracking found one." if f["tracked_x"] is not None else
                    "you saw no animal, and the tracking found none.")
        if f["verdict"] == CANNOT_TELL:
            return "you could not tell; this picture is left out."
        return "you marked the animal; the tracking did not find it."

    # ------------------------------------------------------------------ drawing
    def _draw_overlay(self, p: QPainter, s: float) -> None:
        r = self._result()
        if r is None or self.shown_frame is None or self.shown_frame != self._wanted:
            return
        if self.mode == "check":
            f = self.current_frame()
            a = r.answers.get(f.frame) if f is not None else None
            if a is not None and a.x is not None and a.frame == self.shown_frame:
                draw_cross(p, s, a.x, a.y, size=5.0)  # the earlier answer, to be redone
            return
        f = self.selected
        if f is None or int(f["frame"]) != self.shown_frame:
            return
        arena = self.session.arena()
        if arena is not None:
            draw_arena(p, arena, s, fill_alpha=0)
        tr = r.tracks
        row = int(np.searchsorted(tr.frame, self.shown_frame))
        if row < tr.n_frames and tr.frame[row] == self.shown_frame and tr.found(0)[row]:
            draw_animal(p, s, tr.outlines.get(row, 0), tr.point("body_centre")[row], tr.point("nose")[row])
        if f["x"] is not None:
            draw_cross(p, s, f["x"], f["y"])

    def shutdown(self) -> None:
        if self.decoder is not None:
            self.decoder.stop()
        self.decoder = None
        self.key = self._tracks = None
