"""Animals sharing an arena (the social test): the Contacts card of the Review step, the animals drawn
on a frame in their own colours, the picture of every animal's path, and the Validate step's message
(the two-minute check by hand follows one animal)."""

from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QKeyEvent, QPainter, QPen
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from . import theme
from .assays import CONTACT_ANSWERS, CONTACT_DECIDED, CONTACT_LISTED, SOCIAL_VALIDATE
from .session import Session, format_duration
from .widgets import Legend, Page, card, label, polygon

CONTACT_LIST_HEIGHT = 170
KINDS = {"merged": "shared one shape", "hidden": "one went out of sight beside another",
         "close": "passed close", "lost": "out of sight together"}


def decision_words(contact: dict) -> str:
    """What the software decided about the names after a contact, in plain words."""
    if contact["listed"]:
        return CONTACT_LISTED
    return CONTACT_DECIDED.get(contact.get("decided_by", ""), "names kept")


def contact_line(contact: dict) -> str:
    """One contact in the list: when, who, what the software decided, and the answer if any."""
    names = contact["names"]
    who = " and ".join([", ".join(names[:-1]), names[-1]]) if len(names) > 2 else " and ".join(names)
    text = (f"{format_duration(contact['start_s'])} to {format_duration(contact['stop_s'])}: {who}\n"
            f"{decision_words(contact)}")
    if contact["answer"]:
        text += f"; {CONTACT_ANSWERS[contact['answer']]}"
    return text


def counts_words(contacts: list[dict]) -> str:
    """How many contacts may have exchanged the names, and how many of those are still to check."""
    listed = [c for c in contacts if c["listed"]]
    left = sum(1 for c in listed if not c["answer"])
    total = f"{len(contacts)} contact{'s' if len(contacts) != 1 else ''} in all"
    if not contacts:
        return "The animals never came into contact, so their names cannot have been exchanged."
    if not listed:
        return f"No contact left the names in doubt ({total})."
    n = len(listed)
    return (f"{n} contact{'s' if n != 1 else ''} after which the names may have been exchanged; "
            f"{left} still to check ({total}).")


def draw_animals(p: QPainter, scale: float, tracks, frame: int,  # noqa: ANN001 - vole.tracks.Tracks
                 point_names: list[str] | None = None, outlines: bool = True) -> None:
    """Every animal on a video frame: its outline, body centre and nose in its own colour, and its name on a
    dark label placed away from the other animals (drawn last, so no outline covers a name).

    ``point_names``: a pose model's (or imported) points to draw for every animal, each filled in the point's
    own colour (as in the key under the picture) and ringed in the animal's colour, joined to its body centre
    by a thin line so that the points of animals close together are not mixed up.

    ``outlines`` False (Review's "Outline and centre" unticked): no outline, centre, nose or name is drawn, so
    the animals are seen as they are (pose points still drawn when asked for)."""
    row = int(np.searchsorted(tracks.frame, frame))
    if row >= tracks.n_frames or tracks.frame[row] != frame:
        return
    centres = {}
    for i in range(tracks.n_individuals):
        if not tracks.found(i)[row]:
            continue
        colour = QColor(theme.animal_colour(i))
        if point_names:
            _draw_pose_points(p, scale, tracks, row, i, point_names, colour)
        if not outlines:
            continue
        outline = tracks.outlines.get(row, i)
        if outline is not None and len(outline) >= 3:
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor(0, 0, 0, 160), 4.0 / scale))
            p.drawPolygon(polygon(outline))
            p.setPen(QPen(colour, 2.2 / scale))
            p.drawPolygon(polygon(outline))
        centre = tracks.point("body_centre", i)[row]
        if not np.all(np.isfinite(centre)):
            continue
        centres[i] = np.asarray(centre, float)
        p.setPen(QPen(QColor("#FFFFFF"), 1.5 / scale))
        p.setBrush(colour)
        p.drawEllipse(QPointF(float(centre[0]), float(centre[1])), 5.0 / scale, 5.0 / scale)
        nose = tracks.point("nose", i)[row] if "nose" in tracks.keypoints else None
        if nose is not None and np.all(np.isfinite(nose)):
            p.setPen(QPen(colour, 1.8 / scale))
            p.setBrush(QColor("#FFFFFF"))
            p.drawEllipse(QPointF(float(nose[0]), float(nose[1])), 3.5 / scale, 3.5 / scale)
    font = QFont()
    font.setPixelSize(max(1, round(12.0 / scale)))
    font.setBold(True)
    p.setFont(font)
    metrics = QFontMetricsF(font)
    pad = 3.0 / scale
    for i, centre in centres.items():
        others = [c for k, c in centres.items() if k != i]
        away = centre - np.mean(others, axis=0) if others else np.array([1.0, -1.0])
        norm = float(np.hypot(*away))
        away = away / norm if norm > 1e-6 else np.array([1.0, -1.0]) / np.sqrt(2)
        name = str(tracks.individuals[i])
        w, h = metrics.horizontalAdvance(name) + 2 * pad, metrics.height() + pad
        ax, ay = centre + away * (16.0 / scale)
        x = ax if away[0] >= 0 else ax - w
        y = ay - h if away[1] < 0 else ay
        box = QRectF(x, y, w, h)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(20, 22, 26, 210))
        p.drawRoundedRect(box, 3.0 / scale, 3.0 / scale)
        p.setPen(QColor(theme.animal_colour(i)))
        p.drawText(box, int(Qt.AlignmentFlag.AlignCenter), name)


def _draw_pose_points(p: QPainter, scale: float, tracks, row: int, i: int, names: list[str],  # noqa: ANN001
                      colour: QColor) -> None:
    from .widgets import point_colour

    centre = tracks.point("body_centre", i)[row] if "body_centre" in tracks.keypoints else None
    have_centre = centre is not None and bool(np.all(np.isfinite(centre)))
    line = QColor(colour)
    line.setAlpha(170)
    for name in names:
        if name not in tracks.keypoints:
            continue
        pt = tracks.point(name, i)[row]
        if not np.all(np.isfinite(pt)):
            continue
        if have_centre:
            p.setPen(QPen(line, 1.2 / scale))
            p.drawLine(QPointF(float(centre[0]), float(centre[1])), QPointF(float(pt[0]), float(pt[1])))
        p.setPen(QPen(colour, 2.0 / scale))
        p.setBrush(QColor(point_colour(name, names)))
        r = 4.0 / scale
        p.drawEllipse(QPointF(float(pt[0]), float(pt[1])), r, r)


def worst_state(state: np.ndarray) -> np.ndarray:
    """One state per frame for several animals: the worst of them (not found before doubtful before good),
    for the timeline of the Review step."""
    from .widgets import _SEVERITY

    state = np.asarray(state, np.uint8)
    if state.ndim == 1:
        return state
    lut = np.zeros(256, int)
    for k, v in _SEVERITY.items():
        lut[k] = v
    pick = np.argmax(lut[state], axis=1)
    return state[np.arange(len(state)), pick]


def animal_legend(names: list[str]) -> Legend:
    return Legend([(theme.animal_colour(i), n) for i, n in enumerate(names)])


def social_paths_picture(frame: np.ndarray, arena, tracks, window_s) -> np.ndarray:  # noqa: ANN001
    """A frame (BGR) with every animal's body-centre path over the analysis window in its own colour."""
    img = frame.copy()
    for poly in arena.zones.values():
        cv2.polylines(img, [np.round(poly).astype(np.int32)], True, (200, 200, 200), 1, cv2.LINE_AA)
    inside = (tracks.time_s >= window_s[0]) & (tracks.time_s < window_s[1])
    for i in range(tracks.n_individuals):
        xy = tracks.point("body_centre", i)
        ok = inside & np.isfinite(xy).all(axis=1)
        h = theme.animal_colour(i).lstrip("#")
        bgr = (int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16))
        # break the line where the animal was not seen, so no jump is drawn across a gap
        edges = np.flatnonzero(np.diff(np.concatenate([[0], ok.astype(np.int8), [0]])))
        for a, b in zip(edges[::2], edges[1::2], strict=True):
            pts = np.round(xy[a:b]).astype(np.int32)
            if len(pts) >= 2:
                cv2.polylines(img, [pts], False, bgr, 2, cv2.LINE_AA)
    return img


class ContactList(QListWidget):
    """The list of contacts. R and X go to the page (answer the contact), not to the list's search by letter."""

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() in (Qt.Key.Key_R, Qt.Key.Key_X) and not event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier:
            event.ignore()
            return
        super().keyPressEvent(event)


class ContactsCard(QFrame):
    """The Review step's card for animals sharing an arena: the contacts after which the software may have
    given the animals each other's names, and the two answers to each (names right, or exchange two names)."""

    go_to = Signal(int)  # a video frame: the end of the contact chosen ("Go to the end")
    span = Signal(object)  # (start_s, stop_s) of the contact chosen, or None
    play_span = Signal(float, float)  # play the contact chosen: from a second before it to just after it
    said = Signal(str)  # a line for the status bar

    def __init__(self, session: Session) -> None:
        super().__init__()
        self.session = session
        self.key: str | None = None
        self.setObjectName("card")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 14, 14, 14)
        lay.setSpacing(8)
        lay.addWidget(label("Contacts", "sectionTitle"))
        self.counts = label("", "")
        lay.addWidget(self.counts)
        self.legend_box = QVBoxLayout()
        self.legend_box.setContentsMargins(0, 0, 0, 0)
        lay.addLayout(self.legend_box)
        self._legend_for: list[str] | None = None
        self.show_all = QCheckBox("Show every contact")
        self.show_all.setToolTip("Also list the contacts after which the software was sure of the names")
        self.show_all.toggled.connect(lambda _: self.rebuild(self.selected_index()))
        lay.addWidget(self.show_all)
        self.list = ContactList()
        self.list.setWordWrap(True)
        self.list.setFixedHeight(CONTACT_LIST_HEIGHT)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list.currentRowChanged.connect(self._chosen)
        lay.addWidget(self.list)
        self.empty_line = label("", "muted")
        lay.addWidget(self.empty_line)
        self.help = label("Choose a contact: the video plays it from a second before and stops just after it, "
                          "where the names are judged. Step around it with ◀ ▶, then say whether each animal "
                          "still carries its own name.", "muted")
        lay.addWidget(self.help)
        ends = QHBoxLayout()
        ends.setContentsMargins(0, 0, 0, 0)
        self.again_button = QPushButton("Play it again")
        self.again_button.clicked.connect(self._replay)
        self.end_button = QPushButton("Go to the end")
        self.end_button.setToolTip("The first moment after the contact: the answer applies from here")
        self.end_button.clicked.connect(self._go_to_end)
        ends.addWidget(self.again_button)
        ends.addWidget(self.end_button)
        ends.addStretch(1)
        lay.addLayout(ends)
        # three or four animals in a contact: which two to exchange
        self.pair_box = QWidget()
        pl = QHBoxLayout(self.pair_box)
        pl.setContentsMargins(0, 0, 0, 0)
        pl.setSpacing(6)
        pl.addWidget(label("Exchange", "", wrap=False))
        self.pair_a = QComboBox()
        self.pair_b = QComboBox()
        pl.addWidget(self.pair_a, 1)
        pl.addWidget(label("with", "", wrap=False))
        pl.addWidget(self.pair_b, 1)
        lay.addWidget(self.pair_box)
        self.pair_words = label("More than two animals took part: choose the two that carry each other's names.",
                                "muted")
        lay.addWidget(self.pair_words)
        buttons = QHBoxLayout()
        buttons.setSpacing(6)
        self.right_button = QPushButton("Names right (R)")
        self.right_button.setToolTip("Every animal still carries its own name after this contact (key R)")
        self.right_button.clicked.connect(lambda: self.answer("right"))
        self.exchange_button = QPushButton("Exchange names (X)")
        self.exchange_button.setToolTip("Two animals carry each other's names from the end of this contact on; "
                                        "exchange them back (key X)")
        self.exchange_button.clicked.connect(lambda: self.answer("exchanged"))
        buttons.addWidget(self.right_button)
        buttons.addWidget(self.exchange_button)
        lay.addLayout(buttons)
        self._shown: list[int] = []  # the contact (index in Session.contacts) of each row
        self._contacts: list[dict] = []
        self._update_controls()

    # ------------------------------------------------------------------ showing
    def set_video(self, key: str | None) -> None:
        self.key = key
        self.rebuild(None)
        first = next((i for i, c in enumerate(self._contacts) if c["listed"] and not c["answer"]), None)
        if first is not None:
            self.select(first)

    def selected_index(self) -> int | None:
        row = self.list.currentRow()
        return self._shown[row] if 0 <= row < len(self._shown) else None

    def rebuild(self, keep: int | None = None) -> None:
        """Fill the list again from the session; keep the contact ``keep`` chosen if it is still listed."""
        self._contacts = self.session.contacts(self.key) if self.key else []
        names = self.session.results[self.key].analysis.tracks.individuals if self._has_result() else []
        if names != self._legend_for:
            while self.legend_box.count():
                w = self.legend_box.takeAt(0).widget()
                if w is not None:
                    w.deleteLater()
            if names:
                self.legend_box.addWidget(animal_legend(list(names)))
            self._legend_for = list(names)
        self.counts.setText(counts_words(self._contacts))
        every = self.show_all.isChecked()
        self._shown = [i for i, c in enumerate(self._contacts) if every or c["listed"]]
        self.list.blockSignals(True)
        self.list.clear()
        t = theme.current()
        for i in self._shown:
            c = self._contacts[i]
            item = QListWidgetItem(contact_line(c))
            item.setData(Qt.ItemDataRole.UserRole, i)
            if c["listed"] and not c["answer"]:
                f = item.font()
                f.setBold(True)
                item.setFont(f)
            elif not c["listed"]:
                item.setForeground(QColor(t.muted))
            self.list.addItem(item)
        row = self._shown.index(keep) if keep in self._shown else -1
        self.list.setCurrentRow(row)
        self.list.blockSignals(False)
        listed = any(c["listed"] for c in self._contacts)
        self.empty_line.setVisible(not self._shown)
        self.empty_line.setText("No contact to check. Tick “Show every contact” to see them all."
                                if self._contacts and not listed else "No contacts in this video.")
        self.list.setVisible(bool(self._shown))
        self._fit_list()
        self._update_controls()

    def _fit_list(self) -> None:
        """The list as tall as its rows (the list scrolls beyond a few)."""
        rows = sum(self.list.sizeHintForRow(k) for k in range(min(self.list.count(), 4)))
        self.list.setFixedHeight(min(max(rows + 2 * self.list.frameWidth() + 4, 48), CONTACT_LIST_HEIGHT))

    def _has_result(self) -> bool:
        r = self.session.results.get(self.key) if self.key else None
        return r is not None and r.analysis is not None

    def select(self, index: int) -> None:
        """Choose contact ``index`` (of Session.contacts) and show the video just after it."""
        if index not in self._shown:
            self.show_all.setChecked(True)  # a contact the software was sure of: show them all
        if index in self._shown:
            self.list.setCurrentRow(self._shown.index(index))  # comes to _chosen

    def _chosen(self, _row: int) -> None:
        i = self.selected_index()
        self._update_controls()
        if i is None:
            self.span.emit(None)
            return
        c = self._contacts[i]
        self.span.emit((c["start_s"], c["stop_s"]))
        self.play_span.emit(float(c["start_s"]), float(c["stop_s"]))

    def _replay(self) -> None:
        i = self.selected_index()
        if i is not None:
            c = self._contacts[i]
            self.play_span.emit(float(c["start_s"]), float(c["stop_s"]))

    def _go_to_end(self) -> None:
        i = self.selected_index()
        if i is not None:
            self.go_to.emit(int(self._contacts[i]["frame"]))

    def _update_controls(self) -> None:
        i = self.selected_index()
        c = self._contacts[i] if i is not None else None
        for b in (self.right_button, self.exchange_button, self.again_button, self.end_button):
            b.setEnabled(c is not None)
        several = c is not None and len(c["names"]) > 2
        self.pair_box.setVisible(several)
        self.pair_words.setVisible(several)
        if several:
            for combo, default in ((self.pair_a, 0), (self.pair_b, 1)):
                if [combo.itemText(k) for k in range(combo.count())] != c["names"]:
                    combo.clear()
                    combo.addItems(c["names"])
                    combo.setCurrentIndex(default)

    # ------------------------------------------------------------------ answering
    def pair(self) -> tuple[str, str] | None:
        """The two animals to exchange in a contact of three or four (None for a contact of two)."""
        i = self.selected_index()
        if i is None or len(self._contacts[i]["names"]) <= 2:
            return None
        return self.pair_a.currentText(), self.pair_b.currentText()

    def answer(self, kind: str) -> bool:
        """Answer the chosen contact ("right" or "exchanged"), then go to the next one still to check."""
        i = self.selected_index()
        if self.key is None or i is None:
            return False
        c = self._contacts[i]
        pair = self.pair()
        if pair is not None and pair[0] == pair[1]:
            self.said.emit("Choose two different animals to exchange.")
            return False
        try:
            self.session.answer_contact(self.key, i, kind, pair)
        except (ValueError, IndexError) as e:
            self.said.emit(str(e)[:1].upper() + str(e)[1:] + ".")
            return False
        when = format_duration(c["stop_s"])
        if kind == "right":
            self.said.emit(f"Names after the contact at {when} marked as right.")
        else:
            a, b = pair if pair is not None else c["names"][:2]
            self.said.emit(f"{a} and {b} exchanged from the end of the contact at {when}. Undo takes it back.")
        self.rebuild(i)
        nxt = self.next_to_check(i)
        if nxt is None:
            self.said.emit("Every listed contact of this video has been checked.")
        else:
            self.select(nxt)
        return True

    def next_to_check(self, after: int) -> int | None:
        """The next listed contact nobody has answered, after ``after`` (then from the start)."""
        todo = [k for k, c in enumerate(self._contacts) if c["listed"] and not c["answer"]]
        later = [k for k in todo if k > after]
        return later[0] if later else (todo[0] if todo else None)


class SocialValidatePage(Page):
    """Validate for animals sharing an arena: the two-minute check by hand follows one animal, so a
    plain message instead, and the contacts still to check."""

    def __init__(self, session: Session) -> None:
        super().__init__("Validate", "Check the tracking against your own eyes.")
        self.session = session
        box, bl = card()
        bl.addWidget(label("Several animals in the arena", "sectionTitle"))
        bl.addWidget(label(SOCIAL_VALIDATE, ""))
        self.left_words = label("", "warning")
        bl.addWidget(self.left_words)
        self.body_layout.addWidget(box)
        self.body_layout.addStretch(1)
        self.status = label("", "muted")
        self.bar.addWidget(self.status, 1)
        self.next_button = QPushButton("Continue")
        self.next_button.setObjectName("primary")
        self.bar.addWidget(self.next_button)
        session.changed.connect(lambda _: self.refresh() if self.isVisible() else None)

    def refresh(self) -> None:
        lines = []
        for v, _ in self.session.done_results():
            n = self.session.contacts_to_check(v.key)
            if n:
                lines.append(f"{v.name}: {n} contact{'s' if n != 1 else ''} still to check on the Review step.")
        self.left_words.setText("\n".join(lines))
        self.left_words.setVisible(bool(lines))
        self.status.setText("Every listed contact has been checked." if not lines else
                            "The measures of each animal are only as right as its name.")


__all__ = ["ContactsCard", "SocialValidatePage", "draw_animals", "social_paths_picture", "worst_state"]
