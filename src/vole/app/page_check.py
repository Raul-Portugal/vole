"""Step 4: check that the animal is found, on a few frames of the user's video."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QButtonGroup,
    QDoubleSpinBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .page_arena import VideoChooser
from .session import Session, format_duration
from .threads import run_in_thread, to_qimage
from .widgets import Page, card, label

N_CHECK_FRAMES = 8
N_CHECK_FRAMES_COMPARTMENTS = 6
THUMB_WIDTH = 300
THUMB_HEIGHT = 175
COMPARTMENT_THUMB_WIDTH = 280  # tail suspension: wider pictures, two to a row
COMPARTMENT_THUMB_HEIGHT = 230


@dataclass
class CheckedFrame:
    frame: int
    time_s: float
    found: bool
    foreign_object: bool
    image: QImage
    n_compartments: int = 0  # tail suspension: how many compartments, and which had no mouse
    empty: tuple[int, ...] = ()  # (1-based)
    seen_length_cm: float | None = None  # how long the most animal-like region looks (see length_words)

    @property
    def words(self) -> str:
        when = format_duration(self.time_s)
        if self.n_compartments:
            if not self.empty:
                return (f"{when}: mouse found in the compartment" if self.n_compartments == 1 else
                        f"{when}: mice found in all {self.n_compartments}")
            nums = ", ".join(str(k) for k in self.empty)
            return f"{when}: no mouse found in compartment{'s' if len(self.empty) > 1 else ''} {nums}"
        if self.foreign_object and not self.found:
            return f"{when}: a hand or other large object is in view; animal not found"
        if self.foreign_object:
            return f"{when}: animal found, but a hand or other large object is in view"
        return f"{when}: animal found" if self.found else f"{when}: animal not found"


def check_frames(n_frames: int, count: int = N_CHECK_FRAMES) -> list[int]:
    """Frames spread evenly across the video, away from the very start and end."""
    return sorted({int(round(f)) for f in np.linspace(0.06, 0.94, count) * (n_frames - 1)})


def thumbnail(frame_bgr: np.ndarray, arena, preview) -> np.ndarray:  # noqa: ANN001
    """One checked frame, cropped to the maze, with what the tracker found drawn on it (RGB)."""
    from vole.plots import draw_zones

    img = draw_zones(frame_bgr.copy(), arena, fill_alpha=0.0, thickness=1)
    if preview.outline is not None and len(preview.outline) >= 3:
        cv2.polylines(img, [np.round(preview.outline).astype(np.int32)], True, (216, 208, 57), 2, cv2.LINE_AA)
    for point, colour in ((preview.centre, (216, 208, 57)), (preview.nose, (109, 77, 255))):
        if point is not None and np.all(np.isfinite(point)):
            c = tuple(int(round(v)) for v in point)
            cv2.circle(img, c, 6, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(img, c, 4, colour, -1, cv2.LINE_AA)
    pts = np.concatenate(list(arena.zones.values()))
    h, w = img.shape[:2]
    x0, y0 = np.floor(pts.min(axis=0)).astype(int) - 12
    x1, y1 = np.ceil(pts.max(axis=0)).astype(int) + 12
    crop = img[max(y0, 0):min(y1, h), max(x0, 0):min(x1, w)]
    scale = THUMB_WIDTH / crop.shape[1]
    small = cv2.resize(crop, (THUMB_WIDTH, max(int(crop.shape[0] * scale), 1)), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2RGB)


def thumbnail_compartments(frame_bgr: np.ndarray, arena, outlines: list) -> np.ndarray:  # noqa: ANN001
    """One checked frame of a tail-suspension video, cropped to the compartments: each mouse's
    outline, and the words "no mouse" in a compartment without one (RGB)."""
    img = frame_bgr.copy()
    for poly in arena.zones.values():
        cv2.polylines(img, [np.round(poly).astype(np.int32)], True, (0, 159, 230), 1, cv2.LINE_AA)
    for outline in outlines:
        if outline is not None and len(outline) >= 3:
            cv2.polylines(img, [np.round(outline).astype(np.int32)], True, (216, 208, 57), 2, cv2.LINE_AA)
    pts = np.concatenate(list(arena.zones.values()))
    h, w = img.shape[:2]
    x0, y0 = np.floor(pts.min(axis=0)).astype(int) - 12
    x1, y1 = np.ceil(pts.max(axis=0)).astype(int) + 12
    x0, y0 = max(x0, 0), max(y0, 0)
    crop = img[y0:min(y1, h), x0:min(x1, w)]
    scale = THUMB_WIDTH / crop.shape[1]
    small = cv2.resize(crop, (THUMB_WIDTH, max(int(crop.shape[0] * scale), 1)), interpolation=cv2.INTER_AREA)
    for poly, outline in zip(arena.zones.values(), outlines, strict=True):
        if outline is None:
            cx = (poly[:, 0].mean() - x0) * scale
            cy = (poly[:, 1].mean() - y0) * scale
            text = "no mouse"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
            org = (int(cx - tw / 2), int(cy + th / 2))
            cv2.putText(small, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(small, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2RGB)


def run_check_compartments(path: Path, arena, polarity: str) -> list[CheckedFrame]:  # noqa: ANN001
    """Find the mice on a few frames of a tail-suspension video and draw the pictures (runs off
    the window's thread)."""
    from vole.tracking.compartments import CompartmentParams, preview
    from vole.video import VideoReader, build_index

    index = build_index(path)
    frames = check_frames(index.n_frames, N_CHECK_FRAMES_COMPARTMENTS)
    previews = preview(path, arena, frames, CompartmentParams(polarity=polarity))
    out = []
    with VideoReader(path, index=index) as reader:
        for p in previews:
            rgb = thumbnail_compartments(reader.read(p.frame, "bgr"), arena, p.outlines)
            empty = tuple(k + 1 for k, o in enumerate(p.outlines) if o is None)
            out.append(CheckedFrame(p.frame, p.time_s, not empty, False, to_qimage(rgb),
                                    n_compartments=len(p.outlines), empty=empty))
    return out


def run_check(path: Path, arena, polarity: str, animal_length_cm: float) -> list[CheckedFrame]:  # noqa: ANN001
    """Find the animal on a few frames and draw the pictures (runs off the window's thread)."""
    from vole.pipeline import preview
    from vole.video import VideoReader, build_index

    index = build_index(path)
    frames = check_frames(index.n_frames)
    previews = preview(path, arena, frames, polarity=polarity, animal_length_cm=animal_length_cm)
    out = []
    with VideoReader(path, index=index) as reader:
        for p in previews:
            rgb = thumbnail(reader.read(p.frame, "bgr"), arena, p)
            out.append(CheckedFrame(p.frame, p.time_s, p.found, p.foreign_object, to_qimage(rgb),
                                    seen_length_cm=p.seen_length_cm))
    return out


def length_words(checked: list[CheckedFrame], length_cm: float | None) -> str:
    """A sentence when the animal looks much shorter or longer than the length set, else ''."""
    from vole.tracking.classical.tracker import length_mismatch

    if not length_cm:
        return ""
    seen = length_mismatch(checked, length_cm)  # type: ignore[arg-type]  # has seen_length_cm
    if seen is None:
        return ""
    return (f"The animal looks about {seen:.0f} cm long on these frames (nose to tail base), but the animal "
            f"length is set to {length_cm:g} cm. The software only accepts an animal of roughly the size it "
            f"expects, so set the length to about {seen:.0f} cm and check again. If the animal really is "
            f"{length_cm:g} cm long, check the real size given in the Arena step instead.")


def summary_words_compartments(checked: list[CheckedFrame], placed: str = "hung") -> str:
    total = sum(c.n_compartments for c in checked)
    found = total - sum(len(c.empty) for c in checked)
    text = f"A mouse found in {found} of {total} compartments, over {len(checked)} frames."
    if found == total:
        return text + " The settings look right."
    return text + (f" Compartments can be empty before a mouse is {placed}, and a hand is not a mouse; look at "
                   "the pictures. If a mouse that is there is missed, try the other colour choice, or "
                   "check that the compartments hold the mice in the Arena step.")


def summary_words(checked: list[CheckedFrame], placed: str = "hung", length_cm: float | None = None) -> str:
    if checked and checked[0].n_compartments:
        return summary_words_compartments(checked, placed)
    found = sum(c.found for c in checked)
    text = f"Animal found in {found} of {len(checked)} frames."
    wrong_length = length_words(checked, length_cm)
    if wrong_length:
        return text + " " + wrong_length
    foreign = sum(c.foreign_object for c in checked)
    if foreign:
        text += f" A hand or other large object was in view on {foreign}."
    if found == len(checked):
        text += " The settings look right."
    elif found >= len(checked) - 1:
        text += " Frames from before the animal is placed in the apparatus can be empty; look at the picture."
    else:
        text += (" Check the outline on the pictures. If the animal is missed, try the other "
                 "colour choice, or check the maze fit in the Arena step.")
    return text


class CheckPage(Page):
    def __init__(self, session: Session) -> None:
        super().__init__("Check tracking", "Tell the software what the animal looks like, then check that it "
                                           "finds the animal on a few frames of your video.", scroll=False)
        self.session = session
        self.checked: list[CheckedFrame] = []
        self.running = False

        top = QHBoxLayout()
        top.setSpacing(16)
        left = QVBoxLayout()
        left.setSpacing(14)
        find, fl = card()
        fl.addWidget(label("Find the animal", "sectionTitle"))
        self.dark = QRadioButton("The animal is darker than the floor")
        self.light = QRadioButton("The animal is lighter than the floor")
        # several animals only: a black and a white mouse together (resident-intruder tests)
        self.both = QRadioButton("Some mice are darker and some lighter than the floor")
        group = QButtonGroup(self)
        for b in (self.dark, self.light, self.both):
            group.addButton(b)
            fl.addWidget(b)
        self.dark.setChecked(True)
        self.advanced = QToolButton()
        self.advanced.setText("Advanced")
        self.advanced.setCheckable(True)
        self.advanced.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.advanced.setArrowType(Qt.ArrowType.RightArrow)
        self.advanced.setStyleSheet("QToolButton { border: none; padding: 2px 0; }")
        fl.addWidget(self.advanced)
        self.advanced_box = QWidget()
        al = QGridLayout(self.advanced_box)
        al.setContentsMargins(18, 0, 0, 0)
        al.addWidget(QLabel("Animal length"), 0, 0)
        self.length = QDoubleSpinBox()
        self.length.setRange(2.0, 40.0)
        self.length.setDecimals(1)
        self.length.setSuffix(" cm")
        self.length.setValue(session.animal_length_cm)
        al.addWidget(self.length, 0, 1)
        al.setColumnStretch(2, 1)
        al.addWidget(label("9 cm: adult mouse, nose to base of tail. About 20 cm for an adult rat.", "muted"),
                     1, 0, 1, 3)
        self.advanced_box.setVisible(False)
        fl.addWidget(self.advanced_box)
        self.advanced.toggled.connect(self._toggle_advanced)
        left.addWidget(find)

        run, rl = card()
        rl.addWidget(label("Check", "sectionTitle"))
        self.chooser = VideoChooser()
        rl.addWidget(self.chooser)
        br = QHBoxLayout()
        self.check_button = QPushButton("Check")
        self.check_button.setObjectName("primary")
        self.check_button.clicked.connect(self.start_check)
        br.addWidget(self.check_button)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setToolTip("Stop waiting for this check, to change the settings or the video")
        self.cancel_button.clicked.connect(self.cancel_check)
        self.cancel_button.setVisible(False)
        br.addWidget(self.cancel_button)
        self.busy = QProgressBar()
        self.busy.setRange(0, 0)
        self.busy.setVisible(False)
        br.addWidget(self.busy, 1)
        rl.addLayout(br)
        self.summary = label("Looks at 8 frames spread across the video. Takes a few seconds.", "muted")
        rl.addWidget(self.summary)
        left.addWidget(run)
        left.addStretch(1)
        left.setContentsMargins(0, 0, 0, 0)
        left_holder = QWidget()
        left_holder.setLayout(left)
        left_holder.setFixedWidth(330)
        top.addWidget(left_holder)

        self.results_card, res = card()
        res.addWidget(label("What the software found", "sectionTitle"))
        self.res_words = label("", "muted")
        res.addWidget(self.res_words)
        self.social_words = label("", "warning")  # animals sharing the arena: the preview shows one
        self.social_words.setVisible(False)
        res.addWidget(self.social_words)
        self.placeholder = label("Press Check to see what the software finds on 8 frames spread across "
                                 "your video.", "muted")
        res.addWidget(self.placeholder)
        self.grid = QGridLayout()
        self.grid.setHorizontalSpacing(12)
        self.grid.setVerticalSpacing(12)
        self.grid_holder = QWidget()
        self.grid_holder.setStyleSheet("background: transparent;")
        gh = QVBoxLayout(self.grid_holder)
        gh.setContentsMargins(0, 0, 0, 0)
        gh.addLayout(self.grid)
        gh.addStretch(1)
        self.grid_scroll = QScrollArea()
        self.grid_scroll.setWidgetResizable(True)
        self.grid_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self.grid_scroll.setStyleSheet("QScrollArea { background: transparent; }")
        self.grid_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.grid_scroll.setWidget(self.grid_holder)
        res.addWidget(self.grid_scroll, 1)
        top.addWidget(self.results_card, 1)
        self.body_layout.addLayout(top, 1)

        self.status = label("", "muted")
        self.bar.addWidget(self.status, 1)
        self.next_button = QPushButton("Continue")
        self.next_button.setObjectName("primary")
        self.bar.addWidget(self.next_button)

        group.buttonToggled.connect(lambda *_: self._settings_changed())
        self.length.valueChanged.connect(lambda _: self._settings_changed())
        session.changed.connect(self._session_changed)

    def _toggle_advanced(self, on: bool) -> None:
        self.advanced_box.setVisible(on)
        self.advanced.setArrowType(Qt.ArrowType.DownArrow if on else Qt.ArrowType.RightArrow)

    def _settings_changed(self) -> None:
        polarity = "both" if self.both.isChecked() else "light" if self.light.isChecked() else "dark"
        self.session.set_tracking(polarity, self.length.value())

    def _session_changed(self, what: str) -> None:
        if what in ("fit", "tracking", "videos") and not self.session.check_done and self.checked:
            self.checked = []
            self._show_results()
        self._update_bar()

    def refresh(self) -> None:
        self.chooser.set_items([(v.key, v.name) for v in self.session.good_videos])
        tst = self.session.has_compartments
        self.dark.setText("The mice are darker than the background" if tst else "The animal is darker than the floor")
        self.light.setText("The mice are lighter than the background" if tst
                           else "The animal is lighter than the floor")
        self.res_words.setText(
            "Turquoise outline: the mouse it found. Compartments are drawn thin." if tst else
            "Turquoise outline: the body it found. Turquoise dot: body centre. Red dot: nose. "
            "Zone edges are drawn thin.")
        social = self.session.is_social
        self.both.setVisible(social)
        if not social and self.session.polarity == "both":
            self.session.set_tracking("dark", self.session.animal_length_cm)
        if social:
            self.dark.setText("The mice are darker than the floor")
            self.light.setText("The mice are lighter than the floor")
        self.social_words.setVisible(social)
        if social:
            from .assays import SOCIAL_PREVIEW

            self.social_words.setText(SOCIAL_PREVIEW.format(n=self.session.shared_animals))
        self.advanced.setVisible(not tst)  # no animal length is needed: one mouse per compartment
        if tst:
            self.advanced_box.setVisible(False)
        n = N_CHECK_FRAMES_COMPARTMENTS if tst else N_CHECK_FRAMES
        self.placeholder.setText(f"Press Check to see what the software finds on {n} frames spread across "
                                 "your video.")
        if not self.checked:
            self.summary.setText(f"Looks at {n} frames spread across the video. Takes a few seconds.")
        self.dark.setChecked(self.session.polarity == "dark")
        self.light.setChecked(self.session.polarity == "light")
        self.both.setChecked(self.session.polarity == "both")
        self.length.setValue(self.session.animal_length_cm)
        self._update_bar()

    def start_check(self) -> None:
        key = self.chooser.key()
        entry = self.session.video(key) if key else None
        arena = self.session.arena()
        if entry is None or arena is None or self.running:
            return
        self.running = True
        self._generation = getattr(self, "_generation", 0) + 1
        run = self._generation
        self.check_button.setEnabled(False)
        self.cancel_button.setVisible(True)
        self.busy.setVisible(True)
        self.summary.setText("Learning what the empty compartments look like, then looking for the mice…"
                             if self.session.has_compartments else
                             "Learning what the empty maze looks like, then looking for the animal…")
        polarity, length = self.session.polarity, self.session.animal_length_cm
        # a check cancelled meanwhile reports to nobody: its result is dropped when it arrives
        done = lambda checked, run=run: self._checked(checked) if run == self._generation else None  # noqa: E731
        failed = lambda exc, tb, run=run: self._failed(exc, tb) if run == self._generation else None  # noqa: E731
        if self.session.has_compartments:
            run_in_thread(lambda: run_check_compartments(entry.path, arena, polarity), done, failed)
        else:
            run_in_thread(lambda: run_check(entry.path, arena, polarity, length), done, failed)

    def cancel_check(self) -> None:
        """Stop waiting for the check that is running; its result, when it comes, is dropped. The
        work itself finishes in the background (a few seconds)."""
        if not self.running:
            return
        self._generation += 1
        self._finish()
        self.summary.setText("Cancelled. Change the settings or the video if needed, then check again.")

    def _finish(self) -> None:
        self.running = False
        self.check_button.setEnabled(True)
        self.cancel_button.setVisible(False)
        self.busy.setVisible(False)

    def _checked(self, checked: list[CheckedFrame]) -> None:
        self._finish()
        self.checked = checked
        self.summary.setText(summary_words(checked, self.session.assay.placed, self.session.animal_length_cm))
        self._show_results()
        self.session.set_check_done(True)

    def _failed(self, exc: BaseException, _tb: str) -> None:
        self._finish()
        self.summary.setText(f"The check could not be run: {exc}. Check the video and the maze fit, then "
                             "try again.")

    def _show_results(self) -> None:
        while self.grid.count():
            w = self.grid.takeAt(0).widget()
            if w is not None:
                w.hide()  # hidden at once; deleted when the event loop next runs
                w.deleteLater()
        for k, c in enumerate(self.checked):
            wide = bool(c.n_compartments)
            box = QWidget()
            bl = QVBoxLayout(box)
            bl.setContentsMargins(0, 0, 0, 0)
            bl.setSpacing(4)
            pic = QLabel()
            pix = QPixmap.fromImage(c.image).scaled(
                COMPARTMENT_THUMB_WIDTH if wide else 150, COMPARTMENT_THUMB_HEIGHT if wide else THUMB_HEIGHT,
                Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            pic.setPixmap(pix)
            pic.setFixedSize(pix.size())
            pic.setAlignment(Qt.AlignmentFlag.AlignLeft)
            bl.addWidget(pic)
            words = label(c.words, "" if c.found and not c.foreign_object else "error")
            words.setMaximumWidth(COMPARTMENT_THUMB_WIDTH if wide else 170)
            bl.addWidget(words)
            columns = 2 if wide else 4
            self.grid.addWidget(box, k // columns, k % columns,
                                Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.placeholder.setVisible(not self.checked)

    def _update_bar(self) -> None:
        if self.session.check_done:
            self.status.setText("If a mouse is found in every compartment that holds one, continue."
                                if self.session.has_compartments else
                                "If the animal is found on the frames where it is in the apparatus, continue.")
        else:
            self.status.setText("Run the check to continue.")
        self.next_button.setEnabled(self.session.check_done)
