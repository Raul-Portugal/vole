"""Step 4: check that the animal is found, on a few frames of the user's video."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage, QKeyEvent, QMouseEvent, QPixmap
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QDialog,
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
from .widgets import (
    NumberBox,
    Page,
    card,
    label,
)

N_CHECK_FRAMES = 12  # one video
N_CHECK_FRAMES_EACH = 6  # each video, when all are checked together
N_CHECK_FRAMES_COMPARTMENTS = 6
THUMB_WIDTH = 640  # the maze picture kept for the large view
TILE = 184  # a gallery picture, zoomed on the animal (three to a row in the smallest window)
COMPARTMENT_TILE_W = 300  # tail suspension: wider pictures
ALL_VIDEOS = "__all__"
FILTERS = ("All frames", "Animal not found", "Hand or object in view")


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
    zoom: QImage | None = None  # the picture close up on the animal (None: the maze picture is shown)
    video: str = ""  # the video's name, when several are checked together
    finder: str = "brightness"  # how the animal was found ("learned": by how it looks; see finder_words)
    band_narrowed: bool = False  # only a narrow band around the floor is watched for hands

    @property
    def problem(self) -> bool:
        return not self.found or self.foreign_object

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


def zoom_on_animal(maze_rgb: np.ndarray, crop_origin: tuple[int, int], scale: float, centre, size_px: float,
                   out: int = TILE) -> np.ndarray:  # noqa: ANN001
    """A square of the maze picture around the animal (or the maze's middle when it was not found),
    ``size_px`` video pixels wide, enlarged to ``out`` pixels (RGB)."""
    h, w = maze_rgb.shape[:2]
    if centre is not None and np.all(np.isfinite(centre)):
        cx, cy = (centre[0] - crop_origin[0]) * scale, (centre[1] - crop_origin[1]) * scale
    else:
        cx, cy = w / 2, h / 2
    half = max(size_px * scale / 2, 24)
    half = min(half, max(w, h) / 2)
    x0, y0 = int(round(cx - half)), int(round(cy - half))
    side = int(round(2 * half))
    canvas = np.zeros((side, side, 3), np.uint8)  # beyond the picture: black
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x0 + side, w), min(y0 + side, h)
    if sx1 > sx0 and sy1 > sy0:
        canvas[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = maze_rgb[sy0:sy1, sx0:sx1]
    return cv2.resize(canvas, (out, out), interpolation=cv2.INTER_CUBIC if out > side else cv2.INTER_AREA)


def thumbnail(frame_bgr: np.ndarray, arena, preview, crop_info: list | None = None) -> np.ndarray:  # noqa: ANN001
    """One checked frame, cropped to the maze, with what the tracker found drawn on it (RGB).
    ``crop_info``, if given, receives the crop's corner and scale (for :func:`zoom_on_animal`)."""
    from vole.plots import draw_zones

    img = draw_zones(frame_bgr.copy(), arena, fill_alpha=0.0, thickness=1)
    for outline in [preview.outline, *getattr(preview, "others", [])]:
        if outline is not None and len(outline) >= 3:
            cv2.polylines(img, [np.round(outline).astype(np.int32)], True, (216, 208, 57), 2, cv2.LINE_AA)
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
    scale = min(THUMB_WIDTH / crop.shape[1], 1.0)
    small = cv2.resize(crop, (max(int(crop.shape[1] * scale), 1), max(int(crop.shape[0] * scale), 1)),
                       interpolation=cv2.INTER_AREA)
    if crop_info is not None:
        crop_info[:] = [(max(x0, 0), max(y0, 0)), scale]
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


def run_check(path: Path, arena, polarity: str, animal_length_cm: float,  # noqa: ANN001
              count: int = N_CHECK_FRAMES, n_animals: int = 1) -> list[CheckedFrame]:
    """Find the animal on a few frames and draw the pictures, each also close up on the animal
    (runs off the window's thread)."""
    from vole.pipeline import preview
    from vole.video import VideoReader, build_index

    index = build_index(path)
    frames = check_frames(index.n_frames, count)
    previews = preview(path, arena, frames, polarity=polarity, animal_length_cm=animal_length_cm,
                       n_animals=n_animals)
    # close up: three animal lengths across (the scale, or a fifth of the maze without one)
    pts = np.concatenate(list(arena.zones.values()))
    span = float(np.max(pts.max(axis=0) - pts.min(axis=0)))
    size = 3 * animal_length_cm * arena.px_per_cm if arena.px_per_cm else span / 5
    out = []
    with VideoReader(path, index=index) as reader:
        for p in previews:
            info: list = []
            rgb = thumbnail(reader.read(p.frame, "bgr"), arena, p, info)
            zoom = zoom_on_animal(rgb, info[0], info[1], p.centre, size)
            out.append(CheckedFrame(p.frame, p.time_s, p.found, p.foreign_object, to_qimage(rgb),
                                    seen_length_cm=p.seen_length_cm, zoom=to_qimage(zoom), finder=p.finder,
                                    band_narrowed=p.band_narrowed))
    return out


def run_check_videos(videos: list[tuple[str, Path]], arena_of, polarity: str, animal_length_cm: float,  # noqa: ANN001
                     compartments: bool, stopped=lambda: False, progress=lambda done, total: None,  # noqa: ANN001
                     n_animals: int = 1) -> list[CheckedFrame]:
    """The check on several videos (name, path), a few frames each; ``arena_of(name)`` gives each
    video's arena. Stops between videos when ``stopped()`` says so."""
    out: list[CheckedFrame] = []
    for k, (name, path) in enumerate(videos):
        if stopped():
            break
        arena = arena_of(name)
        got = (run_check_compartments(path, arena, polarity) if compartments else
               run_check(path, arena, polarity, animal_length_cm, N_CHECK_FRAMES_EACH if len(videos) > 1
                         else N_CHECK_FRAMES, n_animals=n_animals))
        for c in got:
            c.video = name
        out += got
        progress(k + 1, len(videos))
    return out


def order_worst_first(checked: list[CheckedFrame]) -> list[CheckedFrame]:
    """Videos with most problem frames first; frames in time order within a video."""
    bad: dict[str, int] = {}
    order: dict[str, int] = {}
    for c in checked:
        bad[c.video] = bad.get(c.video, 0) + (len(c.empty) if c.n_compartments else int(c.problem))
        order.setdefault(c.video, len(order))
    return sorted(checked, key=lambda c: (-bad[c.video], order[c.video], c.time_s))


def filtered(checked: list[CheckedFrame], which: int) -> list[CheckedFrame]:
    """The frames a filter shows: all, the animal not found (or a compartment empty), a hand in view."""
    if which == 1:
        return [c for c in checked if (c.empty if c.n_compartments else not c.found)]
    if which == 2:
        return [c for c in checked if c.foreign_object]
    return list(checked)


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


def finder_words(checked: list[CheckedFrame]) -> str:
    """A sentence when the animal is found by how it looks (the learned finder) rather than by its difference from
    the empty arena, else ''."""
    several = len({getattr(c, "video", "") for c in checked}) > 1

    def where(videos: list[str]) -> str:
        return (" in " + ", ".join(videos[:4]) + (" and others" if len(videos) > 4 else "")) if several else ""

    out = []
    learned = sorted({getattr(c, "video", "") for c in checked if getattr(c, "finder", "") == "learned"})
    if learned:
        out.append(f"The animal is found by how it looks{where(learned)} (a learned model), because its difference "
                   "from the empty arena showed too little of it. Analysis takes longer this way.")
    narrow = sorted({getattr(c, "video", "") for c in checked if getattr(c, "band_narrowed", False)})
    if narrow:
        out.append(f"Something just outside the floor shows on most frames{where(narrow)}, so it is taken as part "
                   "of the set-up and only a narrow band around the floor is watched for hands.")
    return " ".join(out)


def _videos_words(checked: list[CheckedFrame]) -> str:
    n = len({getattr(c, "video", "") for c in checked})
    return f" ({n} videos)" if n > 1 else ""


def summary_words_compartments(checked: list[CheckedFrame], placed: str = "hung") -> str:
    total = sum(c.n_compartments for c in checked)
    found = total - sum(len(c.empty) for c in checked)
    text = f"A mouse found in {found} of {total} compartments, over {len(checked)} frames{_videos_words(checked)}."
    if found == total:
        return text + " The settings look right."
    return text + (f" Compartments can be empty before a mouse is {placed}, and a hand is not a mouse; look at "
                   "the pictures. If a mouse that is there is missed, try the other colour choice, or "
                   "check that the compartments hold the mice in the Arena step.")


def summary_words(checked: list[CheckedFrame], placed: str = "hung", length_cm: float | None = None) -> str:
    if checked and checked[0].n_compartments:
        return summary_words_compartments(checked, placed)
    found = sum(c.found for c in checked)
    text = f"Animal found in {found} of {len(checked)} frames{_videos_words(checked)}."
    missed_in = sorted({c.video for c in checked if not c.found and getattr(c, "video", "")})
    if missed_in and len({getattr(c, "video", "") for c in checked}) > 1:
        text += " Missed in: " + ", ".join(missed_in[:4]) + (" and others" if len(missed_in) > 4 else "") + "."
    how = finder_words(checked)
    if how:
        text += " " + how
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


class Tile(QWidget):
    """One gallery picture with its words; a click opens the large view."""

    clicked = Signal(int)

    def __init__(self, index: int, c: CheckedFrame, several: bool) -> None:
        super().__init__()
        self.index = index
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("Click to see the whole maze, larger (arrow keys step through the pictures)")
        bl = QVBoxLayout(self)
        bl.setContentsMargins(0, 0, 0, 0)
        bl.setSpacing(4)
        pic = QLabel()
        wide = c.zoom is None
        img = c.zoom if c.zoom is not None else c.image
        w = COMPARTMENT_TILE_W if wide else TILE
        pix = QPixmap.fromImage(img).scaled(w, w, Qt.AspectRatioMode.KeepAspectRatio,
                                            Qt.TransformationMode.SmoothTransformation)
        pic.setPixmap(pix)
        pic.setFixedSize(pix.size())
        bl.addWidget(pic)
        text = (f"{c.video}\n" if several and c.video else "") + c.words
        words = label(text, "" if not c.problem and not c.empty else "error")
        words.setMaximumWidth(w)
        bl.addWidget(words)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        self.clicked.emit(self.index)


class FrameViewer(QDialog):
    """The checked frames one at a time, the whole maze large; arrow keys or the buttons step."""

    def __init__(self, frames: list[CheckedFrame], start: int, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Checked frames")
        self.frames, self.at = frames, start
        lay = QVBoxLayout(self)
        self.picture = QLabel()
        self.picture.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.picture.setMinimumSize(640, 420)
        lay.addWidget(self.picture, 1)
        self.words = label("", "")
        lay.addWidget(self.words)
        row = QHBoxLayout()
        self.prev_button, self.next_button = QPushButton("‹ Previous"), QPushButton("Next ›")
        self.prev_button.clicked.connect(lambda: self.step(-1))
        self.next_button.clicked.connect(lambda: self.step(1))
        self.counter = label("", "muted", wrap=False)
        row.addWidget(self.prev_button)
        row.addWidget(self.counter)
        row.addStretch(1)
        row.addWidget(self.next_button)
        lay.addLayout(row)
        self.resize(900, 640)
        self.show_frame()

    def step(self, d: int) -> None:
        self.at = min(max(self.at + d, 0), len(self.frames) - 1)
        self.show_frame()

    def show_frame(self) -> None:
        c = self.frames[self.at]
        pix = QPixmap.fromImage(c.image)
        size = self.picture.size()
        self.picture.setPixmap(pix.scaled(max(size.width(), 200), max(size.height(), 200),
                                          Qt.AspectRatioMode.KeepAspectRatio,
                                          Qt.TransformationMode.SmoothTransformation))
        self.words.setText((f"{c.video}: " if c.video else "") + c.words)
        self.counter.setText(f"{self.at + 1} of {len(self.frames)}")
        self.prev_button.setEnabled(self.at > 0)
        self.next_button.setEnabled(self.at < len(self.frames) - 1)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Up):
            self.step(-1)
        elif event.key() in (Qt.Key.Key_Right, Qt.Key.Key_Down, Qt.Key.Key_Space):
            self.step(1)
        else:
            super().keyPressEvent(event)

    def resizeEvent(self, event) -> None:  # noqa: ANN001
        super().resizeEvent(event)
        self.show_frame()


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
        self.length = NumberBox()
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
        self.summary = label("", "muted")
        rl.addWidget(self.summary)
        left.addWidget(run)
        left.addStretch(1)
        left.setContentsMargins(0, 0, 0, 0)
        left_holder = QWidget()
        left_holder.setLayout(left)
        left_holder.setFixedWidth(330)
        top.addWidget(left_holder)

        self.results_card, res = card()
        head = QHBoxLayout()
        self.found_title = label("What the software found", "sectionTitle")
        head.addWidget(self.found_title, 1)
        self.filter = QComboBox()
        self.filter.addItems(FILTERS)
        self.filter.setToolTip("Show only the frames that need a look")
        self.filter.currentIndexChanged.connect(lambda _: self._show_results())
        head.addWidget(self.filter)
        res.addLayout(head)
        self.res_words = label("", "muted")
        res.addWidget(self.res_words)
        self.social_words = label("", "warning")  # animals sharing the arena: the preview shows one
        self.social_words.setVisible(False)
        res.addWidget(self.social_words)
        self.placeholder = label("", "muted")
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
            "Turquoise outline: the mouse it found. Compartments are drawn thin. Click a picture to see it larger."
            if tst else
            "Close up on the animal. Turquoise outline: the body it found. Turquoise dot: body centre. Red dot: "
            "nose. Zone edges are drawn thin. Click a picture to see the whole maze, larger.")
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
        items = [(v.key, v.name) for v in self.session.good_videos]
        if len(items) > 1:
            self.chooser.set_items([(ALL_VIDEOS, f"All {len(items)} videos"), *items])
        n = N_CHECK_FRAMES_COMPARTMENTS if tst else N_CHECK_FRAMES
        self.placeholder.setText(f"Press Check to see what the software finds on {n} frames spread across "
                                 "your video" + (f", or {N_CHECK_FRAMES_EACH if not tst else n} frames of each video "
                                                 "with All videos." if len(items) > 1 else "."))
        if not self.checked:
            self.summary.setText(self._plan_words())
        self.dark.setChecked(self.session.polarity == "dark")
        self.light.setChecked(self.session.polarity == "light")
        self.both.setChecked(self.session.polarity == "both")
        self.length.setValue(self.session.animal_length_cm)
        self._update_bar()

    def _plan_words(self) -> str:
        tst = self.session.has_compartments
        if self.chooser.key() == ALL_VIDEOS:
            n = len(self.session.good_videos)
            return (f"Looks at {N_CHECK_FRAMES_COMPARTMENTS if tst else N_CHECK_FRAMES_EACH} frames of each of the "
                    f"{n} videos, the ones with most to look at first. Takes a few seconds per video.")
        return (f"Looks at {N_CHECK_FRAMES_COMPARTMENTS if tst else N_CHECK_FRAMES} frames spread across the video. "
                "Takes a few seconds.")

    def start_check(self) -> None:
        key = self.chooser.key()
        if key == ALL_VIDEOS:
            entries = list(self.session.good_videos)
        else:
            entry = self.session.video(key) if key else None
            entries = [entry] if entry is not None else []
        arena = self.session.arena()
        if not entries or arena is None or self.running:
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
        # a check cancelled meanwhile reports to nobody: its result is dropped when it arrives, and a
        # check of several videos stops at the next video
        done = lambda checked, run=run: self._checked(checked) if run == self._generation else None  # noqa: E731
        failed = lambda exc, tb, run=run: self._failed(exc, tb) if run == self._generation else None  # noqa: E731
        videos = [(e.name, e.path) for e in entries]
        keys = {e.name: e.key for e in entries}
        arenas = {e.name: self.session.arena(e.key) or arena for e in entries}
        compartments = self.session.has_compartments
        n_animals = self.session.shared_animals if self.session.is_social else 1
        run_in_thread(lambda: run_check_videos(videos, arenas.__getitem__, polarity, length, compartments,
                                               stopped=lambda run=run: run != self._generation,
                                               n_animals=n_animals),
                      done, failed)
        self._keys = keys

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
        several = len({getattr(c, "video", "") for c in checked}) > 1
        self.checked = order_worst_first(checked) if several else checked
        self.summary.setText(summary_words(checked, self.session.assay.placed, self.session.animal_length_cm))
        self._show_results()
        self.session.set_check_done(True)

    def _failed(self, exc: BaseException, _tb: str) -> None:
        self._finish()
        self.summary.setText(f"The check could not be run: {exc}. Check the video and the maze fit, then "
                             "try again.")

    def shown(self) -> list[CheckedFrame]:
        return filtered(self.checked, self.filter.currentIndex())

    def _show_results(self) -> None:
        while self.grid.count():
            w = self.grid.takeAt(0).widget()
            if w is not None:
                w.hide()  # hidden at once; deleted when the event loop next runs
                w.deleteLater()
        frames = self.shown()
        several = len({c.video for c in self.checked}) > 1
        wide = bool(frames and frames[0].zoom is None)
        width = max(self.grid_scroll.viewport().width(), 400)
        columns = max(1, width // ((COMPARTMENT_TILE_W if wide else TILE) + 12))
        for k, c in enumerate(frames):
            tile = Tile(k, c, several)
            tile.clicked.connect(self.open_viewer)
            self.grid.addWidget(tile, k // columns, k % columns, Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.placeholder.setVisible(not self.checked)
        if self.checked and not frames:
            self.placeholder.setText("No frame of this kind among those checked.")
            self.placeholder.setVisible(True)
        self.filter.setVisible(bool(self.checked))
        found = sum(c.found for c in self.checked)
        self.found_title.setText(f"What the software found: animal on {found} of {len(self.checked)} frames"
                                 if self.checked and not self.checked[0].n_compartments else "What the software found")

    def open_viewer(self, index: int) -> FrameViewer:
        viewer = FrameViewer(self.shown(), index, self)
        viewer.show()
        return viewer

    def resizeEvent(self, event) -> None:  # noqa: ANN001
        super().resizeEvent(event)
        if self.checked:
            self._show_results()

    def _update_bar(self) -> None:
        if self.session.check_done:
            self.status.setText("If a mouse is found in every compartment that holds one, continue."
                                if self.session.has_compartments else
                                "If the animal is found on the frames where it is in the apparatus, continue.")
        else:
            self.status.setText("Run the check to continue.")
        self.next_button.setEnabled(self.session.check_done)
