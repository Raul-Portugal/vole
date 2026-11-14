"""Step 3: fit the maze (plus maze or Y-maze) to the video and set the scale."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from .arena_fit import load_fit
from .session import Session, format_duration
from .threads import FrameDecoder
from .widgets import ArenaEditor, Page, card, label, zone_legend

HOW_TO_START = (
    "Drag the shape so it covers the floor of the maze:<br>"
    "• <b>drag inside the maze</b> (or the cross) to move it<br>"
    "• <b>round handles</b> set where each arm ends<br>"
    "• the <b>square handle</b> sets the arm width<br>"
    "• the <b>ring</b> turns the maze<br>"
)
HOW_TO = {
    "plus_maze": HOW_TO_START + (
        "Place the edges of the centre square with care: they decide when an entry counts. "
        "If the end of a walled arm is hard to see, make the arm a little too long, not too short."),
    "y_maze": HOW_TO_START + (
        "Place the edges of the centre triangle with care: they decide when an entry counts. "
        "If the end of an arm is hard to see, make the arm a little too long, not too short."),
}
INTRO = {
    "plus_maze": "Fit the plus maze to your video, say which arms are open, and enter the real arm length "
                 "so distances are in centimetres.",
    "y_maze": "Fit the Y-maze to your video, put the letters A, B and C on the right arms, and enter the "
              "real arm length so distances are in centimetres.",
}
LENGTH_HINT = {
    "plus_maze": "Measure one open arm from the edge of the centre square to its end.",
    "y_maze": "Measure one arm from the edge of the centre triangle to its end.",
}
FIT_FILE = {"plus_maze": "plus_maze_fit.json", "y_maze": "y_maze_fit.json"}


class VideoChooser(QWidget):
    """A drop-down of the videos with previous / next buttons."""

    def __init__(self) -> None:
        super().__init__()
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        self.combo = QComboBox()
        self.combo.setMinimumWidth(220)
        self.prev = QPushButton("‹")
        self.next = QPushButton("›")
        for b, step in ((self.prev, -1), (self.next, 1)):
            b.setFixedWidth(34)
            b.clicked.connect(lambda _=False, s=step: self._step(s))
        lay.addWidget(self.combo, 1)
        lay.addWidget(self.prev)
        lay.addWidget(self.next)

    def set_items(self, items: list[tuple[str, str]]) -> None:
        current = self.combo.currentData()
        self.combo.blockSignals(True)
        self.combo.clear()
        for key, name in items:
            self.combo.addItem(name, key)
        i = self.combo.findData(current)
        self.combo.setCurrentIndex(max(i, 0))
        self.combo.blockSignals(False)
        multiple = len(items) > 1
        self.prev.setVisible(multiple)
        self.next.setVisible(multiple)
        if i < 0 and items:
            self.combo.currentIndexChanged.emit(self.combo.currentIndex())

    def key(self) -> str | None:
        return self.combo.currentData()

    def _step(self, step: int) -> None:
        n = self.combo.count()
        if n:
            self.combo.setCurrentIndex((self.combo.currentIndex() + step) % n)


class ArenaPage(Page):
    def __init__(self, session: Session) -> None:
        super().__init__("Arena", INTRO[session.arena_kind], scroll=False)
        self.session = session
        self.decoder: FrameDecoder | None = None
        self._key: str | None = None

        row = QHBoxLayout()
        row.setSpacing(16)
        left = QVBoxLayout()
        left.setSpacing(8)
        self.editor = ArenaEditor()
        left.addWidget(self.editor, 1)
        controls = QHBoxLayout()
        controls.addWidget(label("Frame", "muted", wrap=False))
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.valueChanged.connect(self._frame_changed)
        controls.addWidget(self.slider, 1)
        self.time_label = label("", "muted", wrap=False)
        self.time_label.setMinimumWidth(110)
        controls.addWidget(self.time_label)
        left.addLayout(controls)
        self.legend_box = QVBoxLayout()
        self.legend_box.setContentsMargins(0, 0, 0, 0)
        self._legend_kind: str | None = None
        left.addLayout(self.legend_box)
        row.addLayout(left, 1)

        side_inner = QWidget()
        side = QVBoxLayout(side_inner)
        side.setContentsMargins(0, 0, 6, 0)
        side.setSpacing(12)
        vids, vl = card(margins=14)
        vl.addWidget(label("Video", "sectionTitle"))
        self.chooser = VideoChooser()
        self.chooser.combo.currentIndexChanged.connect(lambda _: self._open_video())
        vl.addWidget(self.chooser)
        self.chooser_hint = label("The same maze is used for every video. Flip through them to check "
                                  "it fits each one.", "muted")
        vl.addWidget(self.chooser_hint)
        side.addWidget(vids)

        how, hl = card(margins=14)
        self.how_text = how_text = label("", "")
        how_text.setTextFormat(Qt.TextFormat.RichText)
        hl.addWidget(how_text)
        side.addWidget(how)

        arms, al = card(margins=14)
        self.open_box = QWidget()
        ol = QVBoxLayout(self.open_box)
        ol.setContentsMargins(0, 0, 0, 0)
        ol.setSpacing(10)
        ol.addWidget(label("Which arms are open?", "sectionTitle"))
        self.open_group = QButtonGroup(self)
        self.open_h = QRadioButton("The arms running left–right")
        self.open_v = QRadioButton("The arms running up–down")
        for b in (self.open_h, self.open_v):
            self.open_group.addButton(b)
            ol.addWidget(b)
        self.open_h.setChecked(True)
        ol.addWidget(label("Open arms are drawn orange, closed arms blue.", "muted"))
        al.addWidget(self.open_box)

        self.letters_box = QWidget()
        yl = QVBoxLayout(self.letters_box)
        yl.setContentsMargins(0, 0, 0, 0)
        yl.setSpacing(8)
        yl.addWidget(label("Which arm is which?", "sectionTitle"))
        yl.addWidget(label("The letters A, B and C are written on the arms. Make them match the letters "
                           "your lab uses for this maze, so that the order of arm entries reads the same "
                           "as your own notes.", "muted"))
        self.move_letters_button = QPushButton("Move the letters round")
        self.move_letters_button.setToolTip("A goes to the arm B was on, B to C's arm, C to A's arm")
        self.move_letters_button.clicked.connect(self.move_letters)
        self.reverse_letters_button = QPushButton("Letters run the other way")
        self.reverse_letters_button.setToolTip("A stays where it is; B and C swap arms")
        self.reverse_letters_button.clicked.connect(self.reverse_letters)
        yl.addWidget(self.move_letters_button)
        yl.addWidget(self.reverse_letters_button)
        al.addWidget(self.letters_box)

        al.addWidget(label("Real arm length", "sectionTitle"))
        lr = QHBoxLayout()
        self.arm_cm = QDoubleSpinBox()
        self.arm_cm.setRange(0.0, 200.0)
        self.arm_cm.setDecimals(1)
        self.arm_cm.setSingleStep(0.5)
        self.arm_cm.setSuffix(" cm")
        self.arm_cm.setSpecialValueText("not set")
        lr.addWidget(self.arm_cm)
        lr.addStretch(1)
        al.addLayout(lr)
        self.length_hint = label("", "muted")
        al.addWidget(self.length_hint)
        self.scale_label = label("", "")
        al.addWidget(self.scale_label)
        side.addWidget(arms)

        files = QHBoxLayout()
        self.save_button = QPushButton("Save fit…")
        self.load_button = QPushButton("Load fit…")
        self.save_button.clicked.connect(self.save_fit)
        self.load_button.clicked.connect(self.load_fit)
        files.addWidget(self.load_button)
        files.addWidget(self.save_button)
        files.addStretch(1)
        side.addLayout(files)
        side.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(side_inner)
        scroll.setFixedWidth(330)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        row.addWidget(scroll)
        self.body_layout.addLayout(row, 1)

        self.status = label("", "muted")
        self.bar.addWidget(self.status, 1)
        self.next_button = QPushButton("Continue")
        self.next_button.setObjectName("primary")
        self.bar.addWidget(self.next_button)

        self.editor.fit_changed.connect(self._fit_dragged)
        self.open_group.buttonToggled.connect(lambda *_: self._fields_changed())
        self.arm_cm.valueChanged.connect(lambda _: self._fields_changed())

    # ------------------------------------------------------------------ video
    def refresh(self) -> None:
        self._show_kind()
        self.chooser.set_items([(v.key, v.name) for v in self.session.good_videos])
        self.chooser_hint.setVisible(len(self.session.good_videos) > 1)
        if self.chooser.key() != self._key:
            self._open_video()
        self._show_fit()

    def _open_video(self) -> None:
        key = self.chooser.key()
        entry = self.session.video(key) if key else None
        if entry is None or entry.index is None or key == self._key:
            return
        self._key = key
        if self.decoder is not None:
            self.decoder.stop()
        self.decoder = FrameDecoder(entry.path, entry.index, self)
        self.decoder.frame_ready.connect(self._show_frame)
        self.decoder.start()
        n = entry.index.n_frames
        self.slider.blockSignals(True)
        self.slider.setRange(0, n - 1)
        self.slider.setValue(min(int(n * 0.1), n - 1))
        self.slider.blockSignals(False)
        self._frame_changed(self.slider.value())

    def _frame_changed(self, frame: int) -> None:
        entry = self.session.video(self._key) if self._key else None
        if entry is None or self.decoder is None:
            return
        self.decoder.request(frame)
        self.time_label.setText(format_duration(float(entry.index.time_s[frame])))

    def _show_frame(self, frame: int, image) -> None:  # noqa: ANN001
        self.editor.set_image(image)

    def shutdown(self) -> None:
        if self.decoder is not None:
            self.decoder.stop()
            self.decoder = None
            self._key = None

    # ------------------------------------------------------------------ fit
    def _show_kind(self) -> None:
        """The words, controls and colour key of the maze the chosen test needs."""
        kind = self.session.arena_kind
        self.intro.setText(INTRO[kind])
        self.how_text.setText(HOW_TO[kind])
        self.length_hint.setText(LENGTH_HINT[kind])
        self.open_box.setVisible(kind == "plus_maze")
        self.letters_box.setVisible(kind == "y_maze")
        if self._legend_kind != kind:
            while self.legend_box.count():
                w = self.legend_box.takeAt(0).widget()
                if w is not None:
                    w.deleteLater()
            self.legend_box.addWidget(zone_legend(kind))
            self._legend_kind = kind

    def _show_fit(self) -> None:
        fit = self.session.fit
        self.editor.set_fit(fit)
        if fit is None:
            return
        for w in (self.open_h, self.open_v, self.arm_cm):
            w.blockSignals(True)
        if fit.kind == "plus_maze":
            (self.open_h if fit.open_axis == "horizontal" else self.open_v).setChecked(True)
        self.arm_cm.setValue(fit.arm_length_cm or 0.0)
        for w in (self.open_h, self.open_v, self.arm_cm):
            w.blockSignals(False)
        self._update_status()

    def _fit_dragged(self) -> None:
        if self.session.fit is not None:
            self.session.set_fit(self.session.fit)
        self._update_status()

    def _fields_changed(self) -> None:
        fit = self.session.fit
        if fit is None:
            return
        if fit.kind == "plus_maze":
            fit.open_axis = "horizontal" if self.open_h.isChecked() else "vertical"
        fit.arm_length_cm = self.arm_cm.value() or None
        self.session.set_fit(fit)
        self.editor.update()
        self._update_status()

    def _update_status(self) -> None:
        fit = self.session.fit
        ppc = fit.px_per_cm if fit else None
        if ppc:
            arms = "open arms" if fit.kind == "plus_maze" else "arms on average"
            self.scale_label.setText(f"Scale: <b>{ppc:.2f} pixels per cm</b> "
                                     f"({arms} {fit.scale_arm_px:.0f} pixels long on screen)")
            self.status.setText("When the shape sits on the maze floor in every video, continue.")
        else:
            self.scale_label.setText("Enter the real arm length to set the scale.")
            self.status.setText("Enter the real arm length to continue.")
        self.next_button.setEnabled(bool(ppc))

    def move_letters(self) -> None:
        """A goes to B's arm, B to C's, C to A's; the outline stays where it is."""
        fit = self.session.fit
        if fit is not None and fit.kind == "y_maze":
            fit.move_letters()
            self.session.set_fit(fit)
            self.editor.update()
            self._update_status()

    def reverse_letters(self) -> None:
        """A stays; B and C swap arms; the outline stays where it is."""
        fit = self.session.fit
        if fit is not None and fit.kind == "y_maze":
            fit.reverse_letters()
            self.session.set_fit(fit)
            self.editor.update()
            self._update_status()

    def save_fit(self) -> None:
        if self.session.fit is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save the maze fit", FIT_FILE[self.session.fit.kind],
                                              "Maze fit (*.json)")
        if path:
            try:
                self.session.fit.save(path)
            except OSError as e:
                QMessageBox.warning(self, "Not saved", f"The fit could not be saved: {e}. "
                                    "Choose another folder.")

    def load_fit(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Load a maze fit", "", "Maze fit (*.json)")
        if path:
            self.load_fit_file(Path(path))

    def load_fit_file(self, path: Path) -> None:
        try:
            fit = load_fit(path, self.session.arena_kind)
        except ValueError as e:
            QMessageBox.warning(self, "Not loaded", f"{e} Choose a file saved with 'Save fit…'.")
            return
        self.session.set_fit(fit)
        self._show_fit()


__all__ = ["ArenaPage", "VideoChooser"]
