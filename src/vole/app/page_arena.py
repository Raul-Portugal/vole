"""Step 3: fit the maze or box to the video and set the scale."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from . import theme
from .arena_fit import REAL_SIZE_FIELD, load_fit, scale_px
from .assays import LD_HIDDEN
from .session import Session, format_duration
from .threads import FrameDecoder, run_in_thread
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
    "t_maze": HOW_TO_START + (
        "Place the edges of the junction square with care: they decide when an arm is entered. If the end of "
        "an arm is hard to see, make the arm a little too long, not too short."),
    "y_maze": HOW_TO_START + (
        "Place the edges of the centre triangle with care: they decide when an entry counts. "
        "If the end of an arm is hard to see, make the arm a little too long, not too short."),
    "compartments": (
        "Drag the box so each compartment holds one mouse and nothing of the next; leave out the labels "
        "below.<br>"
        "• <b>drag inside the box</b> (or the cross) to move it<br>"
        "• the <b>round handles</b> at the corners resize it<br>"
        "• the <b>square handle</b> sets the width of the walls between compartments"),
    "open_field": (
        "Drag the four corners onto the corners of the floor, where the walls meet it (not the top of the "
        "walls):<br>"
        "• <b>drag inside the box</b> (or the cross) to move it<br>"
        "• each <b>round handle</b> is one corner; move them one by one if the camera is not straight "
        "overhead<br>"
        "The centre is laid out on the real floor, so it stays in the middle of the box even when the "
        "picture is slanted."),
    "light_dark": (
        "Drag the four corners onto the corners of the whole floor, both compartments together, where the "
        "walls meet it:<br>"
        "• <b>drag inside the box</b> (or the cross) to move it<br>"
        "• each <b>round handle</b> is one corner<br>"
        "• the <b>square handle</b> moves the wall between the compartments onto the real wall"),
    "barnes_maze": (
        "Drag the circle onto the edge of the table and the square onto the target hole:<br>"
        "• <b>drag inside the table</b> (or the cross) to move it, target and all<br>"
        "• the <b>round handle</b> sets the outer edge of the table<br>"
        "• the <b>square handle</b> is the middle of the target hole, the one with the escape tunnel; in a "
        "probe trial put it where the tunnel was<br>"
        "The quadrants are laid out around the target hole."),
    "place_preference": (
        "Drag the four corners onto the corners of the whole floor, all compartments together, where the "
        "walls meet it:<br>"
        "• <b>drag inside the box</b> (or the cross) to move it<br>"
        "• each <b>round handle</b> is one corner<br>"
        "• each <b>square handle</b> moves a wall between compartments onto the real wall"),
    "zero_maze": (
        "Drag the ring so it covers the track of the maze:<br>"
        "• <b>drag on the ring</b> (or the cross) to move it<br>"
        "• the <b>round handle</b> on the right sets the outer edge, the <b>square handle</b> the inner "
        "edge<br>"
        "• the <b>diamond</b> at the bottom squashes the ring if the camera is a little off overhead<br>"
        "• the <b>ring handle</b> turns the boundaries between quarters onto the ends of the walls"),
    "water_maze": (
        "Drag the circle onto the edge of the water and the square onto the platform:<br>"
        "• <b>drag inside the pool</b> (or the cross) to move it, platform and all<br>"
        "• the <b>round handle</b> sets the edge of the water<br>"
        "• the <b>square handle</b> is the middle of the platform; in a trial without the platform, put "
        "it where the platform was<br>"
        "The quadrants are laid out around the platform: the target quadrant is the one it sits in."),
    "custom": (
        "Draw each zone corner by corner:<br>"
        "• pick a row in <b>What to draw</b>, then <b>click on the picture</b> to add its corners in order "
        "around it<br>"
        "• <b>drag a corner</b> to move it<br>"
        "• drag the <b>cross</b> to move everything at once<br>"
        "• drag the two <b>square ends</b> of the dashed scale line onto two marks a known distance apart, "
        "such as the two ends of a wall<br>"
        "Draw the whole floor where the walls meet it."),
}
INTRO = {
    "plus_maze": "Fit the plus maze to your video, say which arms are open, and enter the real arm length "
                 "so distances are in centimetres.",
    "t_maze": "Fit the T-maze to your video, with the start arm on the stem, and enter the real length of a "
              "goal arm so distances are in centimetres.",
    "y_maze": "Fit the Y-maze to your video, put the letters A, B and C on the right arms, and enter the "
              "real arm length so distances are in centimetres.",
    "compartments": "Fit the compartments to your video, one for each hanging mouse. No real length is "
                    "needed: movement is measured in shares of the mouse's own size.",
    "open_field": "Fit the box to the floor of your video, choose how big the centre is, and enter the real "
                  "length of a side so distances are in centimetres.",
    "light_dark": "Fit the box to the floor of your video, put the wall between the light and dark "
                  "compartments in place, and enter the real length of the box.",
    "zero_maze": "Fit the ring to your video, say which quarters are open, and enter the real outer diameter "
                 "so distances are in centimetres.",
    "barnes_maze": "Fit the circle to the table, put the target hole in place, and enter the real diameter of "
                   "the table so distances are in centimetres.",
    "place_preference": "Fit the box to the floor of your video, put the walls between compartments in place, "
                        "say which side was paired with the drug in each video, and enter the real length of "
                        "the box.",
    "water_maze": "Fit the circle to the pool, put the platform in place, and enter the real diameter of the "
                  "pool so distances are in centimetres.",
    "custom": "Draw the zones of your test on the floor: first the outline of the whole floor, then each zone, "
              "corner by corner. Then give the real length of the scale line.",
}
LENGTH_HINT = {
    "plus_maze": "Measure one open arm from the edge of the centre square to its end.",
    "y_maze": "Measure one arm from the edge of the centre triangle to its end.",
    "t_maze": "Measure one goal arm from the edge of the junction to its end.",
    "open_field": "Measure the floor along its top edge in the picture, from wall to wall.",
    "light_dark": "Measure the whole floor from left to right in the picture, both compartments together, "
                  "from wall to wall.",
    "zero_maze": "Measure the ring across, from the outer edge of the track to the outer edge opposite.",
    "barnes_maze": "Measure across the middle of the table, from its outer edge to the edge opposite.",
    "place_preference": "Measure the whole floor from left to right in the picture, all compartments together, "
                        "from wall to wall.",
    "water_maze": "Measure across the middle of the pool at the height of the water, from the water's edge to "
                  "the water's edge opposite.",
    "custom": "Put the ends of the dashed scale line on two marks you can measure in the real box, such as the "
              "two ends of one wall at floor level, and enter the distance between them.",
}
SIZE_TITLE = {"plus_maze": "Real arm length", "y_maze": "Real arm length", "open_field": "Real length of a side",
              "light_dark": "Real length of the whole box", "zero_maze": "Real outer diameter",
              "water_maze": "Real diameter of the pool (water's edge)",
              "place_preference": "Real length of the whole box", "barnes_maze": "Real diameter of the table",
              "t_maze": "Real length of a goal arm", "custom": "Real length of the scale line"}
SIZE_WORDS = {"plus_maze": "the real arm length", "y_maze": "the real arm length",
              "open_field": "the real length of a side", "light_dark": "the real length of the box",
              "zero_maze": "the real outer diameter", "water_maze": "the real diameter of the pool",
              "place_preference": "the real length of the box", "barnes_maze": "the real diameter of the table",
              "t_maze": "the real length of a goal arm", "custom": "the real length of the scale line"}
SCALE_WORDS = {"plus_maze": "open arms {px:.0f} pixels long on screen",
               "y_maze": "arms on average {px:.0f} pixels long on screen",
               "open_field": "top and bottom edges on average {px:.0f} pixels on screen",
               "light_dark": "top and bottom edges on average {px:.0f} pixels on screen",
               "zero_maze": "outer diameter {px:.0f} pixels across on screen",
               "water_maze": "pool {px:.0f} pixels across on screen",
               "place_preference": "top and bottom edges on average {px:.0f} pixels on screen",
               "barnes_maze": "table {px:.0f} pixels across on screen",
               "t_maze": "goal arms on average {px:.0f} pixels long on screen",
               "custom": "scale line {px:.0f} pixels long on screen"}
POOL_FIELDS = (  # the water maze's sizes in cm: field of the fit, title, range, hint
    ("platform_diameter_cm", "Platform diameter", (2.0, 40.0),
     "Reaching the platform ends the trial; crossing it counts in a trial without it."),
    ("near_platform_cm", "Zone around the platform", (5.0, 60.0),
     "Time within this distance of the platform's middle is reported (dashed circle)."),
    ("wall_band_cm", "Band along the wall", (2.0, 60.0),
     "Time within this distance of the water's edge is swimming along the wall (15 cm is common)."),
)
CENTRE_WORDS = ("Half the floor is the convention of the TSE system used by Sturman et al. (2020); a quarter "
                "is also common. Centre measures change a great deal with this choice, so compare only "
                "results made with the same centre. It is stored with every result.")
COMPARING = "Comparing the other videos with the first one…"
MOVED_ADVICE = ("The outline is used as drawn on every video. Look at these videos with the selector above; "
                "if the outline no longer fits them, analyse them separately with their own fit.")


CHOOSER_HINT = {False: "The same maze is used for every video. Flip through them to check it fits each one.",
                True: "The same compartments are used for every video. Flip through them to check they fit "
                      "each one."}


def same_place_words(n: int) -> str:
    return f"The camera and maze are in the same place in all {n} videos (within 3 pixels)."


FIT_FILE = {"plus_maze": "plus_maze_fit.json", "y_maze": "y_maze_fit.json",
            "compartments": "compartments_fit.json", "open_field": "open_field_fit.json",
            "light_dark": "light_dark_fit.json", "zero_maze": "zero_maze_fit.json",
            "water_maze": "water_maze_fit.json", "place_preference": "place_preference_fit.json",
            "barnes_maze": "barnes_maze_fit.json", "t_maze": "t_maze_fit.json", "custom": "drawn_zones_fit.json"}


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
        super().__init__("Arena", session.assay.arena_words or INTRO[session.arena_kind], scroll=False)
        self.session = session
        self.decoder: FrameDecoder | None = None
        self._key: str | None = None
        self._camera_running: str | None = None  # the reference video a comparison is running for
        self._camera_failed: set[str] = set()  # videos that could not be compared (not tried again)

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

        self.camera_box, cl = card(margins=14)
        cl.addWidget(label("Is the camera in the same place?", "sectionTitle"))
        self.camera_words = label("", "")
        cl.addWidget(self.camera_words)
        self.camera_warning = label("", "warning")
        cl.addWidget(self.camera_warning)
        self.camera_box.setVisible(False)
        side.addWidget(self.camera_box)

        how, hl = card(margins=14)
        self.how_text = how_text = label("", "")
        how_text.setTextFormat(Qt.TextFormat.RichText)
        hl.addWidget(how_text)
        side.addWidget(how)

        self.compartments_card, cpl = card(margins=14)
        cpl.addWidget(label("How many compartments?", "sectionTitle"))
        crow = QHBoxLayout()
        self.count = QSpinBox()
        self.count.setRange(1, 8)
        self.count.setValue(4)
        crow.addWidget(self.count)
        crow.addStretch(1)
        cpl.addLayout(crow)
        cpl.addWidget(label("One mouse in each compartment, and each gets its own result. Names and "
                            "groups are typed in the Videos step, separated by commas, left to right.",
                            "muted"))
        side.addWidget(self.compartments_card)

        arms, al = card(margins=14)
        self.arms_card = arms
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

        self.centre_box = QWidget()
        cbl = QVBoxLayout(self.centre_box)
        cbl.setContentsMargins(0, 0, 0, 0)
        cbl.setSpacing(8)
        cbl.addWidget(label("How big is the centre?", "sectionTitle"))
        cr = QHBoxLayout()
        self.centre_pct = QSpinBox()
        self.centre_pct.setRange(5, 90)
        self.centre_pct.setValue(50)
        self.centre_pct.setSuffix(" % of the floor")
        cr.addWidget(self.centre_pct)
        cr.addStretch(1)
        cbl.addLayout(cr)
        cbl.addWidget(label(CENTRE_WORDS, "muted"))
        al.addWidget(self.centre_box)

        self.dark_box = QWidget()
        dbl = QVBoxLayout(self.dark_box)
        dbl.setContentsMargins(0, 0, 0, 0)
        dbl.setSpacing(8)
        dbl.addWidget(label("Which side is dark?", "sectionTitle"))
        self.dark_words = label("", "")
        dbl.addWidget(self.dark_words)
        self.swap_dark_button = QPushButton("The dark side is the other one")
        self.swap_dark_button.setToolTip("Light and dark change places; the wall between them stays")
        self.swap_dark_button.clicked.connect(self.swap_dark)
        dbl.addWidget(self.swap_dark_button)
        dbl.addWidget(label("The light compartment is drawn orange, the dark one blue. " + LD_HIDDEN, "muted"))
        al.addWidget(self.dark_box)

        self.cpp_box = QWidget()
        pcl = QVBoxLayout(self.cpp_box)
        pcl.setContentsMargins(0, 0, 0, 0)
        pcl.setSpacing(8)
        pcl.addWidget(label("How many compartments?", "sectionTitle"))
        self.cpp_count_group = QButtonGroup(self)
        self.cpp_three = QRadioButton("Three: two sides and a centre between them")
        self.cpp_two = QRadioButton("Two sides, no centre")
        for b in (self.cpp_three, self.cpp_two):
            self.cpp_count_group.addButton(b)
            pcl.addWidget(b)
        self.cpp_three.setChecked(True)
        self.cpp_count_group.buttonToggled.connect(lambda _b, on: on and self._cpp_count_changed())
        pcl.addSpacing(6)
        pcl.addWidget(label("Which side was paired with the drug in this video?", "sectionTitle"))
        self.cpp_side_group = QButtonGroup(self)
        self.cpp_left = QRadioButton("The left side")
        self.cpp_right = QRadioButton("The right side")
        self.cpp_none = QRadioButton("Not given")
        srow = QHBoxLayout()
        for b in (self.cpp_left, self.cpp_right, self.cpp_none):
            self.cpp_side_group.addButton(b)
            srow.addWidget(b)
        srow.addStretch(1)
        pcl.addLayout(srow)
        self.cpp_none.setChecked(True)
        self.cpp_side_group.buttonToggled.connect(lambda _b, on: on and self._paired_side_changed())
        self.cpp_words = label("", "muted")
        pcl.addWidget(self.cpp_words)
        pcl.addWidget(label("Left and right as seen in the picture. The paired side is usually counterbalanced, "
                            "so it is said for each video: flip through them with the selector above. Without "
                            "it, time in each compartment is still measured. The left side is drawn orange, "
                            "the centre purple, the right side blue.", "muted"))
        al.addWidget(self.cpp_box)

        self.barnes_box = QWidget()
        bbl = QVBoxLayout(self.barnes_box)
        bbl.setContentsMargins(0, 0, 0, 0)
        bbl.setSpacing(6)
        bbl.addWidget(label("Zone around the target hole", "sectionTitle"))
        self.target_zone = QDoubleSpinBox()
        self.target_zone.setRange(2.0, 20.0)
        self.target_zone.setDecimals(1)
        self.target_zone.setSingleStep(0.5)
        self.target_zone.setSuffix(" cm")
        self.target_zone.setValue(5.0)
        self.target_zone.valueChanged.connect(lambda _: self._fields_changed())
        brow = QHBoxLayout()
        brow.addWidget(self.target_zone)
        brow.addStretch(1)
        bbl.addLayout(brow)
        bbl.addWidget(label("The animal has reached the target hole when its body centre is this close to the "
                            "hole's middle (red circle). The nose is not tracked yet, so holes checked (errors) are "
                            "not counted.", "muted"))
        al.addWidget(self.barnes_box)

        # a test built in the test builder: the zones to draw, one by one
        self.drawn_box = QWidget()
        dzl = QVBoxLayout(self.drawn_box)
        dzl.setContentsMargins(0, 0, 0, 0)
        dzl.setSpacing(8)
        dzl.addWidget(label("What to draw", "sectionTitle"))
        dzl.addWidget(label("Pick a row, then click on the picture to add its corners in order around it.", "muted"))
        self.drawn_list = QListWidget()
        self.drawn_list.currentRowChanged.connect(self._drawn_row_changed)
        dzl.addWidget(self.drawn_list)
        drow = QHBoxLayout()
        self.undo_corner_button = QPushButton("Undo last corner")
        self.clear_zone_button = QPushButton("Clear this zone")
        self.undo_corner_button.clicked.connect(self.undo_corner)
        self.clear_zone_button.clicked.connect(self.clear_zone)
        drow.addWidget(self.undo_corner_button)
        drow.addWidget(self.clear_zone_button)
        drow.addStretch(1)
        dzl.addLayout(drow)
        self.drawn_words = label("", "muted")
        dzl.addWidget(self.drawn_words)
        al.addWidget(self.drawn_box)

        self.quarters_box = QWidget()
        qbl = QVBoxLayout(self.quarters_box)
        qbl.setContentsMargins(0, 0, 0, 0)
        qbl.setSpacing(10)
        qbl.addWidget(label("Which quarters are open?", "sectionTitle"))
        self.quarters_group = QButtonGroup(self)
        self.quarters_h = QRadioButton("The quarters on the left and right")
        self.quarters_v = QRadioButton("The quarters at the top and bottom")
        for b in (self.quarters_h, self.quarters_v):
            self.quarters_group.addButton(b)
            qbl.addWidget(b)
        self.quarters_h.setChecked(True)
        qbl.addWidget(label("Open quarters are drawn orange, closed quarters blue. If the ring is turned, "
                            "these mean the quarters nearest to left and right, or to top and bottom.", "muted"))
        al.addWidget(self.quarters_box)

        self.pool_box = QWidget()
        pbl = QVBoxLayout(self.pool_box)
        pbl.setContentsMargins(0, 0, 0, 0)
        pbl.setSpacing(6)
        self.pool_fields: dict[str, QDoubleSpinBox] = {}
        for field, title, (low, high), hint in POOL_FIELDS:
            pbl.addSpacing(6)
            pbl.addWidget(label(title, "sectionTitle"))
            box = QDoubleSpinBox()
            box.setRange(low, high)
            box.setDecimals(1)
            box.setSingleStep(1.0)
            box.setSuffix(" cm")
            box.valueChanged.connect(lambda _: self._fields_changed())
            prow = QHBoxLayout()
            prow.addWidget(box)
            prow.addStretch(1)
            pbl.addLayout(prow)
            pbl.addWidget(label(hint, "muted"))
            self.pool_fields[field] = box

        self.size_title = label("Real arm length", "sectionTitle")
        al.addWidget(self.size_title)
        lr = QHBoxLayout()
        self.arm_cm = QDoubleSpinBox()
        self.arm_cm.setRange(0.0, 400.0)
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
        al.addWidget(self.pool_box)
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
        self.quarters_group.buttonToggled.connect(lambda *_: self._fields_changed())
        self.centre_pct.valueChanged.connect(lambda _: self._fields_changed())
        self.arm_cm.valueChanged.connect(lambda _: self._fields_changed())
        self.count.valueChanged.connect(self._count_changed)

    # ------------------------------------------------------------------ video
    def refresh(self) -> None:
        self._show_kind()
        self.chooser.set_items([(v.key, v.name) for v in self.session.good_videos])
        self.chooser_hint.setVisible(len(self.session.good_videos) > 1)
        self.chooser_hint.setText(CHOOSER_HINT[self.session.has_compartments])
        if self.chooser.key() != self._key:
            self._open_video()
        self._show_fit()
        self._check_camera()

    def _open_video(self) -> None:
        key = self.chooser.key()
        entry = self.session.video(key) if key else None
        if entry is None or entry.index is None or key == self._key:
            return
        self._key = key
        self._show_paired_side()
        if self.decoder is not None:
            self.decoder.stop()
        self.decoder = FrameDecoder(entry.path, entry.index, self)
        self.decoder.frame_ready.connect(self._show_frame)
        self.decoder.start()
        self._check_camera()
        n = entry.index.n_frames
        self.slider.blockSignals(True)
        self.slider.setRange(0, n - 1)
        self.slider.setValue(min(int(n * (0.5 if self.session.has_compartments else 0.1)), n - 1))
        self.slider.blockSignals(False)
        self._frame_changed(self.slider.value())

    # ------------------------------------------------------------------ camera check
    def _check_camera(self) -> None:
        """The maze is drawn on the video on show: compare the other videos with it (off the
        window's thread) and say whether the camera or maze moved."""
        session = self.session
        # one fixed reference (the first video), so flipping through the videos to check the fit
        # does not compare them all again each time
        ref = session.camera_reference
        good = [v.key for v in session.good_videos]
        key = ref if ref in good else (good[0] if good else None)
        if key is None or session.video(key) is None:
            self._show_camera()
            return
        if key != session.camera_reference:
            self._camera_failed.clear()
        session.set_camera_reference(key)
        todo = [v for v in session.videos_to_compare() if v.key not in self._camera_failed]
        if todo and self._camera_running != key:
            self._camera_running = key
            paths = [(v.key, v.path) for v in todo]
            reference = session.video(key).path

            def work():
                from vole.batch import camera_check, empty_picture

                picture = empty_picture(reference)
                done, failed = [], []
                for k, path in paths:
                    try:
                        done.append((k, camera_check(picture, path)))
                    except Exception:  # noqa: BLE001 - one unreadable video must not stop the others
                        failed.append(k)
                return done, failed

            def finished(result) -> None:  # noqa: ANN001
                done, failed = result
                if self._camera_running == key:
                    self._camera_running = None
                if session.camera_reference == key:  # not a stale answer for an earlier video
                    for k, check in done:
                        session.set_camera_check(k, check)
                    self._camera_failed.update(failed)
                    if any(v.key not in self._camera_failed for v in session.videos_to_compare()):
                        self._check_camera()  # videos were added meanwhile
                        return
                    self._show_camera()
                else:
                    self._check_camera()  # the reference changed meanwhile: compare with the new one

            def failed(exc: BaseException, _tb: str) -> None:
                if self._camera_running == key:
                    self._camera_running = None
                if session.camera_reference == key:
                    self._camera_failed.update(k for k, _ in paths)
                self._show_camera()

            run_in_thread(work, finished, failed)
        self._show_camera()

    def _show_camera(self) -> None:
        session = self.session
        videos = session.good_videos
        self.camera_box.setVisible(len(videos) > 1)
        if len(videos) < 2:
            return
        self.camera_warning.setVisible(False)
        if self._camera_running is not None and self._camera_running == session.camera_reference:
            self.camera_words.setText(COMPARING)
            return
        moved = session.moved_videos()
        unchecked = [v for v in session.videos_to_compare() if v.key in self._camera_failed]
        if moved:
            self.camera_words.setText("")
            lines = [f"{v.name}: {c.words}" for v, c in moved]
            self.camera_warning.setText("\n".join(lines) + "\n" + MOVED_ADVICE)
            self.camera_warning.setVisible(True)
            self.camera_words.setVisible(False)
            return
        self.camera_words.setVisible(True)
        text = same_place_words(len(videos))
        if unchecked:
            names = ", ".join(v.name for v in unchecked)
            text = (f"No video was found to have moved, but these could not be compared: {names}. "
                    "Look at them with the selector above.")
        self.camera_words.setText(text)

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
        self.intro.setText(self.session.assay.arena_words or INTRO[kind])
        self.how_text.setText(HOW_TO[kind])
        self.length_hint.setText(LENGTH_HINT.get(kind, ""))
        self.arms_card.setVisible(kind != "compartments")
        self.compartments_card.setVisible(kind == "compartments")
        self.open_box.setVisible(kind == "plus_maze")
        self.letters_box.setVisible(kind == "y_maze")
        self.centre_box.setVisible(kind == "open_field")
        self.dark_box.setVisible(kind == "light_dark")
        self.quarters_box.setVisible(kind == "zero_maze")
        self.cpp_box.setVisible(kind == "place_preference")
        self.barnes_box.setVisible(kind == "barnes_maze")
        self.drawn_box.setVisible(kind == "custom")
        self.pool_box.setVisible(kind == "water_maze")
        self.size_title.setText(SIZE_TITLE.get(kind, ""))
        fit = self.session.fit
        zones = tuple(fit.zone_names) if kind == "custom" and getattr(fit, "kind", "") == "custom" else ()
        if self._legend_kind != (kind, zones):
            while self.legend_box.count():
                w = self.legend_box.takeAt(0).widget()
                if w is not None:
                    w.deleteLater()
            self.legend_box.addWidget(zone_legend(kind, [*zones, "elsewhere"]) if kind == "custom"
                                      else zone_legend(kind))
            self._legend_kind = (kind, zones)

    def _show_fit(self) -> None:
        fit = self.session.fit
        self.editor.set_fit(fit)
        if fit is None:
            return
        quiet = (self.open_h, self.open_v, self.arm_cm, self.count, self.quarters_h, self.quarters_v,
                 self.centre_pct, self.target_zone, *self.pool_fields.values())
        for w in quiet:
            w.blockSignals(True)
        if fit.kind == "plus_maze":
            (self.open_h if fit.open_axis == "horizontal" else self.open_v).setChecked(True)
        if fit.kind == "zero_maze":
            (self.quarters_h if fit.open_axis == "horizontal" else self.quarters_v).setChecked(True)
        if fit.kind == "open_field":
            self.centre_pct.setValue(int(round(100 * fit.centre_share)))
        if fit.kind == "water_maze":
            for field, box in self.pool_fields.items():
                box.setValue(getattr(fit, field))
        if fit.kind == "barnes_maze":
            self.target_zone.setValue(fit.target_zone_cm)
        if fit.kind == "place_preference":
            self.cpp_count_group.blockSignals(True)
            (self.cpp_three if fit.compartments == 3 else self.cpp_two).setChecked(True)
            self.cpp_count_group.blockSignals(False)
        if fit.kind == "compartments":
            self.count.setValue(fit.n)
        else:
            self.arm_cm.setValue(getattr(fit, REAL_SIZE_FIELD[fit.kind]) or 0.0)
        for w in quiet:
            w.blockSignals(False)
        self._show_dark_side()
        self._show_paired_side()
        self._update_status()

    def _fit_dragged(self) -> None:
        if self.session.fit is not None:
            self.session.set_fit(self.session.fit)
        self._show_dark_side()
        self._update_status()

    def _count_changed(self, n: int) -> None:
        fit = self.session.fit
        if fit is None or fit.kind != "compartments":
            return
        fit.set_count(n)
        self.session.set_fit(fit)
        self.editor.update()
        self._update_status()

    def _fields_changed(self) -> None:
        fit = self.session.fit
        if fit is None or fit.kind == "compartments":
            return
        if fit.kind == "plus_maze":
            fit.open_axis = "horizontal" if self.open_h.isChecked() else "vertical"
        if fit.kind == "zero_maze":
            fit.open_axis = "horizontal" if self.quarters_h.isChecked() else "vertical"
        if fit.kind == "open_field":
            fit.centre_share = self.centre_pct.value() / 100.0
        if fit.kind == "water_maze":
            for field, box in self.pool_fields.items():
                setattr(fit, field, box.value())
        if fit.kind == "barnes_maze":
            fit.target_zone_cm = self.target_zone.value()
        setattr(fit, REAL_SIZE_FIELD[fit.kind], self.arm_cm.value() or None)
        self.session.set_fit(fit)
        self.editor.update()
        self._update_status()

    def _update_status(self) -> None:
        fit = self.session.fit
        ppc = fit.px_per_cm if fit else None
        if fit is not None and fit.kind == "compartments":
            self.status.setText("When each compartment holds one mouse in every video, continue.")
            self.next_button.setEnabled(True)
            return
        if fit is not None and fit.kind == "custom":
            self._update_custom_status(fit, ppc)
            return
        words = SIZE_WORDS.get(fit.kind, "the real size") if fit is not None else "the real size"
        if ppc:
            on_screen = SCALE_WORDS[fit.kind].format(px=scale_px(fit))
            self.scale_label.setText(f"Scale: <b>{ppc:.2f} pixels per cm</b> ({on_screen})")
            self.status.setText("When the shape sits on the floor in every video, continue.")
        else:
            self.scale_label.setText(f"Enter {words} to set the scale.")
            self.status.setText(f"Enter {words} to continue.")
        self.next_button.setEnabled(bool(ppc))

    # ------------------------------------------------------------------ drawn zones
    @staticmethod
    def _drawn_rows(fit) -> list[tuple[str, str]]:  # noqa: ANN001 - a CustomFit
        """(zone, words) for each row of What to draw: the whole floor first, then each zone."""
        return [("elsewhere", "Whole floor"), *((z, theme.zone_words(z)) for z in fit.zone_names)]

    def _show_drawn(self) -> None:
        """The list of what to draw, each row marked drawn or not, the selected zone's row current."""
        fit = self.session.fit
        if fit is None or fit.kind != "custom":
            return
        colours = theme.custom_zone_colours(fit.zone_names)
        rows = self._drawn_rows(fit)
        self.drawn_list.blockSignals(True)
        self.drawn_list.clear()
        for zone, words in rows:
            n = len(fit.floor if zone == "elsewhere" else fit.zones.get(zone, []))
            if n >= 3:
                text = f"✓  {words}: drawn, {n} corners"
            elif n == 0:
                text = f"○  {words}: not drawn yet"
            else:
                text = f"○  {words}: {n} corner{'s' * (n > 1)}, needs at least 3"
            pix = QPixmap(14, 14)
            pix.fill(QColor(colours[zone]))
            item = QListWidgetItem(QIcon(pix), text)
            item.setToolTip("The outline of the whole floor, where the walls meet it" if zone == "elsewhere" else
                            f"The zone {words}")
            self.drawn_list.addItem(item)
        names = [z for z, _ in rows]
        if fit.selected in names:
            self.drawn_list.setCurrentRow(names.index(fit.selected))
        self.drawn_list.blockSignals(False)
        self.drawn_list.setFixedHeight(min(len(rows), 8) * 24 + 8)
        sel = fit.selected
        n_sel = len(fit.floor if sel == "elsewhere" else fit.zones.get(sel, [])) if sel else 0
        self.undo_corner_button.setEnabled(n_sel > 0)
        self.clear_zone_button.setEnabled(n_sel > 0)
        if not sel:
            self.drawn_words.setText("Pick a row to draw it.")
        else:
            what = "the whole floor" if sel == "elsewhere" else theme.zone_words(sel)
            self.drawn_words.setText(f"Clicks on the picture add corners to <b>{what}</b>.")

    def _drawn_row_changed(self, row: int) -> None:
        fit = self.session.fit
        if fit is None or fit.kind != "custom" or row < 0:
            return
        rows = self._drawn_rows(fit)
        if row < len(rows):
            fit.selected = rows[row][0]
            self.editor.update()
            self._show_drawn()

    def undo_corner(self) -> None:
        """Take away the last corner of the selected zone."""
        fit = self.session.fit
        if fit is not None and fit.kind == "custom" and fit.selected:
            fit.undo_point()
            self.session.set_fit(fit)
            self.editor.update()
            self._update_status()

    def clear_zone(self) -> None:
        """Take away every corner of the selected zone, to draw it again."""
        fit = self.session.fit
        if fit is not None and fit.kind == "custom" and fit.selected:
            fit.clear()
            self.session.set_fit(fit)
            self.editor.update()
            self._update_status()

    def _update_custom_status(self, fit, ppc) -> None:  # noqa: ANN001
        self._show_drawn()
        missing = fit.missing()
        if ppc:
            on_screen = SCALE_WORDS["custom"].format(px=scale_px(fit))
            self.scale_label.setText(f"Scale: <b>{ppc:.2f} pixels per cm</b> ({on_screen})")
        else:
            self.scale_label.setText(f"Enter {SIZE_WORDS['custom']} to set the scale.")
        if missing:
            words = ["the whole floor" if z == "elsewhere" else theme.zone_words(z) for z in missing]
            self.status.setText("Still to draw: " + ", ".join(words) + "." + ("" if ppc else
                                f" Then enter {SIZE_WORDS['custom']}."))
        elif not ppc:
            self.status.setText(f"Enter {SIZE_WORDS['custom']} to continue.")
        else:
            self.status.setText("When the zones sit where they should in every video, continue.")
        off = fit.outside_floor()
        if off and not missing:
            words = ", ".join(f"{theme.zone_words(z)} ({100 * s:.0f}% of it)" for z, s in off.items())
            self.status.setText(self.status.text() + f" Part of a zone lies off the floor: {words}. The animal "
                                "is only looked for on the floor, so that part can never be visited; move the "
                                "corner if it is misplaced.")
        self.next_button.setEnabled(not missing and bool(ppc))

    def _cpp_count_changed(self) -> None:
        fit = self.session.fit
        if fit is None or fit.kind != "place_preference":
            return
        n = 3 if self.cpp_three.isChecked() else 2
        if fit.compartments != n:
            fit.set_compartments(n)
            self.session.set_fit(fit)
            self.editor.update()
            self._update_status()

    def _paired_side_changed(self) -> None:
        if not self._key or self.session.arena_kind != "place_preference":
            return
        side = "left" if self.cpp_left.isChecked() else "right" if self.cpp_right.isChecked() else ""
        self.session.set_paired_side(self._key, side)
        self._show_paired_side()

    def _show_paired_side(self) -> None:
        """The paired side of the video on screen, and for how many videos one is given."""
        if self.session.arena_kind != "place_preference":
            return
        entry = self.session.video(self._key) if self._key else None
        side = entry.paired_side if entry is not None else ""
        self.cpp_side_group.blockSignals(True)
        {"left": self.cpp_left, "right": self.cpp_right}.get(side, self.cpp_none).setChecked(True)
        self.cpp_side_group.blockSignals(False)
        n, given = len(self.session.good_videos), self.session.paired_sides_given()
        if n == 1:
            self.cpp_words.setText("Given for this video." if given else "Not given yet.")
        else:
            self.cpp_words.setText(f"Given for {given} of {n} videos." if given else
                                   f"Not given yet for any of the {n} videos.")

    def _show_dark_side(self) -> None:
        fit = self.session.fit
        if fit is not None and fit.kind == "light_dark":
            self.dark_words.setText(f"Now: the dark compartment is on the <b>{fit.dark_side}</b>, "
                                    f"{100 * fit.dark_share:.0f}% of the box's length.")

    def swap_dark(self) -> None:
        """Light and dark change sides; the wall between them stays where it is."""
        fit = self.session.fit
        if fit is not None and fit.kind == "light_dark":
            fit.swap_sides()
            self.session.set_fit(fit)
            self.editor.update()
            self._show_dark_side()
            self._update_status()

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
