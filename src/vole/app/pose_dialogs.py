"""Pose mode on the Run step: points from DeepLabCut or SLEAP for one video instead of the tracker,
and the words that say what a pose model is."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
)

from vole.pose.general import unseen_lab_words

from .session import Session
from .widgets import (
    NumberBox,
    card,
    label,
)

FILE_FILTER = "DeepLabCut results (*.csv);;SLEAP analysis files (*.h5 *.hdf5);;All files (*)"
INTRO = ("Use the points another program found on this video instead of Vole's own tracking. "
         "DeepLabCut: choose its results .csv (its .h5 cannot be read). SLEAP: export an analysis "
         "file (File > Export Analysis HDF5) and choose that .h5; a .slp cannot be read.")
NONE = "none"
CHOOSE = "Choose a point…"
# what the user's point is used for, in the order shown
ROLES = (("body_centre", "Body centre (needed)"), ("nose", "Nose"), ("tail_base", "Tail base"))


def model_words(card_: dict | None) -> str:
    """One line saying what a pose model is: points, frames, error on frames it never saw."""
    if not card_:
        return ""
    points = (card_.get("skeleton") or {}).get("points") or []
    trained = card_.get("trained") or {}
    words = f"{len(points)} point{'s' if len(points) != 1 else ''}"
    adapted = card_.get("adapted")
    if adapted:
        n = len(adapted.get("videos") or [])
        return (words + f", the general model adapted to {'this video' if n == 1 else f'these {n} videos'} on "
                f"{int(adapted.get('frames_kept', 0))} frames it was sure of, without labels. Measured on two "
                "laboratories: the nose, ears and tail base became as good as with ten hand-labelled frames; "
                "the other body points do not improve.")
    if trained.get("frames"):
        words += f", trained on {int(trained['frames'])} frames"
    steps, planned = trained.get("steps"), trained.get("steps_planned")
    if steps and planned and int(steps) < int(planned):
        words += f" (stopped after {int(steps)} of {int(planned)} steps)"
    err = ((card_.get("held_out_error") or {}).get("all") or {})
    if err.get("n") and err.get("mean_px") is not None:
        words += f", error on labelled frames kept aside from training: {float(err['mean_px']):.1f} px"
        if err.get("mean_pct_length") is not None:
            words += f" ({float(err['mean_pct_length']):.1f}% of the animal's length)"
    elif unseen_lab_words(card_.get("measured_error")):
        words += ", " + unseen_lab_words(card_.get("measured_error"))
    else:
        words += ", its error was not measured (too few frames were kept aside to test it)"
    return words + "."


class PointsFileDialog(QDialog):
    """Choose a DeepLabCut or SLEAP results file for one video, say which of its points is the body
    centre (and the nose and tail base), the likelihood cut-off and the frame offset; Apply hands
    the choices to ``Session.set_points_file`` and shows its notes."""

    def __init__(self, session: Session, key: str, parent=None,  # noqa: ANN001
                 also: dict[str, str | Path] | None = None) -> None:
        """``also``: more videos, each with its own results file, that take the same choices (a folder of
        results, or DeepLabCut just run on every video); ``key``'s file is shown to choose them."""
        super().__init__(parent)
        self.session, self.key = session, key
        self.also = {k: str(v) for k, v in (also or {}).items() if k != key}
        self.table = None
        self.notes: list[str] = []
        entry = session.video(key)
        self.setWindowTitle("Points from DeepLabCut or SLEAP")
        self.resize(640, 560)
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(10)
        more = (f" (and {len(self.also)} more video{'s' if len(self.also) != 1 else ''}, each with its own file: the "
                "choices below are used for all)") if self.also else ""
        root.addWidget(label(f"Video: {entry.name if entry else key}{more}", "sectionTitle"))
        root.addWidget(label(INTRO, "muted"))

        row = QHBoxLayout()
        self.file_edit = QLineEdit()
        self.file_edit.setReadOnly(True)
        self.file_edit.setPlaceholderText("No file chosen")
        row.addWidget(self.file_edit, 1)
        self.choose_button = QPushButton("Choose file…")
        self.choose_button.clicked.connect(self.choose_file)
        row.addWidget(self.choose_button)
        root.addLayout(row)
        self.found = label("", "muted")
        root.addWidget(self.found)
        self.problem = label("", "error")
        self.problem.setVisible(False)
        root.addWidget(self.problem)

        box, bl = card(margins=14)
        self.choices_box = box
        bl.addWidget(label("Which point is which", "sectionTitle"))
        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        self.combos: dict[str, QComboBox] = {}
        for r, (role, words) in enumerate(ROLES):
            grid.addWidget(label(words, "", wrap=False), r, 0)
            combo = QComboBox()
            combo.setMinimumWidth(220)
            combo.currentIndexChanged.connect(self._update)
            grid.addWidget(combo, r, 1)
            self.combos[role] = combo
        grid.setColumnStretch(2, 1)
        bl.addLayout(grid)
        bl.addWidget(label("Zone measures read the body centre: choose the point nearest the middle of the "
                           "animal's back (not a point on the arena).", "muted"))

        grid2 = QGridLayout()
        grid2.setHorizontalSpacing(12)
        grid2.addWidget(label("Leave out points scored below", "", wrap=False), 0, 0)
        self.min_score = NumberBox()
        self.min_score.setRange(0.0, 1.0)
        self.min_score.setSingleStep(0.05)
        self.min_score.setDecimals(2)
        self.min_score.setValue(0.6)
        grid2.addWidget(self.min_score, 0, 1)
        grid2.addWidget(label("the program's own likelihood; DeepLabCut's default is 0.6", "muted"), 0, 2)
        grid2.addWidget(label("Frame offset", "", wrap=False), 1, 0)
        self.offset = QSpinBox()
        self.offset.setRange(-1000, 1000)
        grid2.addWidget(self.offset, 1, 1)
        self.suggest_button = QPushButton("Suggest")
        self.suggest_button.clicked.connect(self.suggest)
        grid2.addWidget(self.suggest_button, 1, 2, Qt.AlignmentFlag.AlignLeft)
        grid2.setColumnStretch(2, 1)
        bl.addLayout(grid2)
        self.offset_words = label("", "muted")
        bl.addWidget(self.offset_words)
        root.addWidget(box)

        self.notes_label = label("", "muted")
        root.addWidget(self.notes_label)
        root.addStretch(1)
        buttons = QHBoxLayout()
        self.status = label("", "muted")
        buttons.addWidget(self.status, 1)
        self.close_button = QPushButton("Cancel")
        self.close_button.clicked.connect(self.reject)
        self.apply_button = QPushButton("Use these points")
        self.apply_button.setObjectName("primary")
        self.apply_button.clicked.connect(self.apply)
        buttons.addWidget(self.close_button)
        buttons.addWidget(self.apply_button)
        root.addLayout(buttons)

        if entry is not None and entry.points_file:
            self.load_file(entry.points_file, entry.points_options)
        self._update()

    # ------------------------------------------------------------------ the file
    def choose_file(self) -> None:
        start = str(Path(self.file_edit.text()).parent) if self.file_edit.text() else ""
        path, _ = QFileDialog.getOpenFileName(self, "DeepLabCut or SLEAP results", start, FILE_FILTER)
        if path:
            self.load_file(path)

    def load_file(self, path: str | Path, options: dict | None = None) -> bool:
        """Read the file and fill the choices (``options``: earlier choices to show). False, with the
        reason shown, if it cannot be read."""
        from vole.pose.importers import ImportProblem, guess_standard_points

        self.file_edit.setText(str(path))
        self.notes = []
        self.notes_label.setText("")
        try:
            table = self.session.read_points_file(path)
        except ImportProblem as exc:
            self._refuse(str(exc))
            return False
        except (OSError, ValueError, KeyError) as exc:
            self._refuse(f"{Path(path).name} could not be read as DeepLabCut or SLEAP results ({exc}).")
            return False
        self.table = table
        self.problem.setVisible(False)
        animals = (f", {len(table.individuals)} animals ({', '.join(table.individuals)}); the first is used"
                   if len(table.individuals) > 1 else "")
        self.found.setText(f"{table.source} results, {table.n_rows} frames{animals}. Points in the file: "
                           f"{', '.join(table.points)}.")
        options = options or {}
        guessed = guess_standard_points(table.points)
        if guessed.get("body_centre", "").lower() in ("centre", "center"):
            guessed.pop("body_centre")  # in Sturman et al.'s files "centre" is the arena's centre
        chosen = {**guessed, **(options.get("mapping") or {})}
        for role, combo in self.combos.items():
            combo.blockSignals(True)
            combo.clear()
            combo.addItem(CHOOSE if role == "body_centre" else NONE, "")
            for p in table.points:
                combo.addItem(p, p)
            i = combo.findData(chosen.get(role, ""))
            combo.setCurrentIndex(max(i, 0))
            combo.blockSignals(False)
        self.min_score.setValue(float(options.get("min_score", 0.6)))
        self.offset.setValue(int(options.get("frame_offset", 0)))
        self._update()
        return True

    def _refuse(self, words: str) -> None:
        self.table = None
        self.found.setText("")
        self.problem.setText(words)
        self.problem.setVisible(True)
        for combo in self.combos.values():
            combo.clear()
        self._update()

    # ------------------------------------------------------------------ choices
    def options(self) -> dict:
        mapping = {role: c.currentData() for role, c in self.combos.items() if c.currentData()}
        return {"mapping": mapping, "min_score": round(float(self.min_score.value()), 3),
                "frame_offset": int(self.offset.value())}

    def _can_suggest(self) -> bool:
        r = self.session.results.get(self.key)
        return (self.table is not None and r is not None and r.tracks is not None
                and not str(r.tracks.attrs.get("tracker", "")).startswith("import:"))

    def suggest(self) -> None:
        from vole.pose.importers import ImportProblem

        point = self.combos["body_centre"].currentData()
        if not self._can_suggest() or not point:
            return
        try:
            got = self.session.suggest_points_offset(self.key, self.file_edit.text(), point)
        except ImportProblem as exc:
            self.offset_words.setText(str(exc))
            return
        if got is None:
            return
        best, scores = got
        self.offset.setValue(best)
        self.offset_words.setText(
            f"Suggested offset {best:+d}: there the file's {point} lies {scores[best]:.1f} px from Vole's "
            f"tracking (median; {scores.get(0, float('nan')):.1f} px with no offset).")

    def _update(self) -> None:
        ok = self.table is not None and bool(self.combos["body_centre"].currentData())
        self.choices_box.setEnabled(self.table is not None)
        self.apply_button.setEnabled(ok)
        can = self._can_suggest()
        self.suggest_button.setEnabled(can and bool(self.combos["body_centre"].currentData()))
        if not can and not self.offset_words.text().startswith("Suggested"):
            self.offset_words.setText(
                "The program's first row is usually the video's first frame (offset 0). Once the video has "
                "been analysed with Vole's own tracking, Vole can suggest the offset.")
        elif can and not self.offset_words.text().startswith("Suggested"):
            self.offset_words.setText("Suggest compares the file's body centre with Vole's tracking of this "
                                      "video at offsets from -10 to +10 frames.")
        if self.table is not None and not self.combos["body_centre"].currentData():
            self.status.setText("Choose which point is the body centre.")
        else:
            self.status.setText("")

    def apply(self) -> bool:
        """Hand the choices to the session; show its notes, or its refusal in words."""
        from vole.pose.importers import ImportProblem

        if self.table is None:
            return False
        try:
            self.notes = self.session.set_points_file(self.key, self.file_edit.text(), self.options())
        except (ImportProblem, ValueError) as exc:
            self.problem.setText(str(exc))
            self.problem.setVisible(True)
            return False
        if self.also:
            problems = self.session.set_points_for_videos(self.also, self.options())
            names = {k: (self.session.video(k).name if self.session.video(k) else k) for k in problems}
            took = len(self.also) - len(problems)
            self.notes = list(self.notes) + [f"The same choices were used for {took} more video{'s' if took != 1 else ''}."]
            self.notes += [f"{names[k]}: {why}" for k, why in problems.items()]
        self.problem.setVisible(False)
        self.notes_label.setText("\n".join(self.notes))
        self.status.setText("These points will be used for this video. Press Start to analyse it.")
        self.close_button.setText("Close")
        self.apply_button.setEnabled(False)
        if not self.notes:
            self.accept()
        return True
