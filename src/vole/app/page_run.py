"""Step 5: analyse every video, each in its own worker process, as a batch kept in the results
folder (it can be paused, and carries on after the window is closed or the computer restarts)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtWidgets import (
    QButtonGroup,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QVBoxLayout,
    QWidget,
)

from vole.pose.importers import ImportProblem

from .batch_runner import BatchRunner
from .jobs import Job
from .pose_dialogs import PointsFileDialog, model_words
from .session import REVIEW, Session
from .threads import run_in_thread
from .widgets import Page, card, label

STATUS_WORDS = {"waiting": "Waiting", "running": "Analysing", "done": "Done",
                "cancelled": "Stopped (kept in the queue)", "error": "Could not be analysed"}

OUTLINE, GENERAL, OWN = "outline", "general", "own"
REMOTE_WORDS = ("This folder is on a network drive or in a folder kept in step by a cloud service (OneDrive, "
                "Dropbox...). Analysing works, but more slowly, and the record of the queue is less safe there "
                "if two computers use it. A folder on this computer is better; copy the results afterwards.")

CHOICE_WORDS = {
    OUTLINE: ("Outline only (Vole's own tracking)",
              "The body centre, the nose and the outline, from the animal's shape. Fast; enough for tests scored by "
              "where the body is (mazes, open field, boxes, swim and tail suspension)."),
    GENERAL: ("Vole's general mouse model",
              "A pose model that comes with Vole, trained on mice from many laboratories (19 sources). {points}. "
              "For tests scored with the nose, head dips, rearing, posture and gait, and what two animals do "
              "together. Takes about as long again as the tracking; check it on your videos."),
    OWN: ("A pose model of your own",
          "A model you trained in Vole on frames of your own videos (or were given): an .onnx file with its .json "
          "beside it."),
}


def hardware_words(gpu: str = "") -> str:
    """What this computer gives the analysis, in one or two lines (``gpu``: where pose models run)."""
    from vole.machine import available_memory_gb, cpu_threads
    from vole.tracking import OPENCV_THREADS_MAX

    from .runner import default_workers

    threads, free = cpu_threads(), available_memory_gb()
    n = default_workers()
    memory = f", {free:.0f} GB of memory free" if free is not None else ""
    return (f"This computer: {threads} processor threads{memory}; up to {n} video{'s' if n != 1 else ''} analysed "
            f"at a time, each with up to {min(OPENCV_THREADS_MAX, threads)} threads." + (f" {gpu}" if gpu else ""))


def _colour_words(s) -> str:  # noqa: ANN001
    """How the animals differ from the floor, in words."""
    if s.polarity == "both":
        return "Some mice are darker and some lighter than the floor."
    who = "The mice are" if s.is_social else "The animal is"
    return f"{who} {'darker' if s.polarity == 'dark' else 'lighter'} than the floor."


OUTDATED = ("The arena, the animal's settings or the points changed while this video was being analysed, so its result was "
            "not taken. Start again to analyse it with the settings as they are now.")


class RunPage(Page):
    def __init__(self, session: Session, runner: Any = None) -> None:
        super().__init__("Run", "Analyse every video. Each video is analysed separately, so a problem with "
                                "one does not stop the others. You can keep using the window meanwhile, "
                                "stop, or close it: the videos not yet analysed are kept in the results "
                                "folder and analysed when you continue.")
        self.session = session
        self.runner = runner or BatchRunner(parent=self)
        self.runner.progress.connect(self._progress)
        self._stages: dict[str, str] = {}  # what each video's analysis is doing now, in words
        if hasattr(self.runner, "stage"):
            self.runner.stage.connect(self._stage)
        self.runner.done.connect(self._done)
        self.runner.failed.connect(self._failed)
        self.runner.cancelled.connect(self._cancelled)
        self.runner.all_finished.connect(self._all_finished)
        self.rows: dict[str, tuple] = {}
        self._loading = 0

        where, wl = card()
        wl.addWidget(label("Where to save the results", "sectionTitle"))
        row = QHBoxLayout()
        self.folder = QLineEdit()
        self.folder.setReadOnly(True)
        row.addWidget(self.folder, 1)
        self.choose = QPushButton("Choose…")
        self.choose.clicked.connect(self.choose_folder)
        row.addWidget(self.choose)
        wl.addLayout(row)
        self.settings_words = label("", "muted")
        wl.addWidget(self.settings_words)
        self.identity_words = label("", "muted")
        self.identity_words.setVisible(False)
        wl.addWidget(self.identity_words)
        self.remote_words = label(REMOTE_WORDS, "warning")
        self.remote_words.setVisible(False)
        wl.addWidget(self.remote_words)
        self.body_layout.addWidget(where)

        pose, ql = card()
        ql.addWidget(label("How the animal's points are found", "sectionTitle"))
        from vole.pose.general import general_model_path

        # one choice, each with what it gives and costs; the test's recommendation is marked
        self.choice_group = QButtonGroup(self)
        self.choice_buttons: dict[str, QRadioButton] = {}
        self.choice_texts: dict[str, object] = {}
        self.choice_rows: dict[str, QWidget] = {}
        from vole.pose.general import general_points, points_in_words

        found = points_in_words(general_points()) or "It finds the nose, ears, body and tail base"
        for which, (title, words) in CHOICE_WORDS.items():
            words = words.replace("{points}", found[0].upper() + found[1:])
            row_w = QWidget()
            rl = QVBoxLayout(row_w)
            rl.setContentsMargins(0, 2, 0, 2)
            rl.setSpacing(2)
            b = QRadioButton(title)
            self.choice_group.addButton(b)
            b.clicked.connect(lambda _=False, w=which: self.set_choice(w))
            rl.addWidget(b)
            text = label(words, "muted")
            text.setContentsMargins(26, 0, 0, 0)
            rl.addWidget(text)
            self.choice_buttons[which], self.choice_texts[which], self.choice_rows[which] = b, text, row_w
            ql.addWidget(row_w)
        self.choice_rows[GENERAL].setVisible(general_model_path() is not None)
        own = QHBoxLayout()
        own.setContentsMargins(26, 0, 0, 0)
        self.add_model_button = QPushButton("Choose a model file…")
        self.add_model_button.setToolTip("A model trained in Vole (an .onnx file with its .json beside it)")
        self.add_model_button.clicked.connect(self.choose_model)
        self.label_button = QPushButton("Label frames and train a model…")
        self.label_button.setToolTip("Mark the points on frames of your videos; Vole trains a model on them")
        self.label_button.clicked.connect(self.open_labelling)
        own.addWidget(self.add_model_button)
        own.addWidget(self.label_button)
        own.addStretch(1)
        self.choice_rows[OWN].layout().addLayout(own)
        self.remove_model_button = QPushButton("Remove the model")  # kept for scripts: same as "Outline only"
        self.remove_model_button.clicked.connect(lambda: self.set_model(None))
        self.remove_model_button.setVisible(False)
        self.pose_words = label("", "muted")
        ql.addWidget(self.pose_words)
        self.pose_problem = label("", "error")
        self.pose_problem.setVisible(False)
        ql.addWidget(self.pose_problem)
        # "adapt to these videos": the model taught on its own surest guesses on the analysed videos
        adapt_row = QHBoxLayout()
        self.adapt_button = QPushButton("Adapt the model to these videos")
        self.adapt_button.setToolTip("Train the pose model a few minutes further on its own surest guesses on "
                                     "your analysed videos (no labelling); then analyse them again with it")
        self.adapt_button.clicked.connect(self.adapt)
        self.adapt_cancel = QPushButton("Stop adapting")
        self.adapt_cancel.clicked.connect(self.cancel_adapting)
        adapt_row.addWidget(self.adapt_button)
        adapt_row.addWidget(self.adapt_cancel)
        adapt_row.addStretch(1)
        ql.addLayout(adapt_row)
        self.adapt_words = label("", "muted")
        ql.addWidget(self.adapt_words)
        from vole.pose.adapt import adapt_job

        from .label_frames import TrainRunner

        self.adapter = TrainRunner(self, target=adapt_job)
        self.adapter.progress.connect(self._adapt_progress)
        self.adapter.done.connect(self._adapt_done)
        self.adapter.failed.connect(self._adapt_failed)
        self._adapt_started = 0.0
        self._adapt_first: tuple[int, float] | None = None  # first training step seen, and when
        self._adapt_said = ""  # the last adapting's outcome, shown until the model or the results change
        self._gpu_device: str | None = None  # found out off the window's thread (_show_hardware)
        ql.addWidget(label("Points from DeepLabCut or SLEAP instead: per video below (Points from a file), for "
                           "every video from a folder of results, or let Vole run your DeepLabCut.", "muted"))
        other = QHBoxLayout()
        self.folder_points_button = QPushButton("Points from a folder of results…")
        self.folder_points_button.setToolTip("A folder of DeepLabCut or SLEAP results: each video takes the file whose "
                                             "name starts with the video's name")
        self.folder_points_button.clicked.connect(self.choose_points_folder)
        self.dlc_button = QPushButton("Run DeepLabCut…")
        self.dlc_button.setToolTip("Run your own DeepLabCut installation on every video: your trained project, or "
                                   "DeepLabCut's pretrained mouse model")
        self.dlc_button.clicked.connect(self.open_deeplabcut)
        other.addWidget(self.folder_points_button)
        other.addWidget(self.dlc_button)
        other.addStretch(1)
        ql.addLayout(other)
        self._cards: dict[str, dict] = {}  # pose model path -> its card
        self._asked: dict[str, str] = {}  # video -> the tracking settings its analysis was started with
        self.label_window = None
        self.point_rows: dict[str, tuple] = {}

        prog, pl = card()
        head = QHBoxLayout()
        head.addWidget(label("Videos", "sectionTitle"), 1)
        self.start_button = QPushButton("Start")
        self.start_button.setObjectName("primary")
        self.start_button.clicked.connect(self.start)
        self.cancel_button = QPushButton("Stop")
        self.cancel_button.setToolTip("Stop the analysis. Finished videos are kept; the others wait in the queue, "
                                      "and you can change the settings or the pose model before starting again.")
        self.cancel_button.clicked.connect(self.cancel)
        self.cancel_button.setEnabled(False)
        head.addWidget(self.cancel_button)
        head.addWidget(self.start_button)
        pl.addLayout(head)
        self.grid_holder = QWidget()
        self.grid = QGridLayout(self.grid_holder)
        self.grid.setContentsMargins(0, 4, 0, 0)
        self.grid.setHorizontalSpacing(14)
        self.grid.setVerticalSpacing(10)
        self.grid.setColumnStretch(1, 1)
        pl.addWidget(self.grid_holder)
        self.hardware = label(hardware_words(), "muted")
        pl.addWidget(self.hardware)
        self.body_layout.addWidget(prog)
        # the choice of points below Start, so Start is in view (a newcomer walkthrough found it hidden)
        self.body_layout.addWidget(pose)
        self.body_layout.addStretch(1)

        self.status = label("", "muted")
        self.bar.addWidget(self.status, 1)
        self.next_button = QPushButton("Continue")
        self.next_button.setObjectName("primary")
        self.bar.addWidget(self.next_button)
        session.changed.connect(self._session_changed)

    # ------------------------------------------------------------------ display
    def _remote_warning(self) -> None:
        from vole.machine import is_remote_path

        out = self.session.out_dir
        self.remote_words.setVisible(bool(out) and is_remote_path(out))

    def refresh(self) -> None:
        if self.session.out_dir is None:
            self.session.out_dir = self.session.default_out_dir()
        self.folder.setText(str(self.session.out_dir or ""))
        self._remote_warning()
        s = self.session
        if s.has_compartments:
            rule = s.immobility_rule
            self.settings_words.setText(
                f"{s.assay.title}, {s.duration_words(s.assay.placed)}, "
                f"{s.compartment_count()} compartment{'s' if s.compartment_count() != 1 else ''} per video. "
                f"A mouse counts as {s.assay.still} when less than {rule.threshold:g} of its body changes per "
                f"second (averaged over {rule.smooth_s:g} s, stretches of at least {rule.min_bout_s:g} s). "
                f"The mice are {'darker' if s.polarity == 'dark' else 'lighter'} than the background. "
                "Tracks, measures and a record of every setting are saved here.")
        else:
            self.settings_words.setText(
                f"{s.assay.title}, {s.duration_words()}. An entry counts "
                f"when {s.entry_rule_words()}. {_colour_words(s)} Tracks, measures and a record of every setting are saved here.")
        self.identity_words.setVisible(s.is_social)
        if s.is_social:
            from vole.identity.learn import status

            self.identity_words.setText(status()["words"])
        self._show_pose()
        self._build_rows()
        self._update()
        self._show_hardware()

    def _show_hardware(self) -> None:
        """The line about the computer; whether pose models run on the graphics card is found out once,
        off the window's thread (it loads PyTorch when the training add-on is there)."""
        gpu = getattr(self, "_gpu_words", None)
        self.hardware.setText(hardware_words(gpu or ""))
        if gpu is None and not getattr(self, "_gpu_asked", False):
            self._gpu_asked = True

            def work() -> tuple[str, str]:
                from vole.pose.gpu import device_name, gpu_words

                return gpu_words(), device_name()

            def done(found: tuple[str, str]) -> None:
                self._gpu_words, self._gpu_device = found
                self.hardware.setText(hardware_words(found[0]))
                self._show_adapt()

            run_in_thread(work, done, lambda *_: None)

    def _build_rows(self) -> None:
        while self.grid.count():
            w = self.grid.takeAt(0).widget()
            if w is not None:
                w.hide()  # hidden at once; deleted when the event loop next runs
                w.deleteLater()
        self.rows = {}
        self.point_rows = {}
        for r, v in enumerate(self.session.good_videos):
            name = label(v.name, "", wrap=False)
            bar = QProgressBar()
            bar.setRange(0, 1000)
            words = label("", "muted")
            words.setMinimumWidth(200)
            points = QPushButton("Points from a file…")
            points.setToolTip("Use points from DeepLabCut or SLEAP for this video instead of Vole's tracking")
            points.clicked.connect(lambda _c=False, k=v.key: self.open_points_dialog(k))
            self.grid.addWidget(name, 3 * r, 0)
            self.grid.addWidget(bar, 3 * r, 1)
            self.grid.addWidget(words, 3 * r, 2)
            self.grid.addWidget(points, 3 * r, 3)
            source = QWidget()
            sl = QHBoxLayout(source)
            sl.setContentsMargins(0, 0, 0, 0)
            source_words = label("", "muted")
            sl.addWidget(source_words, 1)
            track = QPushButton("Track it instead")
            track.clicked.connect(lambda _c=False, k=v.key: self.use_tracking(k))
            sl.addWidget(track)
            source.setVisible(False)
            self.grid.addWidget(source, 3 * r + 1, 0, 1, 4)
            detail = label("", "error")
            detail.setVisible(False)
            self.grid.addWidget(detail, 3 * r + 2, 0, 1, 4)
            self.rows[v.key] = (bar, words, detail)
            self.point_rows[v.key] = (points, source, source_words, track)
        self._update_rows()

    def _update_rows(self) -> None:
        for key, (bar, words, detail) in self.rows.items():
            r = self.session.results.get(key)
            status = r.status if r else "waiting"
            fraction = r.progress if r else 0.0
            bar.setValue(int(fraction * 1000))
            text = STATUS_WORDS[status]
            if status == "running":
                text = f"Analysing… {fraction * 100:.0f}%"
                if self._stages.get(key):
                    text += f" ({self._stages[key]})"
            if status == "done" and (r.analysis is None):
                text = "Computing the measures…"
            words.setText(text)
            said = r.message if r and status in ("error", "cancelled") else ""
            detail.setText(said)
            detail.setVisible(bool(said))
        for key, (button, source, source_words, _track) in self.point_rows.items():
            entry = self.session.video(key)
            imported = bool(entry is not None and entry.points_file)
            source.setVisible(imported)
            button.setText("Change the points file…" if imported else "Points from a file…")
            if imported:
                source_words.setText(self.points_words(key))

    def _update(self) -> None:
        busy = self.runner.busy or self._loading > 0
        self.start_button.setEnabled(not busy and bool(self.session.good_videos))
        self.cancel_button.setEnabled(self.runner.busy and not getattr(self.runner, "paused", False))
        self.choose.setEnabled(not busy)
        for w in (self.add_model_button, self.remove_model_button, self.label_button,
                  *self.choice_buttons.values()):
            w.setEnabled(not busy and not self.adapter.busy)
        self.start_button.setEnabled(self.start_button.isEnabled() and not self.adapter.busy)
        for button, _source, _words, track in self.point_rows.values():
            button.setEnabled(not busy)
            track.setEnabled(not busy)
        done = len(self.session.done_results())
        failed = sum(1 for r in self.session.results.values() if r.status == "error")
        left = len(self.session.unfinished_videos())
        reused = getattr(self.runner, "reused", 0)
        reused_words = (f" {reused} video{'s were' if reused != 1 else ' was'} already analysed with these "
                        "settings; the earlier results are used.") if reused and not busy else ""
        if busy and getattr(self.runner, "paused", False):
            self.status.setText("Stopping… the videos being analysed stop at their next frame.")
        elif busy and any(self._outdated(k) for k in self._asked if self.session.video(k) is not None
                          and self.session.result(k).status != "done"):
            self.status.setText("The arena or the animal's settings changed after Start. What is being analysed now used "
                                "the old ones and will not be taken: press Stop, then start again.")
        elif busy:
            self.status.setText("Analysing… The window stays usable. Stop keeps the finished videos and the others "
                                "in the queue (also if you close the window); you can then change the settings.")
        elif done and left:
            paused = sum(1 for r in self.session.results.values() if r.status == "cancelled")
            words = f"{done} of {done + left} videos analysed."
            if paused:
                words += f" {paused} stopped."
            if failed:
                words += f" {failed} could not be analysed (see above)."
            self.status.setText(words + reused_words)
            self.start_button.setText(f"Continue ({left} left)")
        elif self.session.run_finished():
            text = f"{done} video{'s' if done != 1 else ''} analysed."
            if failed:
                text += f" {failed} could not be analysed (see above)."
            self.status.setText(text + reused_words + " Continue to review the tracking.")
            self.start_button.setText("Run again")
        else:
            self.status.setText("Press Start to analyse the videos.")
            self.start_button.setText("Start")
        self.next_button.setEnabled(self.session.run_finished() and not busy)
        self._show_adapt()

    def _session_changed(self, what: str) -> None:
        if what in ("fit", "assay"):
            self._update_rows()
            self._update()
        if what == "tracking":
            self._show_pose()
            self._update_rows()
            self._update()
        if what in ("results", "videos"):
            if what == "videos":
                self._build_rows()
            self._update_rows()
            self._update()

    # ------------------------------------------------------------------ pose mode
    def points_words(self, key: str) -> str:
        """Where a video's points come from, when they come from a file."""
        entry = self.session.video(key)
        if entry is None or not entry.points_file:
            return ""
        options = entry.points_options or {}
        body = (options.get("mapping") or {}).get("body_centre")
        offset = int(options.get("frame_offset", 0))
        extra = [f"body centre: {body}"] if body else []
        if offset:
            extra.append(f"offset {offset:+d} frame{'s' if abs(offset) != 1 else ''}")
        return (f"Points from {Path(entry.points_file).name} instead of Vole's tracking"
                + (f" ({', '.join(extra)})" if extra else "") + ".")

    def model_card(self) -> dict:
        """The card of the pose model in use (its .json beside the .onnx), or {}."""
        path = self.session.pose_model
        if not path:
            return {}
        if path not in self._cards:
            import json

            try:
                self._cards[path] = json.loads(Path(path).with_suffix(".json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                self._cards[path] = {}
        return self._cards[path]

    def model_line(self) -> str:
        if not self.session.pose_model:
            return "In use: Vole's own tracking (outline only) on every video."
        name = Path(self.session.pose_model).name
        words = model_words(self.model_card())
        return (f"In use: pose model {name} on every video: {words}" if words
                else f"In use: pose model {name} on every video.")

    def current_choice(self) -> str:
        from vole.pose.general import general_model_path

        path = self.session.pose_model
        if not path:
            return OUTLINE
        general = general_model_path()
        if general is not None and Path(path).resolve() == general.resolve():
            return GENERAL
        return OWN

    def recommended(self) -> str:
        """The choice this test is best served by: the nose-based tests want a pose model."""
        from vole.pose.general import general_model_path

        return GENERAL if (self.session.explores() and general_model_path() is not None) else OUTLINE

    def set_choice(self, which: str) -> None:
        """A choice clicked: outline only, the general model, or a model file (asked for if none yet)."""
        from vole.pose.general import general_model_path

        if which == OUTLINE:
            self.set_model(None)
        elif which == GENERAL:
            self.set_model(general_model_path())
        elif self.current_choice() != OWN:
            self.choose_model()  # cancelled: the earlier choice stays ticked
        self._show_pose()

    def _show_pose(self) -> None:
        self.pose_words.setText(self.model_line())
        current, best = self.current_choice(), self.recommended()
        for which, b in self.choice_buttons.items():
            title = CHOICE_WORDS[which][0]
            b.setText(title + ("   (recommended for this test)" if which == best else ""))
            b.setChecked(which == current)

    def choose_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "A pose model", str(self.session.out_dir or ""),
                                              "Pose models (*.onnx)")
        if path:
            self.set_model(path)

    def set_model(self, path: str | Path | None) -> bool:
        """Use a pose model on every video (None: none); a file that is not one is refused in words."""
        self._adapt_said = ""
        try:
            card_ = self.session.set_pose_model(path)
        except ValueError as exc:
            self.pose_problem.setText(str(exc)[0].upper() + str(exc)[1:])
            self.pose_problem.setVisible(True)
            return False
        self.pose_problem.setVisible(False)
        if path:
            self._cards[self.session.pose_model] = card_
        self._show_pose()
        self._update_rows()
        self._update()
        return True

    # ------------------------------------------------------------------ adapting the model to the videos
    def _show_adapt(self) -> None:
        """The adapt button and its line: shown with a pose model; usable once videos are analysed with it,
        on a computer with the training add-on and a graphics card."""
        from vole.pose.adapt import cannot_adapt

        on = bool(self.session.pose_model)
        adapting = self.adapter.busy
        self.adapt_button.setVisible(on and not adapting)
        self.adapt_cancel.setVisible(adapting)
        self.adapt_words.setVisible(on or adapting or bool(self._adapt_said))
        if adapting:
            return  # the progress line is the adapter's
        if not on:
            self.adapt_button.setEnabled(False)
            self.adapt_words.setText(self._adapt_said)
            return
        imported = any(v.points_file for v in self.session.good_videos)
        done = [r for _v, r in self.session.done_results() if r.paths.get("tracks")]
        busy = self.runner.busy or self._loading > 0
        if self._gpu_device is None:
            words, ok = "Finding out whether this computer can adapt the model…", False
        elif cannot_adapt(self.session.pose_model, self._gpu_device):
            words, ok = cannot_adapt(self.session.pose_model, self._gpu_device), False
        elif imported:
            words, ok = ("Videos with points from a file cannot teach the model; adapting learns from Vole's "
                         "own pose runs."), False
        elif not done:
            words, ok = ("Once the videos are analysed with this model, it can be adapted to them: it trains a few "
                         "minutes on its own surest guesses on them, no labelling."), False
        else:
            which = "this video" if len(done) == 1 else f"these {len(done)} videos"
            words, ok = (f"Adapting trains the model about 4 minutes on its own surest guesses on {which}, no "
                         "labelling; it then becomes the "
                         "model in use, to analyse the videos again with. Measured on two laboratories: the nose, "
                         "ears and tail base became as good as with ten hand-labelled frames."), not busy
        self.adapt_button.setEnabled(ok)
        self.adapt_words.setText(self._adapt_said or words)

    def adapt(self) -> bool:
        """Start adapting the pose model in use to the analysed videos (a separate process)."""
        import time

        try:
            request = self.session.adaptation_request(time.strftime("adapted_%Y%m%d_%H%M%S"), self._gpu_device)
        except ValueError as exc:
            self._adapt_said = str(exc)[0].upper() + str(exc)[1:] + "."
            self._show_adapt()
            return False
        self._adapt_said = ""
        self._adapt_started = time.monotonic()
        self._adapt_first = None
        self.adapter.start(request)
        self._update()
        self.adapt_words.setText("Guessing the points on frames of the videos…")
        return True

    def cancel_adapting(self) -> None:
        self.adapter.cancel()
        self.adapt_cancel.setEnabled(False)
        self.adapt_words.setText("Stopping…")

    def _adapt_progress(self, step: int, total: int, _loss: float) -> None:
        import time

        if step <= 0 or not self.adapt_cancel.isEnabled():
            return
        words = f"Adapting the model: step {step} of {total}."
        now = time.monotonic()
        if self._adapt_first is None:  # the clock starts with the training (guessing the points came first)
            self._adapt_first = (step, now)
        s0, t0 = self._adapt_first
        if step - s0 >= 100 and now - t0 > 5:
            left = (now - t0) / (step - s0) * (total - step)
            words += f" About {left / 60:.0f} minutes left." if left >= 90 else f" About {left:.0f} seconds left."
        self.adapt_words.setText(words)

    def _adapt_done(self, onnx_path: str, card_: dict) -> None:
        self.adapt_cancel.setEnabled(True)
        trained = card_.get("trained") or {}
        stopped = int(trained.get("steps") or 0) < int(trained.get("steps_planned") or 0)
        if self.set_model(onnx_path):  # clears the results: every video is analysed again with it
            self._adapt_said = ("Adapted" + (" (stopped early)" if stopped else "") + " and saved in the results "
                                f"folder ({Path(onnx_path).name}); it is now the model in use. Press Start to "
                                "analyse the videos with it.")
        self._update()

    def _adapt_failed(self, message: str) -> None:
        self.adapt_cancel.setEnabled(True)
        self._adapt_said = message
        self._update()

    def open_points_dialog(self, key: str) -> PointsFileDialog:
        dialog = PointsFileDialog(self.session, key, self)
        dialog.finished.connect(lambda _r: (self._update_rows(), self._update()))
        dialog.open()
        return dialog

    def choose_points_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Folder of DeepLabCut or SLEAP results",
                                                  str(self.session.out_dir or ""))
        if not folder:
            return
        files = self.session.points_files_in(folder)
        if not files:
            self.status.setText("No results file in that folder starts with the name of one of the videos.")
            return
        self.use_points_files(files)

    def open_deeplabcut(self):  # noqa: ANN201 - DeepLabCutDialog
        from .deeplabcut_dialog import DeepLabCutDialog

        dialog = DeepLabCutDialog(self.session, self)
        dialog.files_ready.connect(self.use_points_files)
        dialog.open()
        return dialog

    def use_points_files(self, files: dict) -> PointsFileDialog | None:
        """Each video's own results file, with one set of choices for all: shown on the first video's file."""
        keys = [v.key for v in self.session.good_videos if v.key in files]
        if not keys:
            return None
        first = keys[0]
        dialog = PointsFileDialog(self.session, first, self, also={k: files[k] for k in keys[1:]})
        dialog.load_file(files[first])
        dialog.finished.connect(lambda _r: (self._update_rows(), self._update()))
        dialog.open()
        missing = [v.name for v in self.session.good_videos if v.key not in files]
        if missing:
            dialog.notes_label.setText(f"No results file for {', '.join(missing[:5])}{'...' if len(missing) > 5 else ''}"
                                       f": {'these are' if len(missing) != 1 else 'it is'} tracked by Vole.")
        return dialog

    def use_tracking(self, key: str) -> None:
        try:
            self.session.set_points_file(key, None)
        except (ImportProblem, ValueError, KeyError):
            return
        self._update_rows()
        self._update()

    def open_labelling(self):  # noqa: ANN201 - LabelFramesDialog | None
        """The labelling window: one, kept while the application runs, so that training goes on when
        it is closed."""
        from .label_frames import LabelFramesDialog

        if self.session.out_dir is None:
            self.session.out_dir = self.session.default_out_dir()
        if self.session.out_dir is None:
            self.pose_problem.setText("Add a video first: the labels are kept in its results folder.")
            self.pose_problem.setVisible(True)
            return None
        if self.label_window is None:
            self.label_window = LabelFramesDialog(self.session, self)
        self.label_window.show()
        self.label_window.raise_()
        return self.label_window

    def shutdown(self) -> None:
        """Stop the labelling window's picture readers and any training (the application is closing)."""
        if self.label_window is not None:
            self.label_window.shutdown()
        self.adapter.shutdown()

    # ------------------------------------------------------------------ running
    def choose_folder(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Where to save the results",
                                                str(self.session.out_dir or ""))
        if path:
            self.session.out_dir = Path(path)
            self.folder.setText(path)

    def start(self) -> None:
        arena = self.session.arena()
        out = self.session.out_dir or self.session.default_out_dir()
        if arena is None or out is None or self.runner.busy or self.adapter.busy:
            return
        self._adapt_said = ""
        try:
            Path(out).mkdir(parents=True, exist_ok=True)
        except OSError as e:
            self.status.setText(f"The output folder could not be created ({e}). Choose another folder.")
            return
        self.session.out_dir = Path(out)
        definition = self.session.definition().to_dict()
        left = self.session.unfinished_videos()
        if self.session.done_results() and not left and not self._may_start_over():
            return
        if self.session.done_results() and left:
            videos = left  # carry on: what is done (with its corrections and checks) is kept
            for v in videos:
                self.session.results.pop(v.key, None)
        else:
            videos = self.session.good_videos
            self.session.results = {}
        jobs = []
        self._asked = {v.key: self.session.tracking_settings(v.key) for v in videos}
        for v in videos:
            self.session.result(v.key).status = "waiting"
            # each video's own arena: a place-preference box knows its animal's drug-paired side
            jobs.append(Job(key=v.key, video=str(v.path), arena=self.session.arena(v.key).to_dict(),
                            definition=definition,
                            polarity=self.session.polarity, animal_length_cm=self.session.animal_length_cm,
                            out_dir=str(out), points=self.session.job_points(v.key),
                            n_animals=self.session.shared_animals))
        self.session.confirmed.discard(REVIEW)
        if isinstance(self.runner, BatchRunner):
            self.runner.start(jobs, indexes={v.key: v.index for v in videos})
        else:
            self.runner.start(jobs)
        self._update_rows()
        self._update()

    def _may_start_over(self) -> bool:
        """Running every video again drops what a person did on their results: ask first when there is any."""
        n = sum(1 for _, r in self.session.done_results()
                if r.corrections or r.answers or r.manual_score or r.explore_score or r.mouse_scores or r.manual_tracks)
        if not n:
            return True
        what = "1 video has" if n == 1 else f"{n} videos have"
        answer = QMessageBox.question(
            self, "Run again", f"{what} corrections, checks or scoring by hand, which running again leaves behind. A copy of "
            "the work as it is now is kept in the results folder (vole_session_before_…). Run every video again?")
        return answer == QMessageBox.StandardButton.Yes

    def cancel(self) -> None:
        self.runner.cancel()
        self.status.setText("Pausing…")
        self.cancel_button.setEnabled(False)

    def _outdated(self, key: str) -> bool:
        """Whether the settings that decide the tracking changed since this video's analysis was started."""
        return key in self._asked and self.session.tracking_settings(key) != self._asked[key]

    def _stage(self, key: str, words: str) -> None:
        if self.session.video(key) is None:
            return  # taken off the list while it was being analysed
        self._stages[key] = words
        self.session.result(key).status = "running"
        self._update_rows()

    def _progress(self, key: str, fraction: float) -> None:
        if self.session.video(key) is None:
            return
        r = self.session.result(key)
        r.status, r.progress = "running", fraction
        self._update_rows()

    def _done(self, key: str, paths: dict) -> None:
        if self.session.video(key) is None:
            return
        if self._outdated(key):
            self._refuse_outdated(key)
            return
        r = self.session.result(key)
        r.paths, r.progress = paths, 1.0
        r.status = "done"
        self._loading += 1
        self._update_rows()

        def load():
            from vole.tracks import load_tracks

            return load_tracks(paths["tracks"])

        def loaded(tracks) -> None:  # noqa: ANN001
            self._loading -= 1
            if self.session.video(key) is None:
                self._update()
                return
            if self._outdated(key):  # changed while the file was being read
                self._refuse_outdated(key)
                return
            self.session.set_tracks(key, tracks)
            self._update_rows()
            self._update()

        def failed(exc: BaseException, _tb: str) -> None:
            self._loading -= 1
            self._failed(key, f"The results were saved but could not be read back ({exc}). Run this "
                              "video again.")

        run_in_thread(load, loaded, failed)

    def _refuse_outdated(self, key: str) -> None:
        """A video analysed with settings that are no longer the study's: its result is not taken."""
        r = self.session.result(key)
        r.status, r.progress, r.message = "cancelled", 0.0, OUTDATED
        self._update_rows()
        self._update()

    def _failed(self, key: str, message: str) -> None:
        if self.session.video(key) is None:
            return
        r = self.session.result(key)
        r.status, r.message = "error", message
        self._update_rows()
        self._update()

    def _cancelled(self, key: str) -> None:
        if self.session.video(key) is None:
            return
        r = self.session.result(key)
        r.status = "cancelled"
        self._update_rows()
        self._update()

    def _all_finished(self) -> None:
        self._update_rows()
        self._update()
        self.session.changed.emit("results")
