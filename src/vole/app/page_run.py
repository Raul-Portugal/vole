"""Step 5: analyse every video, each in its own worker process, as a batch kept in the results
folder (it can be paused, and carries on after the window is closed or the computer restarts)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtWidgets import (
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLineEdit,
    QProgressBar,
    QPushButton,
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
                "cancelled": "Paused (kept in the queue)", "error": "Could not be analysed"}


def _colour_words(s) -> str:  # noqa: ANN001
    """How the animals differ from the floor, in words."""
    if s.polarity == "both":
        return "Some mice are darker and some lighter than the floor."
    who = "The mice are" if s.is_social else "The animal is"
    return f"{who} {'darker' if s.polarity == 'dark' else 'lighter'} than the floor."

class RunPage(Page):
    def __init__(self, session: Session, runner: Any = None) -> None:
        super().__init__("Run", "Analyse every video. Each video is analysed separately, so a problem with "
                                "one does not stop the others. You can keep using the window meanwhile, "
                                "pause, or close it: the videos not yet analysed are kept in the results "
                                "folder and analysed when you continue.")
        self.session = session
        self.runner = runner or BatchRunner(parent=self)
        self.runner.progress.connect(self._progress)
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
        self.body_layout.addWidget(where)

        pose, ql = card()
        ql.addWidget(label("How the animal's points are found", "sectionTitle"))
        self.pose_words = label("", "muted")
        ql.addWidget(self.pose_words)
        self.pose_problem = label("", "error")
        self.pose_problem.setVisible(False)
        ql.addWidget(self.pose_problem)
        prow = QHBoxLayout()
        self.add_model_button = QPushButton("Add a pose model…")
        self.add_model_button.setToolTip("A model trained in Vole (an .onnx file with its .json beside it)")
        self.add_model_button.clicked.connect(self.choose_model)
        self.remove_model_button = QPushButton("Remove the model")
        self.remove_model_button.clicked.connect(lambda: self.set_model(None))
        self.label_button = QPushButton("Label frames and train a model…")
        self.label_button.clicked.connect(self.open_labelling)
        from vole.pose.general import general_model_path

        self.general_button = QPushButton("Use the general mouse model")
        self.general_button.setToolTip("A model for mice filmed from above, trained on hand-labelled frames from "
                                       "two laboratories (openly licensed); no labelling needed. Check it on "
                                       "your videos: label a few frames if it is unsure.")
        self.general_button.clicked.connect(lambda: self.set_model(general_model_path()))
        self.general_button.setVisible(general_model_path() is not None)
        for w in (self.general_button, self.add_model_button, self.remove_model_button, self.label_button):
            prow.addWidget(w)
        prow.addStretch(1)
        ql.addLayout(prow)
        self.body_layout.addWidget(pose)
        self._cards: dict[str, dict] = {}  # pose model path -> its card
        self.label_window = None
        self.point_rows: dict[str, tuple] = {}

        prog, pl = card()
        head = QHBoxLayout()
        head.addWidget(label("Videos", "sectionTitle"), 1)
        self.start_button = QPushButton("Start")
        self.start_button.setObjectName("primary")
        self.start_button.clicked.connect(self.start)
        self.cancel_button = QPushButton("Pause")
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
        self.body_layout.addWidget(prog)
        self.body_layout.addStretch(1)

        self.status = label("", "muted")
        self.bar.addWidget(self.status, 1)
        self.next_button = QPushButton("Continue")
        self.next_button.setObjectName("primary")
        self.bar.addWidget(self.next_button)
        session.changed.connect(self._session_changed)

    # ------------------------------------------------------------------ display
    def refresh(self) -> None:
        if self.session.out_dir is None:
            self.session.out_dir = self.session.default_out_dir()
        self.folder.setText(str(self.session.out_dir or ""))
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
            if status == "done" and (r.analysis is None):
                text = "Computing the measures…"
            words.setText(text)
            detail.setText(r.message if r and status == "error" else "")
            detail.setVisible(bool(r and status == "error"))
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
        for w in (self.add_model_button, self.remove_model_button, self.label_button):
            w.setEnabled(not busy)
        self.remove_model_button.setVisible(bool(self.session.pose_model))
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
            self.status.setText("Pausing… the videos being analysed stop at their next frame.")
        elif busy:
            self.status.setText("Analysing… The window stays usable. Pause keeps the videos not yet "
                                "analysed in the queue, also if you close the window.")
        elif done and left:
            paused = sum(1 for r in self.session.results.values() if r.status == "cancelled")
            words = f"{done} of {done + left} videos analysed."
            if paused:
                words += f" {paused} paused."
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

    def _session_changed(self, what: str) -> None:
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
            return ("Vole's own tracking finds the body centre and the nose from the animal's outline. A pose "
                    "model finds more points (ears, tail base) and places the nose more exactly. A video with "
                    "points from DeepLabCut or SLEAP uses those instead.")
        name = Path(self.session.pose_model).name
        words = model_words(self.model_card())
        return (f"Pose model {name} on every video: {words}" if words else f"Pose model {name} on every video."
                ) + " A video with points from DeepLabCut or SLEAP uses those instead."

    def _show_pose(self) -> None:
        self.pose_words.setText(self.model_line())
        self.remove_model_button.setVisible(bool(self.session.pose_model))

    def choose_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "A pose model", str(self.session.out_dir or ""),
                                              "Pose models (*.onnx)")
        if path:
            self.set_model(path)

    def set_model(self, path: str | Path | None) -> bool:
        """Use a pose model on every video (None: none); a file that is not one is refused in words."""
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

    def open_points_dialog(self, key: str) -> PointsFileDialog:
        dialog = PointsFileDialog(self.session, key, self)
        dialog.finished.connect(lambda _r: (self._update_rows(), self._update()))
        dialog.open()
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
        if arena is None or out is None or self.runner.busy:
            return
        try:
            Path(out).mkdir(parents=True, exist_ok=True)
        except OSError as e:
            self.status.setText(f"The output folder could not be created ({e}). Choose another folder.")
            return
        self.session.out_dir = Path(out)
        definition = self.session.definition().to_dict()
        left = self.session.unfinished_videos()
        if self.session.done_results() and left:
            videos = left  # carry on: what is done (with its corrections and checks) is kept
            for v in videos:
                self.session.results.pop(v.key, None)
        else:
            videos = self.session.good_videos
            self.session.results = {}
        jobs = []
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

    def cancel(self) -> None:
        self.runner.cancel()
        self.status.setText("Pausing…")
        self.cancel_button.setEnabled(False)

    def _progress(self, key: str, fraction: float) -> None:
        r = self.session.result(key)
        r.status, r.progress = "running", fraction
        self._update_rows()

    def _done(self, key: str, paths: dict) -> None:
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
            self.session.set_tracks(key, tracks)
            self._update_rows()
            self._update()

        def failed(exc: BaseException, _tb: str) -> None:
            self._loading -= 1
            self._failed(key, f"The results were saved but could not be read back ({exc}). Run this "
                              "video again.")

        run_in_thread(load, loaded, failed)

    def _failed(self, key: str, message: str) -> None:
        r = self.session.result(key)
        r.status, r.message = "error", message
        self._update_rows()
        self._update()

    def _cancelled(self, key: str) -> None:
        r = self.session.result(key)
        r.status = "cancelled"
        self._update_rows()
        self._update()

    def _all_finished(self) -> None:
        self._update_rows()
        self._update()
        self.session.changed.emit("results")
