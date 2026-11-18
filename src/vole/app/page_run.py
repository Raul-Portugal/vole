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

from .batch_runner import BatchRunner
from .jobs import Job
from .session import REVIEW, Session
from .threads import run_in_thread
from .widgets import Page, card, label

STATUS_WORDS = {"waiting": "Waiting", "running": "Analysing", "done": "Done",
                "cancelled": "Paused (kept in the queue)", "error": "Could not be analysed"}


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
        self.body_layout.addWidget(where)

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
                f"when {s.entry_rule_words()}. The animal is {'darker' if s.polarity == 'dark' else 'lighter'} "
                f"than the floor. Tracks, measures and a record of every setting are saved here.")
        self._build_rows()
        self._update()

    def _build_rows(self) -> None:
        while self.grid.count():
            w = self.grid.takeAt(0).widget()
            if w is not None:
                w.hide()  # hidden at once; deleted when the event loop next runs
                w.deleteLater()
        self.rows = {}
        for r, v in enumerate(self.session.good_videos):
            name = label(v.name, "", wrap=False)
            bar = QProgressBar()
            bar.setRange(0, 1000)
            words = label("", "muted")
            words.setMinimumWidth(200)
            self.grid.addWidget(name, 2 * r, 0)
            self.grid.addWidget(bar, 2 * r, 1)
            self.grid.addWidget(words, 2 * r, 2)
            detail = label("", "error")
            detail.setVisible(False)
            self.grid.addWidget(detail, 2 * r + 1, 0, 1, 3)
            self.rows[v.key] = (bar, words, detail)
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

    def _update(self) -> None:
        busy = self.runner.busy or self._loading > 0
        self.start_button.setEnabled(not busy and bool(self.session.good_videos))
        self.cancel_button.setEnabled(self.runner.busy and not getattr(self.runner, "paused", False))
        self.choose.setEnabled(not busy)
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
        if what in ("results", "videos"):
            if what == "videos":
                self._build_rows()
            self._update_rows()
            self._update()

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
                            out_dir=str(out), points=self.session.job_points(v.key)))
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
