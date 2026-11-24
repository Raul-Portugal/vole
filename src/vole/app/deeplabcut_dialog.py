"""The window that runs DeepLabCut on the study's videos in the user's own DeepLabCut installation (the lab's trained
project, or DeepLabCut's pretrained SuperAnimal-TopViewMouse model), then hands each video's points to the import
(``vole.pose.deeplabcut_run``; second review, 2026-11-24)."""

from __future__ import annotations

import json
import threading
from pathlib import Path

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QVBoxLayout,
)

from .session import Session
from .widgets import card, label

INTRO = ("Vole can run DeepLabCut for you if it is installed on this computer (Vole does not include it). Point Vole "
         "once to the Python of your DeepLabCut environment; then choose your own trained project, or DeepLabCut's "
         "pretrained mouse model. DeepLabCut runs on every video of the study, one after another; its points are then "
         "used instead of Vole's tracking, with the choices you make next.")
PROJECT_WORDS = ("Your lab's trained DeepLabCut project: choose its config.yaml. DeepLabCut uses the snapshot your "
                 "config.yaml names (snapshotindex); set it there to use a particular one, such as the best.")
SETTINGS_FILE = "deeplabcut.json"


def _settings_path() -> Path:
    from .recent import config_dir

    return config_dir() / SETTINGS_FILE


def remembered() -> dict:
    try:
        data = json.loads(_settings_path().read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def remember(**values: str) -> None:
    data = {**remembered(), **values}
    try:
        _settings_path().parent.mkdir(parents=True, exist_ok=True)
        _settings_path().write_text(json.dumps(data, indent=1), encoding="utf-8")
    except OSError:
        pass


class _Relay(QObject):
    progress = Signal(float, str)
    finished = Signal(object)  # DlcRun, or an Exception


class DeepLabCutDialog(QDialog):
    """``files_ready(dict)``: video key -> its results file, once DeepLabCut has run (the page then asks which point
    is which, once for all of them)."""

    files_ready = Signal(dict)

    def __init__(self, session: Session, parent=None) -> None:  # noqa: ANN001
        from vole.pose.deeplabcut_run import SUPERANIMAL_WORDS, python_candidates

        super().__init__(parent)
        self.session = session
        self.setWindowTitle("Run DeepLabCut")
        self.resize(660, 560)
        self._stop = threading.Event()
        self._running = False
        self.env = None
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(10)
        root.addWidget(label(INTRO, "muted"))

        box, el = card(margins=14)
        el.addWidget(label("1. Your DeepLabCut", "sectionTitle"))
        row = QHBoxLayout()
        self.python = QComboBox()
        self.python.setEditable(True)
        known = remembered().get("python", "")
        for p in [known, *python_candidates()]:
            if p and self.python.findText(p) < 0:
                self.python.addItem(p)
        self.python.setCurrentText(known or (self.python.itemText(0) if self.python.count() else ""))
        self.python.lineEdit().setPlaceholderText("python.exe of your DeepLabCut environment")
        row.addWidget(self.python, 1)
        browse = QPushButton("Choose…")
        browse.clicked.connect(self.choose_python)
        row.addWidget(browse)
        self.check_button = QPushButton("Check")
        self.check_button.clicked.connect(self.check)
        row.addWidget(self.check_button)
        el.addLayout(row)
        self.env_words = label("Usually ...\\miniconda3\\envs\\DEEPLABCUT\\python.exe (the environment's name may differ).",
                               "muted")
        el.addWidget(self.env_words)
        root.addWidget(box)

        box, ml = card(margins=14)
        ml.addWidget(label("2. Which model", "sectionTitle"))
        self.which = QButtonGroup(self)
        self.project_button = QRadioButton("My trained project")
        self.super_button = QRadioButton("DeepLabCut's pretrained mouse model (SuperAnimal-TopViewMouse)")
        for b in (self.project_button, self.super_button):
            self.which.addButton(b)
            b.toggled.connect(lambda _=False: self._update())
        ml.addWidget(self.project_button)
        ml.addWidget(label(PROJECT_WORDS, "muted"))
        prow = QHBoxLayout()
        self.config = QComboBox()
        self.config.setEditable(True)
        if remembered().get("config"):
            self.config.addItem(remembered()["config"])
        self.config.lineEdit().setPlaceholderText("config.yaml of your DeepLabCut project")
        prow.addWidget(self.config, 1)
        cbrowse = QPushButton("Choose…")
        cbrowse.clicked.connect(self.choose_config)
        prow.addWidget(cbrowse)
        prow.addWidget(label("shuffle", "muted", wrap=False))
        self.shuffle = QSpinBox()
        self.shuffle.setRange(1, 99)
        self.shuffle.setValue(int(remembered().get("shuffle", 1) or 1))
        prow.addWidget(self.shuffle)
        ml.addLayout(prow)
        ml.addWidget(self.super_button)
        ml.addWidget(label(SUPERANIMAL_WORDS + " Several animals: Vole uses the first animal of each file for now.",
                           "muted"))
        (self.super_button if remembered().get("model") == "superanimal" else self.project_button).setChecked(True)
        root.addWidget(box)

        box, rl = card(margins=14)
        rl.addWidget(label("3. Run", "sectionTitle"))
        n = len(self.session.good_videos)
        rl.addWidget(label(f"On the {n} video{'s' if n != 1 else ''} of the study. The results go into "
                           f"{self._dest()}.", "muted"))
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        rl.addWidget(self.bar)
        self.run_words = label("", "muted")
        rl.addWidget(self.run_words)
        self.problem = label("", "error")
        self.problem.setVisible(False)
        rl.addWidget(self.problem)
        root.addWidget(box)
        root.addStretch(1)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.close_button = QPushButton("Close")
        self.close_button.clicked.connect(self.reject)
        self.run_button = QPushButton("Run DeepLabCut")
        self.run_button.setObjectName("primary")
        self.run_button.clicked.connect(self.run)
        buttons.addWidget(self.close_button)
        buttons.addWidget(self.run_button)
        root.addLayout(buttons)
        self._relay = _Relay()
        self._relay.progress.connect(self._progress)
        self._relay.finished.connect(self._finished)
        self._update()

    # ------------------------------------------------------------------ choices
    def _dest(self) -> Path:
        from .batch_runner import working_folder

        out = self.session.out_dir or self.session.default_out_dir()
        return working_folder(out) / "deeplabcut" if out else Path("deeplabcut")

    def choose_python(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Python of your DeepLabCut environment", self.python.currentText(),
                                              "Python (python.exe python);;All files (*)")
        if path:
            self.python.setCurrentText(path)
            self.check()

    def choose_config(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Your DeepLabCut project's config.yaml", self.config.currentText(),
                                              "DeepLabCut project (config.yaml);;All files (*)")
        if path:
            self.config.setCurrentText(path)
            self._update()

    def check(self) -> None:
        from vole.pose.deeplabcut_run import DlcEnvironment, check_environment

        from .threads import run_in_thread

        python = self.python.currentText().strip()
        if not python:
            return
        self.env_words.setText("Checking (importing DeepLabCut can take a minute)…")
        self.check_button.setEnabled(False)

        def done(env) -> None:  # noqa: ANN001
            self.env = env
            self.env_words.setText(env.words)
            self.env_words.setObjectName("muted" if env.ok else "error")
            self.env_words.style().unpolish(self.env_words)
            self.env_words.style().polish(self.env_words)
            if env.ok:
                remember(python=python)
            self.check_button.setEnabled(True)
            self._update()

        run_in_thread(lambda: check_environment(python, self._dest()), done,
                      lambda exc, _tb: done(DlcEnvironment(python, False, words=f"The check failed: {exc}")))

    def _update(self) -> None:
        if not hasattr(self, "run_button"):  # called while the window is still being built
            return
        ok_env = self.env is not None and self.env.ok and self.env.python == self.python.currentText().strip()
        model_ok = self.super_button.isChecked() or Path(self.config.currentText().strip()).is_file()
        self.config.setEnabled(self.project_button.isChecked() and not self._running)
        self.run_button.setEnabled((ok_env and model_ok and bool(self.session.good_videos)) or self._running)
        self.run_button.setText("Stop" if self._running else "Run DeepLabCut")
        if self.run_words.text().startswith(("Done", "Stopped")) and not self._running:
            return  # the outcome of the last run stays in view
        if not ok_env and not self._running:
            self.run_words.setText("Check your DeepLabCut first (step 1).")
        elif not model_ok and not self._running:
            self.run_words.setText("Choose your project's config.yaml (step 2).")
        elif not self._running and not self.run_words.text().startswith(("Done", "Stopped")):
            self.run_words.setText("")

    # ------------------------------------------------------------------ running
    def run(self) -> None:
        if self._running:
            self._stop.set()
            self.run_words.setText("Stopping DeepLabCut…")
            return
        from vole.pose.deeplabcut_run import SUPERANIMAL, run_deeplabcut

        python = self.python.currentText().strip()
        superanimal = self.super_button.isChecked()
        config = None if superanimal else self.config.currentText().strip()
        remember(model="superanimal" if superanimal else "project", **({"config": config} if config else {}),
                 shuffle=str(self.shuffle.value()))
        videos = [str(v.path) for v in self.session.good_videos]
        dest = self._dest()
        shuffle = self.shuffle.value()
        self._stop.clear()
        self._running = True
        self.problem.setVisible(False)
        self._update()

        def work() -> None:
            try:
                result = run_deeplabcut(python, videos, dest, config=config,
                                        superanimal=SUPERANIMAL if superanimal else None, shuffle=shuffle,
                                        progress=lambda f, w: self._relay.progress.emit(f, w),
                                        should_stop=self._stop.is_set)
            except Exception as exc:  # noqa: BLE001 - shown in words
                result = exc
            self._relay.finished.emit(result)

        threading.Thread(target=work, daemon=True).start()

    def _progress(self, fraction: float, words: str) -> None:
        self.bar.setValue(int(1000 * min(max(fraction, 0.0), 1.0)))
        self.run_words.setText(words)

    def _finished(self, result) -> None:  # noqa: ANN001 - DlcRun or an exception
        self._running = False
        if isinstance(result, Exception):
            self.problem.setText(f"DeepLabCut could not be run: {result}")
            self.problem.setVisible(True)
            self._update()
            return
        # exactly the files this run wrote for each video (an older file in the folder is not taken for a video
        # that failed this time)
        by_path = {str(v.path.resolve()): v.key for v in self.session.good_videos}
        files = {by_path[v]: Path(csvs[-1]) for v, csvs in result.results.items() if csvs and v in by_path}
        names = {str(v.path.resolve()): v.name for v in self.session.good_videos}
        failed = [f"{names.get(v, Path(v).name)}: {why}" for v, why in result.failed.items()]
        n = len(files)
        head = "Stopped. " if result.stopped else "Done. "
        self.run_words.setText(head + f"DeepLabCut {result.version} gave points for {n} video{'s' if n != 1 else ''}."
                               + (" Next: say which point is which." if n else ""))
        if failed:
            self.problem.setText("Not done:\n" + "\n".join(failed[:8]) + ("\n…" if len(failed) > 8 else "")
                                 + ("\n\nDeepLabCut's last words:\n" + result.log[-600:] if result.log else ""))
            self.problem.setVisible(True)
        self.bar.setValue(1000 if not result.stopped else self.bar.value())
        self._update()
        if files:
            self.files_ready.emit(files)

    def reject(self) -> None:
        if self._running:
            self._stop.set()
        super().reject()
