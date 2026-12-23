"""The main window: the guided steps on the left, the current step on the right."""

from __future__ import annotations

from PySide6.QtCore import Qt, QThreadPool, QTimer
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from . import theme
from .page_arena import ArenaPage
from .page_assay import AssayPage
from .page_check import CheckPage
from .page_results import ResultsPage
from .page_review import ReviewPage
from .page_run import RunPage
from .page_social import SocialValidatePage
from .page_tst import TstReviewPage
from .page_tst_validate import TstValidatePage
from .page_validate import ValidatePage
from .page_videos import VideosPage
from .session import RESULTS, REVIEW, RUN, STEPS, VALIDATE, Session
from .widgets import Page, label


class MainWindow(QMainWindow):
    def __init__(self, session: Session | None = None, appearance: str = "system") -> None:
        super().__init__()
        self.session = session or Session()
        self.setWindowTitle("Vole — rodent behaviour analysis")
        self.resize(1280, 800)
        self.setMinimumSize(1100, 700)

        root = QWidget()
        lay = QHBoxLayout(root)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.setCentralWidget(root)

        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(220)
        sl = QVBoxLayout(sidebar)
        sl.setContentsMargins(14, 22, 14, 16)
        sl.setSpacing(4)
        sl.addWidget(label("Vole", "appTitle"))
        self.subtitle = label(self.session.assay.title, "appSubtitle")
        sl.addWidget(self.subtitle)
        sl.addSpacing(18)
        self.step_buttons: list[QPushButton] = []
        self.step_marks: list[QLabel] = []
        for i, name in enumerate(STEPS):
            b = QPushButton()
            b.setObjectName("stepButton")
            b.setCheckable(True)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.clicked.connect(lambda _=False, s=i: self.go(s))
            b.setMinimumHeight(38)
            bl = QHBoxLayout(b)
            bl.setContentsMargins(12, 0, 12, 0)
            bl.setSpacing(10)
            mark = QLabel(str(i + 1))
            mark.setObjectName("stepMark")
            mark.setFixedWidth(18)
            mark.setAlignment(Qt.AlignmentFlag.AlignCenter)
            text = QLabel(name)
            text.setObjectName("stepText")
            for w in (mark, text):
                w.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
                bl.addWidget(w)
            bl.addStretch(1)
            sl.addWidget(b)
            self.step_buttons.append(b)
            self.step_marks.append(mark)
        sl.addStretch(1)
        self.save_problem = label("", "error")  # shown while the work cannot be saved
        self.save_problem.setVisible(False)
        sl.addWidget(self.save_problem)
        sl.addWidget(label("Appearance", "muted"))
        self.appearance = QComboBox()
        self.appearance.addItem("Follow the system", "system")
        self.appearance.addItem("Light", "light")
        self.appearance.addItem("Dark", "dark")
        self.appearance.setCurrentIndex(max(self.appearance.findData(appearance), 0))
        self.appearance.currentIndexChanged.connect(lambda _: self.set_appearance(self.appearance.currentData()))
        sl.addWidget(self.appearance)
        lay.addWidget(sidebar)

        self.stack = QStackedWidget()
        lay.addWidget(self.stack, 1)
        s = self.session
        self.pages: list[Page] = [VideosPage(s), AssayPage(s), ArenaPage(s), CheckPage(s), RunPage(s),
                                  ReviewPage(s), ValidatePage(s), ResultsPage(s)]
        # tail suspension has its own Review and Validate pages; the other steps adapt inside their page
        self.tst_pages: dict[int, Page] = {REVIEW: TstReviewPage(s), VALIDATE: TstValidatePage(s)}
        for i, page in enumerate(self.pages):
            self.stack.addWidget(page)
            nxt = getattr(page, "next_button", None)
            if nxt is not None:
                nxt.clicked.connect(lambda _=False, step=i: self.advance(step))
        for i, page in self.tst_pages.items():
            self.stack.addWidget(page)
            page.next_button.clicked.connect(lambda _=False, step=i: self.advance(step))
        # animals sharing an arena: Validate says why the check by hand of one animal is not offered
        self.social_pages: dict[int, Page] = {VALIDATE: SocialValidatePage(s)}
        for i, page in self.social_pages.items():
            self.stack.addWidget(page)
            page.next_button.clicked.connect(lambda _=False, step=i: self.advance(step))
        self.current = 0
        self._shown: Page = self.pages[0]
        # the work is saved to the results folder a moment after every change, and on closing
        self.save_timer = QTimer(self)
        self.save_timer.setSingleShot(True)
        self.save_timer.setInterval(1500)
        self.save_timer.timeout.connect(self.save_work)
        self.session.changed.connect(lambda what: self.save_timer.start() if what != "opened" else None)
        self.session.changed.connect(lambda _: self.update_steps())
        self.session.changed.connect(
            lambda what: self.subtitle.setText(self.session.assay.title) if what == "assay" else None)
        self.go(0)

    # ------------------------------------------------------------------ navigation
    def page_for(self, step: int) -> Page:
        """The page of a step: tail suspension has its own Review and Validate pages."""
        if self.session.has_compartments and step in self.tst_pages:
            return self.tst_pages[step]
        if self.session.is_social and step in self.social_pages:
            return self.social_pages[step]
        return self.pages[step]

    def go(self, step: int) -> bool:
        """Show a step, if every earlier step is complete."""
        if not self.session.is_reachable(step):
            self.update_steps()
            return False
        previous = self._shown
        if isinstance(previous, ReviewPage):
            previous.flush()
            previous.pause()
            previous.move_button.setChecked(False)
        self.current = step
        self._shown = self.page_for(step)
        self.stack.setCurrentWidget(self._shown)
        self._shown.refresh()
        self.update_steps()
        return True

    def advance(self, step: int) -> None:
        """The user is done with ``step``: mark it and move on."""
        page = self.page_for(step)
        if isinstance(page, ReviewPage):
            page.flush()
        self.session.confirm(step)
        if step + 1 < len(self.pages):
            self.go(step + 1)

    def update_steps(self) -> None:
        for i, b in enumerate(self.step_buttons):
            done = self.session.is_complete(i) and i != RESULTS
            self.step_marks[i].setText("✓" if done else f"{i + 1}")
            self.step_marks[i].setProperty("done", done)
            b.setEnabled(self.session.is_reachable(i))
            b.setChecked(i == self.current)
            for text in b.findChildren(QLabel, "stepText"):
                text.setProperty("current", i == self.current)
            for w in (b, *b.findChildren(QLabel)):
                w.style().unpolish(w)
                w.style().polish(w)
        if not self.session.is_reachable(self.current):  # an earlier change made this step stale
            for i in range(self.current, -1, -1):
                if self.session.is_reachable(i):
                    self.current = i
                    self._shown = self.page_for(i)
                    self.stack.setCurrentWidget(self._shown)
                    self._shown.refresh()
                    for j, b in enumerate(self.step_buttons):
                        b.setChecked(j == i)
                    break

    # ------------------------------------------------------------------ look
    def set_appearance(self, choice: str) -> None:
        app = QApplication.instance()
        if app is None:
            return
        theme.apply(app, choice)
        for w in self.findChildren(QWidget):
            w.update()
        self._shown.refresh()

    def save_work(self) -> bool:
        """Save the session beside the results once there is a finished analysis to keep. False if it could
        not be saved (a full or read-only disk); the sidebar then says so until a save works."""
        from .saved_session import save_session

        if not self.session.done_results():
            return True
        try:
            path = save_session(self.session)
            if path is not None:
                from . import recent

                recent.remember(path.parent)
        except (OSError, ValueError) as exc:  # must not stop the work, but must be said
            self.save_problem.setText(f"Your work is not being saved: {exc}. Free some space or choose another "
                                      "results folder on the Run step.")
            self.save_problem.setVisible(True)
            return False
        self.save_problem.setVisible(False)
        return True

    def closeEvent(self, event: QCloseEvent) -> None:
        self.save_timer.stop()
        if not self.save_work():
            answer = QMessageBox.question(
                self, "Work not saved",
                f"{self.save_problem.text()}\n\nClose anyway? What you did since the last save would be lost.")
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
        run_page = self.pages[RUN]
        if isinstance(run_page, RunPage):
            run_page.runner.shutdown()
            run_page.shutdown()
        for page in [*self.pages, *self.tst_pages.values()]:
            if isinstance(page, ArenaPage | ReviewPage | ValidatePage | TstReviewPage | TstValidatePage):
                page.shutdown()
        QThreadPool.globalInstance().waitForDone(15000)  # let pictures and checks finish
        super().closeEvent(event)


__all__ = ["MainWindow"]
