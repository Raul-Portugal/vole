"""The main window: the guided steps on the left, the current step on the right."""

from __future__ import annotations

from PySide6.QtCore import Qt, QThreadPool, QTimer
from PySide6.QtGui import QCloseEvent, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from . import prefs, theme
from .help_text import STEP_TOPIC, guide_words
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
        self.help_button = QPushButton("Help   (F1)")
        self.help_button.setToolTip("How each step works, how accurate Vole is, and where the results go")
        self.help_button.clicked.connect(lambda: self.show_help())
        sl.addWidget(self.help_button)
        self.guide_check = QCheckBox("Show the guide")
        self.guide_check.setToolTip("A band above each step saying what to do there")
        sl.addWidget(self.guide_check)
        sl.addSpacing(10)
        sl.addWidget(label("Appearance", "muted"))
        self.appearance = QComboBox()
        self.appearance.addItem("Follow the system", "system")
        self.appearance.addItem("Light", "light")
        self.appearance.addItem("Dark", "dark")
        self.appearance.setCurrentIndex(max(self.appearance.findData(appearance), 0))
        self.appearance.currentIndexChanged.connect(lambda _: self.set_appearance(self.appearance.currentData()))
        sl.addWidget(self.appearance)
        lay.addWidget(sidebar)

        right = QVBoxLayout()
        right.setContentsMargins(0, 0, 0, 0)
        right.setSpacing(0)
        # the guide: one or two sentences above the step saying what to do there (on at first start)
        self.guide = QFrame()
        self.guide.setObjectName("guide")
        gl = QHBoxLayout(self.guide)
        gl.setContentsMargins(32, 10, 20, 10)
        self.guide_text = label("", "guideText")
        gl.addWidget(self.guide_text, 1)
        more = QPushButton("More help")
        more.clicked.connect(lambda: self.show_help())
        gl.addWidget(more)
        right.addWidget(self.guide)
        self.stack = QStackedWidget()
        right.addWidget(self.stack, 1)
        lay.addLayout(right, 1)
        self.first_run = prefs.first_run()
        prefs.write(opened_before=True)
        self.guide_check.setChecked(prefs.guide_on())
        self.guide_check.toggled.connect(self._guide_toggled)
        self._help = None
        QShortcut(QKeySequence(Qt.Key.Key_F1), self, activated=lambda: self.show_help())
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
        self.session.changed.connect(lambda what: self.update_guide() if what == "videos" else None)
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
        self.update_guide()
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

    # ------------------------------------------------------------------ help and the guide
    def is_example(self) -> bool:
        """The videos being analysed are the example video."""
        from vole.example import NAME

        good = self.session.good_videos
        return bool(good) and all(v.path.name == NAME for v in good)

    def update_guide(self) -> None:
        self.guide.setVisible(self.guide_check.isChecked())
        self.guide_text.setText(guide_words(self.current, example=self.is_example()))

    def _guide_toggled(self, on: bool) -> None:
        prefs.write(guide=bool(on))
        self.update_guide()

    def show_help(self, key: str | None = None) -> None:
        """Open the help window on a topic (the current step's, by default)."""
        from .help_window import HelpWindow

        if self._help is None:
            self._help = HelpWindow(self)
        self._help.show_topic(key or STEP_TOPIC[self.current])
        self._help.show()
        self._help.raise_()
        self._help.activateWindow()

    # ------------------------------------------------------------------ look
    def set_appearance(self, choice: str) -> None:
        app = QApplication.instance()
        if app is None:
            return
        theme.apply(app, choice)
        for w in self.findChildren(QWidget):
            w.update()
        self._shown.refresh()

    def save_work(self) -> None:
        """Save the session beside the results once there is a finished analysis to keep."""
        from .saved_session import save_session

        if not self.session.done_results():
            return
        try:
            path = save_session(self.session)
            if path is not None:
                from . import recent

                recent.remember(path.parent)
        except (OSError, ValueError):
            pass  # a full or read-only disk must not stop the work; exporting still says why

    def closeEvent(self, event: QCloseEvent) -> None:
        self.save_timer.stop()
        self.save_work()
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
