"""Start the application: ``python -m vole.app`` or the ``vole`` command."""

from __future__ import annotations

import multiprocessing
import sys


def main(argv: list[str] | None = None) -> int:
    multiprocessing.freeze_support()  # worker processes must work when packaged
    args = sys.argv[1:] if argv is None else list(argv[1:])
    if args[:1] == ["--self-check"] and len(args) in (4, 5):  # test an installed copy; opens no window
        from .selfcheck import self_check

        return self_check(args[1], args[2], args[3], int(args[4]) if len(args) == 5 else 1)
    if args[:1] == ["--uninstall"]:  # Windows' "Uninstall" of a copy made by the setup program
        from .uninstall import main as uninstall_main

        return uninstall_main(args[1:])
    from PySide6.QtWidgets import QApplication

    from . import theme
    from .window import MainWindow

    app = QApplication.instance() or QApplication(sys.argv if argv is None else argv)
    app.setApplicationName("Vole")
    theme.apply(app, "system")
    from .threads import stop_background_threads

    app.aboutToQuit.connect(stop_background_threads)  # a thread still running would crash the exit
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
