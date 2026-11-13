"""Drive the real application offscreen through the whole plus-maze flow and save a picture of
every step, in the light and the dark theme.

    uv run python eval/tools/app_screens.py [--video PATH] [--out eval/out/app_screens]

Really tracks the video (about a minute and a half). The arena is the hand fit used by
eval/tools/epm_real.py, so the numbers on the Results screen can be compared with
eval/results/epm_real/summary.json.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if sys.platform == "win32" and Path("C:/Windows/Fonts").exists():
    os.environ.setdefault("QT_QPA_FONTDIR", "C:/Windows/Fonts")  # offscreen Qt finds no fonts otherwise

SIZE = (1280, 800)


def wait_until(cond: Callable[[], bool], timeout: float, what: str) -> None:
    from PySide6.QtWidgets import QApplication

    end = time.monotonic() + timeout
    while not cond():
        if time.monotonic() > end:
            raise TimeoutError(f"gave up waiting for {what}")
        QApplication.processEvents()
        time.sleep(0.02)
    for _ in range(10):  # let paint events settle
        QApplication.processEvents()
        time.sleep(0.01)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default=None)
    ap.add_argument("--out", default="eval/out/app_screens")
    args = ap.parse_args()
    video = Path(args.video) if args.video else sorted(Path("20261012/epm").glob("*.mp4"))[0]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    from PySide6.QtGui import QFont
    from PySide6.QtWidgets import QApplication

    from vole.app import theme
    from vole.app.arena_fit import PlusMazeFit
    from vole.app.threads import busy_tasks
    from vole.app.window import MainWindow

    app = QApplication.instance() or QApplication([])
    if sys.platform == "win32":
        app.setFont(QFont("Segoe UI"))  # what the window uses on screen
    theme.apply(app, "light")
    win = MainWindow(appearance="light")
    win.resize(*SIZE)
    win.show()
    s = win.session
    videos, assay, arena_page, check, run, review, results = win.pages

    def grab(name: str) -> None:
        wait_until(lambda: busy_tasks() == 0, 300, "background tasks")
        path = out / f"{name}_{theme.current().name}.png"
        win.grab().save(str(path))
        print("saved", path, flush=True)

    t_start = time.monotonic()
    # 1 Videos
    videos.add_files([video])
    wait_until(lambda: s.is_complete(0), 60, "the video to be read")
    grab("1_videos")
    win.advance(0)
    # 2 Assay (defaults)
    grab("2_assay")
    win.advance(1)
    # 3 Arena
    fit = PlusMazeFit(centre=(585, 360), arm_width_px=52, open_axis="horizontal", arm_length_cm=30.0,
                      arm_lengths_px={"left": 268, "right": 268, "up": 320, "down": 316})
    s.set_fit(fit)
    arena_page.refresh()
    wait_until(lambda: arena_page.editor.image() is not None, 30, "the arena frame")
    grab("3_arena")
    win.advance(2)
    # 4 Check tracking
    check.start_check()
    wait_until(lambda: s.check_done, 300, "the tracking check")
    grab("4_check")
    win.advance(3)
    # 5 Run
    s.out_dir = out / "results"
    run.refresh()
    run.start()
    key = s.good_videos[0].key
    wait_until(lambda: s.result(key).progress > 0.3, 600, "progress")
    grab("5_run_in_progress")
    wait_until(lambda: s.run_finished(), 900, "the analysis")
    grab("5_run")
    failed = [r.message for r in s.results.values() if r.status != "done"]
    if failed:
        print("FAILED:", failed)
        return 1
    win.advance(4)
    # 6 Review
    wait_until(lambda: review.view.image() is not None and review.start_view.image() is not None, 30,
               "the review frames")
    grab("6_review")
    win.advance(5)
    # 7 Results
    wait_until(lambda: key in results._pictures and s.results[key].comparison is not None, 300,
               "pictures and the entry-rule comparison")
    grab("7_results")
    results.body.grab().save(str(out / "7_results_full_light.png"))
    results.export()
    wait_until(lambda: results.status.text().startswith(("Saved", "Export failed")), 120, "the export")
    print(results.status.text())
    grab("7_results_exported")

    # The same screens in the dark theme, reusing the analysis
    win.appearance.setCurrentIndex(win.appearance.findData("dark"))  # as the user would
    for step, name in enumerate(("1_videos", "2_assay", "3_arena", "4_check", "5_run", "6_review",
                                 "7_results")):
        assert win.go(step), f"step {step} could not be shown"
        if step == 6:
            wait_until(lambda: key in results._pictures and s.results[key].comparison is not None, 120,
                       "results")
        grab(name)
    results.body.grab().save(str(out / "7_results_full_dark.png"))

    r = s.results[key]
    v = r.analysis.result.values
    summary = {
        "video": Path(key).name,
        "trial_start_s": round(r.analysis.result.window_s[0], 2),
        "window_end_s": round(r.analysis.result.window_s[1], 2),
        "measures": {k: (round(x, 2) if x == x else None) for k, x in v.items()},
        "entry_rules": [(name, {k: round(x, 2) for k, x in vals.items()}) for name, vals in r.comparison],
        "seconds": round(time.monotonic() - t_start, 1),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    win.close()
    return 0


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
