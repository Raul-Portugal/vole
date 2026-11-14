"""Drive the real application offscreen through the whole plus-maze flow and save a picture of
every step, in the light and the dark theme. Also shows the trust tools: a corrected stretch on
the Review page, the two-minute check (mid-check and its result), and the Results cards on the
check, on how much the numbers rest on the maze outline, and the methods text.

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
    from PySide6.QtWidgets import QApplication, QScrollArea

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
    videos, assay, arena_page, check, run, review, validate, results = win.pages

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
    r = s.results[key]
    index = s.video(key).index
    w0 = r.analysis.result.window_s[0]

    def show(frame: int) -> None:
        review.seek_frame(frame)
        wait_until(lambda: review.current == frame, 30, f"frame {frame}")

    def tracked(frame: int) -> tuple[float, float] | None:
        row = int(r.tracks.frame.searchsorted(frame))
        xy = r.tracks.point("body_centre")[row]
        return (float(xy[0]), float(xy[1])) if bool((xy == xy).all()) else None

    # A corrected stretch: the body centre set by hand on two frames six seconds apart (on the
    # tracker's own position, so the numbers barely move) and a straight line between them.
    a, b = index.frame_at_time(w0 + 60.0), index.frame_at_time(w0 + 66.0)
    for f in (a, b):
        show(f)
        xy = tracked(f) or (585.0, 360.0)
        review.move_button.setChecked(True)
        review.move_centre_to(*xy)
        review.move_button.setChecked(False)
    show(a)
    review.stretch_start_button.click()
    show(b)
    review.stretch_end_button.click()
    review.stretch_line_button.click()
    # a second stretch marked but not used, so the bracket on the timeline shows
    show(index.frame_at_time(w0 + 120.0))
    review.stretch_start_button.click()
    show(index.frame_at_time(w0 + 126.0))
    review.stretch_end_button.click()
    show(index.frame_at_time(w0 + 63.0))  # a filled-in frame: the ring in the corrected colour

    def review_fix(name: str) -> None:
        bar = review.side_scroll.verticalScrollBar()
        wait_until(lambda: True, 5, "layout")  # let the layout settle before scrolling to the end
        bar.setValue(bar.maximum())
        grab(name)
        bar.setValue(0)

    review_fix("6_review_fix")
    win.resize(1100, 700)  # the smallest window: the side panel must still fit
    review_fix("6_review_fix_smallest")
    win.resize(*SIZE)

    # Track by hand: the window (every 5 s, clicking near where the tracker put the animal, one
    # frame "not visible") and the sentence on the Review step. The window grab is the second
    # frame, with the first frame's mark made and the third waiting.
    from vole.app.mark_by_hand import MarkByHandDialog

    d = MarkByHandDialog(s.video(key).path, index, r.tracks, tuple(r.analysis.result.window_s),
                         scorer="screens", every_s=5.0, parent=win)
    d.resize(1000, 720)
    d.show()
    for n in range(len(d.frames)):
        wait_until(lambda: d.shown_frame == d.current_frame(), 30, "a frame to mark")
        if n == 3:
            d.go(-1)  # look at a frame again: the earlier mark is drawn as a yellow cross
            wait_until(lambda: d.shown_frame == d.current_frame(), 30, "the earlier frame")
            d.grab().save(str(out / f"6_hand_window_{theme.current().name}.png"))
            print("saved hand window", flush=True)
            d.go(1)
            wait_until(lambda: d.shown_frame == d.current_frame(), 30, "the frame after")
        xy = tracked(d.current_frame())
        if n == 7 or xy is None:
            d.not_visible()
        else:
            d.click(xy[0] + 6.0, xy[1] - 4.0)
    d.finish()
    s.set_manual_tracks(key, d.result)
    d.close()
    print(review.hand_words.text())
    review_fix("6_review_hand")
    win.resize(1100, 700)
    review_fix("6_review_hand_smallest")
    win.resize(*SIZE)
    win.advance(5)

    # 7 Validate. The script answers the check by clicking where the tracker put the body
    # centre plus a few pixels (so the result shows small, honest-looking distances), says
    # "No animal in view" once, and "Can't tell" where the tracker found nothing.
    wait_until(lambda: validate.current_frame() is not None and
               validate.shown_frame == validate.current_frame().frame, 30, "the first check picture")
    grab("7_validate_start")
    said_no_animal = False
    while validate.mode == "check":
        f = validate.current_frame()
        wait_until(lambda f=f: validate.shown_frame == f.frame, 30, "a check picture")
        if validate.pos == 7:
            grab("7_validate_mid")
        xy = tracked(f.frame)
        if validate.pos == 5 and not said_no_animal:
            validate.no_animal()
            said_no_animal = True
        elif xy is None:
            validate.cannot_tell()
        else:
            validate.click(xy[0] + 3.0, xy[1] - 2.0)
    wait_until(lambda: validate.shown_frame is not None, 30, "the result picture")
    grab("7_validate_result")
    win.resize(1100, 700)
    grab("7_validate_result_smallest")
    win.resize(*SIZE)
    win.advance(6)

    # 8 Results
    def results_ready() -> bool:
        return (key in results._pictures and s.results[key].comparison is not None
                and key in results._sensitivity)

    wait_until(results_ready, 300, "pictures, the entry-rule comparison and the outline check")
    area = results.findChild(QScrollArea)

    def results_trust(name: str) -> None:
        area.verticalScrollBar().setValue(0)
        area.ensureWidgetVisible(results.check_words, 0, 220)
        grab(f"{name}_a")
        area.verticalScrollBar().setValue(area.verticalScrollBar().maximum())
        grab(f"{name}_b")
        area.verticalScrollBar().setValue(0)

    grab("8_results")
    results_trust("8_results_trust")
    results.body.grab().save(str(out / "8_results_full_light.png"))
    results.export()
    wait_until(lambda: results.status.text().startswith(("Saved", "Export failed")), 120, "the export")
    print(results.status.text())
    grab("8_results_exported")

    # The same screens in the dark theme, reusing the analysis
    win.appearance.setCurrentIndex(win.appearance.findData("dark"))  # as the user would
    for step, name in enumerate(("1_videos", "2_assay", "3_arena", "4_check", "5_run", "6_review",
                                 "7_validate_result", "8_results")):
        assert win.go(step), f"step {step} could not be shown"
        if step == 5:
            wait_until(lambda: review.view.image() is not None, 30, "the review frame")
            show(index.frame_at_time(w0 + 63.0))
            review_fix("6_review_fix")
        if step == 7:
            wait_until(results_ready, 120, "results")
        grab(name)
        if step == 7:
            results_trust("8_results_trust")
    results.body.grab().save(str(out / "8_results_full_dark.png"))

    v = r.analysis.result.values
    summary = {
        "video": Path(key).name,
        "trial_start_s": round(r.analysis.result.window_s[0], 2),
        "window_end_s": round(r.analysis.result.window_s[1], 2),
        "measures": {k: (round(x, 2) if x == x else None) for k, x in v.items()},
        "entry_rules": [(name, {k: round(x, 2) for k, x in vals.items()}) for name, vals in r.comparison],
        "corrections": len(r.corrections),
        "check": r.validation["random"] if r.validation else None,
        "seconds": round(time.monotonic() - t_start, 1),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    win.close()
    return 0


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
