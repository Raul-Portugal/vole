"""Drive the real application offscreen through the whole flow and save a picture of every step,
in the light and the dark theme: first on a Y-maze video (pictures prefixed ``y_``), then on a
plus-maze video, then on a tail-suspension video (pictures prefixed ``t_``); ``--maze new`` runs the
open field, zero maze, light/dark box, water maze and place preference on drawn videos (``of_``, ``zm_``,
``ld_``, ``wm_``, ``pp_``); ``--maze cu`` builds a test of its own in the test builder (two corners of a
drawn open field, ``cu_``); ``--maze pose`` shows pose mode on Sturman et al.'s open-field video OFT_11
(points from DeepLabCut, a pose model, labelling and training, ``p_``); ``--maze so`` the social test on a
drawn video of two look-alike mice sharing an open field (the contacts to check, ``so_``); ``--maze bh``
the Behaviours window on four drawn plus-maze videos (rules, a behaviour taught and trained, Watch, patterns, Groups, ``bh_``). Also shows the trust tools: a corrected stretch on the Review page, the
two-minute check (mid-check and its result), scoring by hand, and the Results cards on the check,
on how much the numbers rest on the maze outline, and the methods text.

    uv run python eval/tools/app_screens.py [--maze both|y|plus|tst|fst|of|zm|ld|wm|pp|bm|tm|cu|new|pose|so|bh] [--video PATH] [--y-video PATH]
                                            [--out eval/out/app_screens]

Really tracks the videos (about two minutes each). The arenas are the hand fits used by
eval/tools/epm_real.py and eval/tools/ymaze_real.py, so the numbers on the Results screens can be
compared with eval/results/epm_real/summary.json and the Y-maze results.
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
os.environ.setdefault("VOLE_CONFIG_DIR", str(Path(__file__).resolve().parents[1] / "out" / "app_screens_config"))
if sys.platform == "win32" and Path("C:/Windows/Fonts").exists():
    os.environ.setdefault("QT_QPA_FONTDIR", "C:/Windows/Fonts")  # offscreen Qt finds no fonts otherwise

SIZE = (1280, 800)
Y_VIDEO = "20261012/ymaze/YMaze_MIR369_2025-11-21_15-09-27.mp4"
TST_VIDEO = "20261012/tst/TST_MIR357-360_2025-11-22_11-45-20.mp4"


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


def watch_screens(validate, s, key: str, grab, with_stand_in: bool) -> None:  # noqa: ANN001
    """Watching the whole video, on the Review step since the second review (2026-11-24): a moment a third of the
    way into the analysis window, with the zone the animal is in filled and named; then (``with_stand_in``) with a
    stand-in hand scoring: the software's zones, each change 0.4 s earlier, and 6 s of the wrong place half way
    through, at the first difference of 1 s or more (shown from a second before). The stand-in is taken away again
    so that later screens are unchanged. The Review page is found from the Validate page's window."""
    from vole.app.session import REVIEW, VALIDATE
    from vole.scoring import zone_group_layer

    win = validate.window()
    review = win.page_for(REVIEW)
    win.go(REVIEW)
    r = s.results[key]
    w0, w1 = r.analysis.result.window_s
    target = review._frame_of(w0 + (w1 - w0) / 3)
    review.seek_frame(target)
    wait_until(lambda: review.current == target, 30, "a frame of the whole video")
    grab("6_review_watch")
    if with_stand_in:
        auto = zone_group_layer(r.analysis.result, s.arena())
        starts, stops, labels = list(auto.start_s), list(auto.stop_s), list(auto.label)
        for i in range(1, len(starts)):
            starts[i] -= 0.4
            stops[i - 1] -= 0.4
        mid = (w0 + w1) / 2
        others = [lab for lab in dict.fromkeys(labels)]
        i = max(j for j in range(len(starts)) if starts[j] <= mid)
        wrong = next((lab for lab in others if lab != labels[i]), labels[i])
        starts += [mid]
        stops += [mid + 6.0]
        labels += [wrong]
        order = sorted(range(len(starts)), key=lambda j: starts[j])
        import numpy as np

        manual = type(auto)(name="manual", source="manual:screens",
                            start_s=np.array([starts[j] for j in order]), stop_s=np.array([stops[j] for j in order]),
                            label=[labels[j] for j in order], individual=[""] * len(order))
        s.set_manual_score(key, manual)
        first = int(review._zone_tl.frame[0])
        review.seek_frame(first)
        wait_until(lambda: review.current == first, 30, "the first frame")
        review.jump_difference(1)
        wait_until(lambda: review.current == review._requested, 30, "the first difference")
        review.seek_frame(review.current + 40)
        wait_until(lambda: review.current == review._requested, 30, "a frame inside the difference")
        grab("6_review_watch_scored")
        s.set_manual_score(key, None)
    win.go(VALIDATE)


def explore_screens(win, validate, s, key: str, grab) -> None:  # noqa: ANN001
    """The Validate card for exploration scored by hand, before and after a stand-in scoring: the
    software's own exploration, each change 0.3 s later (a person presses after seeing it). The drawn
    mouse never explores an object, so 6 s in the middle say object 1 by hand, which the software does
    not. The stand-in is taken away again so that later screens are unchanged."""
    import numpy as np

    from vole.tracks import IntervalLayer

    r = s.results[key]
    w0, w1 = r.analysis.result.window_s
    from PySide6.QtWidgets import QApplication

    side = validate.side_scroll.verticalScrollBar()

    def scroll_down() -> None:  # after the card has taken its new height
        for _ in range(5):
            QApplication.processEvents()
        side.setValue(side.maximum())

    scroll_down()
    grab("7_validate_explore")
    auto = s.software_exploration(key)
    starts, stops, labels = list(auto.start_s + 0.3), list(auto.stop_s + 0.3), list(auto.label)
    starts[0], stops[-1] = float(w0), float(w1)
    mid = (w0 + w1) / 2
    cut = [(a, b, lab) for a, b, lab in zip(starts, stops, labels, strict=True) if b <= mid - 3.0 or a >= mid + 3.0]
    cut += [(mid - 3.0, mid + 3.0, "object_1")]
    cut.sort()
    s.set_explore_score(key, IntervalLayer(
        name="explore", source="manual:screens", start_s=np.array([c[0] for c in cut]),
        stop_s=np.array([c[1] for c in cut]), label=[c[2] for c in cut], individual=[""] * len(cut)))
    scroll_down()
    grab("7_validate_explore_scored")
    print(validate.explore_words.text(), flush=True)
    win.appearance.setCurrentIndex(win.appearance.findData("dark"))
    scroll_down()
    grab("7_validate_explore_scored")
    win.appearance.setCurrentIndex(win.appearance.findData("light"))
    s.set_explore_score(key, None)
    side.setValue(0)


def compartment_validate_screens(validate, s, key: str, grab, out: Path, prefix: str) -> None:  # noqa: ANN001
    """The Validate step of a compartment test: the scoring window cropped to the first mouse after
    a few keys, then a stand-in hand scoring of that mouse (the software's still and moving, each
    change 0.5 s later, as a person presses after seeing it, and 6 s of the wrong state in the middle
    of the software's longest stretch), the page with the comparison, and the whole video at the first difference of 1 s
    or more. The stand-in is taken away again so that later screens are unchanged."""
    import numpy as np

    from vole.app import theme
    from vole.scoring import IMMOBILE, MOBILE, immobility_layer
    from vole.tracks import IntervalLayer

    r = s.results[key]
    validate.mouse_combo.setCurrentIndex(0)
    w0, w1 = r.analysis.results_by_animal[0][1].window_s
    d = validate.make_score_dialog()
    d.show()
    keys = d.scheme.behaviours[0].key, "M"
    for t, k in ((w0, keys[1]), (w0 + 20.0, keys[0]), (w0 + 31.0, keys[1]), (w0 + 36.0, keys[0])):
        d.seek_time(t)
        d.press_key(k)
    at = min(w0 + 40.0, w1)  # the window can be shorter than 40 s
    d.seek_time(at)
    index = s.video(key).index
    wait_until(lambda: d._shown == index.frame_at_time(at), 30, "the scoring frame")
    d.grab().save(str(out / f"{prefix}_7_score_by_hand_{theme.current().name}.png"))
    d.reject()
    imm = s.immobility_of(key, 0)
    auto = immobility_layer(r.analysis.tracks.time_s, imm.known, imm.immobile, (w0, w1))
    starts, stops, labels = auto.start_s.copy(), auto.stop_s.copy(), list(auto.label)
    starts[1:] += 0.5
    stops[:-1] += 0.5
    i = int(np.argmax(stops - starts))
    wrong_at = (starts[i] + stops[i]) / 2 - 3.0
    other = MOBILE if labels[i] == IMMOBILE else IMMOBILE
    starts, stops = list(starts), list(stops)
    starts.insert(i + 1, wrong_at)
    stops.insert(i + 1, wrong_at + 6.0)
    labels.insert(i + 1, other)
    manual = IntervalLayer(name="manual", source="manual:screens", start_s=np.array(starts), stop_s=np.array(stops),
                           label=labels, individual=[""] * len(labels))
    s.set_mouse_score(key, 0, manual)
    grab("7_validate_scored")
    validate.watch()
    first = int(validate.timeline.frame[0])
    validate.watch_frame(first)
    wait_until(lambda: validate.shown_frame == first, 30, "the first frame")
    validate.jump_difference(1)
    diffs = validate.timeline.differences(1.0)
    if diffs:
        wait_until(lambda: validate.shown_frame == diffs[0]["frame"], 30, "the first difference")
    validate.watch_frame((validate._wanted or 0) + 25)
    wait_until(lambda: validate.shown_frame == validate._wanted, 30, "a frame inside the difference")
    grab("7_validate_watch_scored")
    s.set_mouse_score(key, 0, None)
    validate.watch_frame(index.frame_at_time(w0 + (w1 - w0) / 2))
    wait_until(lambda: validate.shown_frame == validate._wanted, 30, "a frame of the whole video")
    grab("7_validate_watch")
    validate.watch(False)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--maze", choices=("both", "y", "plus", "tst", "fst", "fz", "of", "zm", "ld", "wm", "pp", "bm", "tm", "cu",
                                        "no", "ol", "tc", "hb", "new", "pose", "so", "bh", "ex"),
                    default="both")
    ap.add_argument("--video", default=None, help="the plus-maze video")
    ap.add_argument("--y-video", default=Y_VIDEO)
    ap.add_argument("--tst-video", default=TST_VIDEO)
    ap.add_argument("--out", default="eval/out/app_screens")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    from PySide6.QtGui import QFont
    from PySide6.QtWidgets import QApplication

    from vole.app import theme

    app = QApplication.instance() or QApplication([])
    if sys.platform == "win32":
        app.setFont(QFont("Segoe UI"))  # what the window uses on screen
    code = 0
    if args.maze in ("both", "y"):
        theme.apply(app, "light")
        code |= y_pass(Path(args.y_video), out)
    if args.maze in ("both", "plus"):
        theme.apply(app, "light")
        video = Path(args.video) if args.video else sorted(Path("20261012/epm").glob("*.mp4"))[0]
        code |= batch_pass(sorted(Path("20261012/epm").glob("*.mp4"))[:2], out)
        code |= plus_pass(video, out)
    if args.maze in ("both", "tst"):
        theme.apply(app, "light")
        code |= tst_pass(Path(args.tst_video), out)
    if args.maze == "fst":  # a Sturman et al. (2020) video, one compartment around the beaker of the top view
        from vole.app.arena_fit import CompartmentsFit

        theme.apply(app, "light")
        code |= tst_pass(Path("eval/data/sturman/FST_1.mp4"), out, "forced_swim", "f",
                         CompartmentsFit(left=90, top=215, right=285, bottom=405, n=1, gap_px=0))
    if args.maze == "fz":  # freezing's words and screens on a tail-suspension video (no fear-conditioning
        # video is at hand): the interface only, not a test of freezing
        theme.apply(app, "light")
        code |= tst_pass(Path(args.tst_video), out, "freezing", "fz")
    if args.maze == "pose":  # pose mode on Sturman et al.'s open-field video OFT_11
        theme.apply(app, "light")
        code |= pose_pass(out)
    if args.maze == "bh":  # the Behaviours window on four drawn plus-maze videos
        theme.apply(app, "light")
        code |= behaviours_pass(out)
    if args.maze == "ex":  # the first start: the guide, help, and the example video end to end
        theme.apply(app, "light")
        code |= example_pass(out)
    if args.maze == "so":  # the social test on a drawn video of two mice
        theme.apply(app, "light")
        code |= social_pass(out)
    for prefix in ("of", "zm", "ld", "wm", "pp", "bm", "tm", "cu", "no", "ol", "tc", "hb"):  # drawn videos: the real ones are not in 20261012/
        if args.maze in (prefix, "new"):
            theme.apply(app, "light")
            code |= position_pass(prefix, out)
    return code


def batch_pass(videos: list[Path], out: Path) -> int:
    """Several videos: the list with animals and groups typed in, and the Arena step's camera card
    (``b_*.png``). Nothing is analysed."""
    from vole.app import theme
    from vole.app.arena_fit import PlusMazeFit
    from vole.app.page_videos import ANIMAL, GROUP
    from vole.app.threads import busy_tasks
    from vole.app.window import MainWindow

    if len(videos) < 2:
        print("batch screens skipped: two videos are needed")
        return 0
    win = MainWindow(appearance="light")
    win.resize(*SIZE)
    win.show()
    s = win.session
    page, arena_page = win.pages[0], win.pages[2]

    def grab(name: str) -> None:
        wait_until(lambda: busy_tasks() == 0, 300, "background tasks")
        path = out / f"b_{name}_{theme.current().name}.png"
        win.grab().save(str(path))
        print("saved", path, flush=True)

    page.add_files(videos)
    wait_until(lambda: len(s.good_videos) == len(videos), 60, "the videos to be read")
    for row, (animal, group) in enumerate((("M1", "control"), ("M2", "treated"), ("M3", "treated"))[:len(videos)]):
        page.table.item(row, ANIMAL).setText(animal)  # as typed: the table reports it to the session
        page.table.item(row, GROUP).setText(group)
    grab("1_videos_named")
    win.advance(0)
    win.advance(1)
    s.set_fit(PlusMazeFit(centre=(585, 360), arm_width_px=52, open_axis="horizontal", arm_length_cm=30.0,
                          arm_lengths_px={"left": 268, "right": 268, "up": 320, "down": 316}))
    arena_page.refresh()
    wait_until(lambda: arena_page.editor.image() is not None, 30, "the arena frame")
    wait_until(lambda: not s.videos_to_compare() and arena_page._camera_running is None, 300, "the camera check")
    grab("3_arena_camera")
    win.close()
    return 0


def y_pass(video: Path, out: Path) -> int:
    """The Y-maze: every step, scoring by hand, and the Results in both themes (``y_*.png``)."""
    from PySide6.QtWidgets import QScrollArea

    from vole.app import theme
    from vole.app.arena_fit import YMazeFit
    from vole.app.score_by_hand import ScoreByHandDialog
    from vole.app.threads import busy_tasks
    from vole.app.window import MainWindow
    from vole.scoring import zone_group_layer

    win = MainWindow(appearance="light")
    win.resize(*SIZE)
    win.show()
    s = win.session
    videos, assay, arena_page, check, run, review, validate, results = win.pages

    def grab(name: str) -> None:
        wait_until(lambda: busy_tasks() == 0, 300, "background tasks")
        path = out / f"y_{name}_{theme.current().name}.png"
        win.grab().save(str(path))
        print("saved", path, flush=True)

    t_start = time.monotonic()
    videos.add_files([video])
    wait_until(lambda: s.is_complete(0), 60, "the video to be read")
    grab("1_videos")
    win.advance(0)
    assay.assay_buttons["y_maze_alternation"].click()  # as the user would
    grab("2_assay")
    win.advance(1)
    # the hand fit of eval/tools/ymaze_real.py: arm A down, B up right, C up left; 50 cm assumed
    fit = YMazeFit(centre=(632, 302), arm_width_px=116, arm_lengths_px={k: 400 for k in "abc"},
                   rotation_deg=180, clockwise=False, arm_length_cm=50.0)
    s.set_fit(fit)
    arena_page.refresh()
    wait_until(lambda: arena_page.editor.image() is not None, 30, "the arena frame")
    grab("3_arena")
    win.resize(1100, 700)
    grab("3_arena_smallest")
    win.resize(*SIZE)
    win.advance(2)
    check.start_check()
    wait_until(lambda: s.check_done, 300, "the tracking check")
    grab("4_check")
    win.advance(3)
    s.out_dir = out / "y_results"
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
    wait_until(lambda: review.view.image() is not None and review.start_view.image() is not None, 30,
               "the review frames")
    grab("6_review")
    r = s.results[key]
    index = s.video(key).index
    w0, w1 = r.analysis.result.window_s
    win.advance(5)

    # Score by hand: the window after a few keys
    d = ScoreByHandDialog(s.video(key).path, index, (w0, w1), scheme=s.scoring_scheme(), parent=win)
    d.resize(1100, 720)
    d.show()
    for t, k in ((w0, "B"), (w0 + 4.0, "X"), (w0 + 7.0, "C")):
        d.seek_time(t)
        d.press_key(k)
    d.seek_time(w0 + 9.0)
    wait_until(lambda: d._shown == index.frame_at_time(w0 + 9.0), 30, "the scoring frame")
    d.grab().save(str(out / f"y_7_score_by_hand_{theme.current().name}.png"))
    print("saved score-by-hand window", flush=True)
    d.reject()
    # A stand-in for a person's scoring: the software's own zones, each change 0.4 s earlier
    # (people press as the animal crosses), so the Results show the comparison lines.
    auto = zone_group_layer(r.analysis.result, s.arena())
    starts = auto.start_s.copy()
    starts[1:] -= 0.4
    stops = auto.stop_s.copy()
    stops[:-1] -= 0.4
    manual = type(auto)(name="manual", source="manual:screens", start_s=starts, stop_s=stops,
                        label=list(auto.label), individual=list(auto.individual))
    s.set_manual_score(key, manual)

    wait_until(lambda: validate.current_frame() is not None and
               validate.shown_frame == validate.current_frame().frame, 30, "the first check picture")
    grab("7_validate_start")

    def tracked(frame: int) -> tuple[float, float] | None:
        row = int(r.tracks.frame.searchsorted(frame))
        xy = r.tracks.point("body_centre")[row]
        return (float(xy[0]), float(xy[1])) if bool((xy == xy).all()) else None

    while validate.mode == "check":
        f = validate.current_frame()
        wait_until(lambda f=f: validate.shown_frame == f.frame, 30, "a check picture")
        if validate.pos == 7:
            grab("7_validate_mid")
        xy = tracked(f.frame)
        if xy is None:
            validate.cannot_tell()
        else:
            validate.click(xy[0] + 3.0, xy[1] - 2.0)
    wait_until(lambda: validate.shown_frame is not None, 30, "the result picture")
    grab("7_validate_result")
    watch_screens(validate, s, key, grab, with_stand_in=False)
    win.advance(6)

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
    results.body.grab().save(str(out / "y_8_results_full_light.png"))
    results.export()
    wait_until(lambda: results.status.text().startswith(("Saved", "Export failed")), 120, "the export")
    print(results.status.text())

    win.appearance.setCurrentIndex(win.appearance.findData("dark"))
    for step, name in enumerate(("1_videos", "2_assay", "3_arena", "4_check", "5_run", "6_review",
                                 "7_validate_result", "8_results")):
        assert win.go(step), f"step {step} could not be shown"
        if step == 2:
            wait_until(lambda: arena_page.editor.image() is not None, 30, "the arena frame")
        if step == 7:
            wait_until(results_ready, 120, "results")
        grab(name)
        if step == 7:
            results_trust("8_results_trust")
    results.body.grab().save(str(out / "y_8_results_full_dark.png"))
    win.appearance.setCurrentIndex(win.appearance.findData("light"))

    res = r.analysis.result
    summary = {
        "video": Path(key).name,
        "trial_start_s": round(w0, 2), "window_end_s": round(w1, 2),
        "start_source": r.analysis.record["analysis"]["start_source"],
        "texts": dict(res.texts),
        "measures": {k: (round(x, 2) if x == x else None) for k, x in res.values.items()},
        "warnings": list(res.warnings),
        "entry_rules": [(name, {k: (round(x, 2) if isinstance(x, float) else x) for k, x in vals.items()})
                        for name, vals in r.comparison],
        "hand_scoring_stand_in": r.sequence_comparison,
        "check": r.validation["random"] if r.validation else None,
        "seconds": round(time.monotonic() - t_start, 1),
    }
    (out / "y_summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    print(json.dumps(summary, indent=1, default=str))
    win.close()
    return 0


def tst_pass(video: Path, out: Path, assay_id: str = "tail_suspension", prefix: str = "t", fit=None) -> int:  # noqa: ANN001
    """Tail suspension: every step on the owner's first video, in both themes (``t_*.png``). Forced swim
    (``assay_id="forced_swim"``, ``prefix="f"``) takes the same steps on a Sturman et al. video."""
    from vole.app import theme
    from vole.app.arena_fit import CompartmentsFit
    from vole.app.session import REVIEW, VALIDATE
    from vole.app.threads import busy_tasks
    from vole.app.window import MainWindow

    win = MainWindow(appearance="light")
    win.resize(*SIZE)
    win.show()
    s = win.session
    videos, assay, arena_page, check, run, _, _, results = win.pages

    def grab(name: str) -> None:
        wait_until(lambda: busy_tasks() == 0, 300, "background tasks")
        path = out / f"{prefix}_{name}_{theme.current().name}.png"
        win.grab().save(str(path))
        print("saved", path, flush=True)

    t_start = time.monotonic()
    videos.add_files([video])
    wait_until(lambda: s.is_complete(0), 60, "the video to be read")
    grab("1_videos")
    win.advance(0)
    assay.assay_buttons[assay_id].click()  # as the user would
    grab("2_assay")
    win.advance(1)
    s.set_fit(fit or CompartmentsFit(left=192, top=15, right=1038, bottom=615, n=4, gap_px=18))
    arena_page.refresh()
    wait_until(lambda: arena_page.editor.image() is not None, 30, "the arena frame")
    grab("3_arena")
    win.resize(1100, 700)
    grab("3_arena_smallest")
    win.resize(*SIZE)
    win.advance(2)
    check.start_check()
    wait_until(lambda: s.check_done, 300, "the tracking check")
    grab("4_check")
    win.advance(3)
    s.out_dir = out / f"{prefix}_results"
    run.refresh()
    grab("5_run_before")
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
    review = win.page_for(REVIEW)
    wait_until(lambda: review.view.image() is not None, 30, "the review frame")
    r = s.results[key]
    w1 = r.analysis.results_by_animal[0][1].window_s[0]
    review.seek_time(w1 + 100.0)
    wait_until(lambda: abs(review.timeline.position - (w1 + 100.0)) < 0.5, 30, "the review frame")
    grab("6_review")
    if review.mouse_combo.count() > 2:
        review.mouse_combo.setCurrentIndex(2)
        grab("6_review_third_mouse")
    win.resize(1100, 700)
    grab("6_review_smallest")
    win.resize(*SIZE)
    win.advance(5)
    validate = win.page_for(VALIDATE)
    wait_until(lambda: validate.shown_frame is not None, 30, "the validate frame")
    grab("7_validate")
    compartment_validate_screens(validate, s, key, grab, out, prefix)
    win.resize(1100, 700)
    grab("7_validate_smallest")
    win.resize(*SIZE)
    win.advance(6)
    wait_until(lambda: key in results._tile_pictures, 120, "the gallery picture")
    grab("8_results")
    from PySide6.QtWidgets import QScrollArea

    area = results.findChild(QScrollArea)
    if area is not None and hasattr(area, "verticalScrollBar"):
        area.verticalScrollBar().setValue(area.verticalScrollBar().maximum())
        grab("8_results_end")
        area.verticalScrollBar().setValue(0)
    results.body.grab().save(str(out / f"{prefix}_8_results_full_light.png"))
    results.export()
    wait_until(lambda: results.status.text().startswith(("Saved", "Export failed")), 120, "the export")
    print(results.status.text())

    win.appearance.setCurrentIndex(win.appearance.findData("dark"))
    for step, name in enumerate(("1_videos", "2_assay", "3_arena", "4_check", "5_run", "6_review",
                                 "7_validate", "8_results")):
        assert win.go(step), f"step {step} could not be shown"
        if step == 2:
            wait_until(lambda: arena_page.editor.image() is not None, 30, "the arena frame")
        if step == 5:
            wait_until(lambda: review.view.image() is not None, 30, "the review frame")
        if step == 6:
            wait_until(lambda: validate.shown_frame is not None, 30, "the validate frame")
        grab(name)
        if step == 6:
            compartment_validate_screens(validate, s, key, grab, out, prefix)
    results.body.grab().save(str(out / f"{prefix}_8_results_full_dark.png"))
    win.appearance.setCurrentIndex(win.appearance.findData("light"))

    summary = {
        "video": Path(key).name,
        "mice": [{"name": n, "window_s": [round(x, 1) for x in res.window_s],
                  "measures": {k: (round(x, 2) if x == x else None) for k, x in res.values.items()},
                  "warnings": list(res.warnings)} for n, res in r.analysis.results_by_animal],
        "seconds": round(time.monotonic() - t_start, 1),
    }
    (out / f"{prefix}_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    win.close()
    return 0


def example_pass(out: Path) -> int:
    """The first start on a fresh settings folder: the welcome card, help, and the example video through
    every step with the guide on (pictures ``ex_``). The arena is fitted from Sturman's DeepLabCut maze points
    when they are downloaded (``eval/data/sturman_dlc``), else from a hand fit."""
    import shutil
    import tempfile

    from vole.app import recent, theme
    from vole.app.arena_fit import PlusMazeFit
    from vole.app.threads import busy_tasks
    from vole.app.window import MainWindow

    cfg = Path(tempfile.mkdtemp(prefix="vole_first_run_"))
    os.environ["VOLE_CONFIG_DIR"] = str(cfg)
    assert recent.config_dir() == cfg
    win = MainWindow(appearance="light")
    win.resize(*SIZE)
    win.show()
    s = win.session
    videos, assay, arena_page, check, run, review, validate, results = win.pages

    def grab(name: str, widget=None) -> None:  # noqa: ANN001
        wait_until(lambda: busy_tasks() == 0, 300, "background tasks")
        path = out / f"ex_{name}_{theme.current().name}.png"
        (widget or win).grab().save(str(path))
        print("saved", path, flush=True)

    assert win.first_run and win.guide.isVisible(), "the guide should be on at the first start"
    grab("0_welcome")
    win.show_help("start")
    wait_until(lambda: True, 2, "help")
    grab("0_help", win._help)
    win._help.show_topic("accuracy")
    grab("0_help_accuracy", win._help)
    win._help.close()
    folder = out / "example_folder"
    shutil.rmtree(folder, ignore_errors=True)
    assert videos.add_example(folder)
    wait_until(lambda: s.is_complete(0), 60, "the example to be read")
    grab("1_videos")
    win.advance(0)
    s.set_assay_choice("elevated_plus_maze")
    assay.refresh()
    grab("2_assay")
    win.advance(1)
    fit = PlusMazeFit(centre=(640, 470), arm_width_px=60, open_axis="horizontal", arm_length_cm=30.0,
                      arm_lengths_px={"left": 320, "right": 320, "up": 320, "down": 320})
    dlc = Path("eval/data/sturman_dlc/EPM/EPM_6.csv")
    if dlc.is_file():
        sys.path.insert(0, str(Path(__file__).parent))
        import sturman_dlc

        fit = sturman_dlc.plus_fit(sturman_dlc.read_dlc(dlc))
        print("fit from DeepLabCut's maze points:", fit, flush=True)
    s.set_fit(fit)
    arena_page.refresh()
    wait_until(lambda: arena_page.editor.image() is not None, 30, "the arena frame")
    grab("3_arena")
    win.advance(2)
    check.start_check()
    wait_until(lambda: s.check_done, 300, "the tracking check")
    grab("4_check")
    win.advance(3)
    run.refresh()
    t0 = time.monotonic()
    run.start()
    wait_until(lambda: s.run_finished(), 900, "the analysis")
    print(f"example analysed in {time.monotonic() - t0:.0f} s", flush=True)
    grab("5_run")
    failed = [r.message for r in s.results.values() if r.status != "done"]
    if failed:
        print("FAILED:", failed)
        return 1
    win.advance(4)
    wait_until(lambda: review.view.image() is not None, 30, "the review frame")
    grab("6_review")
    win.advance(5)
    grab("7_validate")
    win.advance(6)
    grab("8_results")
    key = s.good_videos[0].key
    r = s.results[key]
    print("window", [round(x, 1) for x in r.analysis.result.window_s], "measures",
          {k: round(v, 2) for k, v in list(r.analysis.result.values.items())[:8]}, flush=True)
    theme.apply(QApplication_instance(), "dark")
    win.set_appearance("dark")
    grab("8_results")
    win.close()
    return 0


def QApplication_instance():  # noqa: ANN201, N802
    from PySide6.QtWidgets import QApplication

    return QApplication.instance()


def plus_pass(video: Path, out: Path) -> int:
    """The elevated plus maze: every step and the trust tools, in both themes."""
    from PySide6.QtWidgets import QScrollArea

    from vole.app import theme
    from vole.app.arena_fit import PlusMazeFit
    from vole.app.threads import busy_tasks
    from vole.app.window import MainWindow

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
    win.advance(5)
    # the comparison with the tracking is on the Validate step since the second review (2026-11-24)
    validate.hand_card.update_words()
    print(validate.hand_card.words.text())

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
    watch_screens(validate, s, key, grab, with_stand_in=True)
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



# ---------------------------------------------------------------------------- milestone 4 tests
# Drawn videos (vole.synth) of the open field, zero maze and light/dark box, with the fits that
# match how the generator draws them (centred in a 640 x 480 frame).
POSITION_TESTS = {
    "of": ("open_field", "standard_open_field_10min"),
    "zm": ("zero_maze", "standard_zero_maze_5min"),
    "ld": ("light_dark_box", "covered_light_dark_5min"),
    "wm": ("water_maze", "standard_water_maze_60s"),
    "pp": ("place_preference", "standard_place_preference_15min"),
    "bm": ("barnes_maze", "standard_barnes_maze_3min"),
    "tm": ("t_maze_alternation", "standard_t_maze_3min"),
    "cu": ("custom", "standard_open_field_10min"),  # a test built in the builder, on the drawn open field
    # the tests explored with the nose, on the drawn open field (objects and holes are only drawn over it: the
    # drawn mouse never explores them) and, for the three-chamber box, on the drawn place-preference box
    "no": ("novel_object", "standard_open_field_10min"),
    "ol": ("object_location", "standard_open_field_10min"),
    "tc": ("three_chamber_sociability", "standard_place_preference_15min"),
    "hb": ("hole_board", "standard_open_field_10min"),
}
CHOICE_PREFIXES = {"no": "object_2", "ol": "object_1", "tc": "right"}  # the per-video choice given late


def corners_test():  # noqa: ANN201 - vole.measures.builder.BuiltTest
    """A test as a user would build it: two 10 cm squares in opposite corners of the open field."""
    from vole.measures.builder import BuiltTest

    return BuiltTest(
        name="Corner preference", zones=["corner_a", "corner_b"], duration_s=None, entry_depth_cm=1.0,
        notes="Drawn open field, 40 cm; corners of 10 cm.",
        measures=[("time_in", {"zones": ("corner_a",), "label": "Time in corner A", "id": "corner_a_time"}),
                  ("time_in", {"zones": ("corner_b",), "label": "Time in corner B", "id": "corner_b_time"}),
                  ("entries", {"zones": ("corner_a",), "label": "Entries into corner A", "id": "corner_a_entries"}),
                  ("entries", {"zones": ("corner_b",), "label": "Entries into corner B", "id": "corner_b_entries"}),
                  ("latency", {"zones": ("corner_b",), "label": "Latency to corner B", "capped": True}),
                  ("formula", {"label": "Corner A minus corner B", "expression": "corner_a_time - corner_b_time",
                               "unit": "s"}),
                  ("distance_total", {"label": "Distance travelled"})])


def corners_fit(drawn_b: int = 4):  # noqa: ANN201 - vole.app.arena_fit.CustomFit
    """The drawing of :func:`corners_test` over the drawn open field (10 px per cm, 40 cm side),
    with ``drawn_b`` corners of corner B clicked so far."""
    from vole.app.arena_fit import CustomFit

    cx, cy, h, a = 319.5, 239.5, 200.0, 100.0
    x0, y0, x1, y1 = cx - h, cy - h, cx + h, cy + h
    sq = lambda x, y: [(x, y), (x + a, y), (x + a, y + a), (x, y + a)]  # noqa: E731
    return CustomFit(floor=[(x0, y0), (x1, y0), (x1, y1), (x0, y1)], zone_names=["corner_a", "corner_b"],
                     zones={"corner_a": sq(x0, y0), "corner_b": sq(x1 - a, y1 - a)[:drawn_b]},
                     scale_a=(x0, y0 - 8.0), scale_b=(x1, y0 - 8.0), scale_cm=40.0 if drawn_b == 4 else None,
                     selected="corner_b")


def position_fit(assay_id: str):  # noqa: ANN201
    from vole.app.arena_fit import (
        LightDarkFit,
        OpenFieldFit,
        PlacePrefFit,
        WaterMazeFit,
        ZeroMazeFit,
    )

    cx, cy = 319.5, 239.5
    if assay_id == "custom":
        return corners_fit()
    if assay_id in ("novel_object", "object_location", "hole_board"):  # the drawn open field: 40 cm, 10 px per cm
        from vole.app.arena_fit_objects import HoleBoardFit, ObjectBoxFit

        h = 200.0
        corners = [(cx - h, cy - h), (cx + h, cy - h), (cx + h, cy + h), (cx - h, cy + h)]
        if assay_id == "hole_board":
            return HoleBoardFit(corners=corners, holes=4, hole_diameter_frac=0.08, side_cm=40.0)
        return ObjectBoxFit(corners=corners, objects=[(cx - 100.0, cy - 100.0, 30.0), (cx + 100.0, cy + 100.0, 30.0)],
                            side_cm=40.0)
    if assay_id.startswith("three_chamber"):  # the drawn place-preference box: 50 x 20 cm at 10 px per cm
        from vole.app.arena_fit_objects import ThreeChamberFit

        a, b = 250.0, 100.0
        return ThreeChamberFit(corners=[(cx - a, cy - b), (cx + a, cy - b), (cx + a, cy + b), (cx - a, cy + b)],
                               cup_radius_frac=0.25, length_cm=50.0)
    if assay_id == "t_maze_alternation":  # 35 cm arms 7 cm wide at 6 px per cm, the junction near the top
        from vole.app.arena_fit import TMazeFit

        return TMazeFit(centre=(cx, 134.5), arm_width_px=42.0,
                        arm_lengths_px={"left": 210.0, "right": 210.0, "up": 210.0, "down": 210.0},
                        arm_length_cm=35.0)
    if assay_id == "barnes_maze":  # a 122 cm table at 3.5 px per cm, the target hole on the right
        from vole.app.arena_fit import BarnesFit

        r = 61.0 * 3.5
        return BarnesFit(centre=(cx, cy), radius_px=r, target=(cx + r - 1.2 * 5.0 * 3.5, cy), diameter_cm=122.0,
                         holes=40)
    if assay_id == "place_preference":  # 50 x 20 cm at 10 px per cm, walls at 40% and 60%
        a, b = 250.0, 100.0
        return PlacePrefFit(corners=[(cx - a, cy - b), (cx + a, cy - b), (cx + a, cy + b), (cx - a, cy + b)],
                            length_cm=50.0)
    if assay_id == "water_maze":  # a 120 cm pool at 3.6 px per cm, the platform half a radius to the right
        r = 60.0 * 3.6
        return WaterMazeFit(centre=(cx, cy), radius_px=r, platform=(cx + r / 2, cy), diameter_cm=120.0)
    if assay_id == "open_field":
        h = 200.0
        return OpenFieldFit(corners=[(cx - h, cy - h), (cx + h, cy - h), (cx + h, cy + h), (cx - h, cy + h)],
                            side_cm=40.0)
    if assay_id == "zero_maze":
        return ZeroMazeFit(centre=(cx, cy), outer_radius_px=200.0, track_width_px=48.0, diameter_cm=50.0)
    a, b = 225.0, 150.0
    return LightDarkFit(corners=[(cx - a, cy - b), (cx + a, cy - b), (cx + a, cy + b), (cx - a, cy + b)],
                        length_cm=45.0)


def position_video(scenario_name: str, seconds: float, out: Path) -> Path:
    from dataclasses import replace

    from vole.synth import assay_scenarios, render_scenario

    sc = replace(assay_scenarios()[scenario_name], duration_s=seconds)
    return Path(render_scenario(sc, out / "videos" / scenario_name).video_path)


def position_pass(prefix: str, out: Path, seconds: float = 60.0) -> int:
    """One of the milestone 4 tests on a drawn video: every step and the Results in both themes
    (``of_*.png``, ``zm_*.png``, ``ld_*.png``, ``wm_*.png``)."""
    from PySide6.QtWidgets import QScrollArea

    from vole.app import theme
    from vole.app.threads import busy_tasks
    from vole.app.window import MainWindow

    assay_id, scenario_name = POSITION_TESTS[prefix]
    video = position_video(scenario_name, seconds, out)
    win = MainWindow(appearance="light")
    win.resize(*SIZE)
    win.show()
    s = win.session
    videos, assay, arena_page, check, run, review, validate, results = win.pages

    def grab(name: str) -> None:
        wait_until(lambda: busy_tasks() == 0, 300, "background tasks")
        path = out / f"{prefix}_{name}_{theme.current().name}.png"
        win.grab().save(str(path))
        print("saved", path, flush=True)

    videos.add_files([video])
    wait_until(lambda: s.is_complete(0), 60, "the video to be read")
    win.advance(0)
    assay.assay_buttons[assay_id].click()
    if prefix == "cu":  # a test built in the builder: the card before and after, and the builder itself
        from vole.app.test_builder import TestBuilderDialog

        grab("2_assay_empty")
        assert not assay.next_button.isEnabled()
        dialog = TestBuilderDialog(corners_test(), win)
        dialog.resize(1100, 700)
        dialog.show()
        wait_until(lambda: dialog.isVisible(), 10, "the builder")
        dialog.grab().save(str(out / f"cu_2_builder_{theme.current().name}.png"))
        area = dialog.findChild(QScrollArea)
        area.verticalScrollBar().setValue(area.verticalScrollBar().maximum())
        dialog.grab().save(str(out / f"cu_2_builder_end_{theme.current().name}.png"))
        dialog.name_edit.setText("")
        dialog.grab().save(str(out / f"cu_2_builder_invalid_{theme.current().name}.png"))
        dialog.set_test(corners_test())
        dialog.close()
        empty = TestBuilderDialog(None, win)
        empty.resize(1100, 700)
        empty.show()
        wait_until(lambda: empty.isVisible(), 10, "the empty builder")
        empty.grab().save(str(out / f"cu_2_builder_new_{theme.current().name}.png"))
        empty.close()
        assert assay.use_test(corners_test())
    grab("2_assay")
    win.advance(1)
    arena_page.refresh()
    wait_until(lambda: arena_page.editor.image() is not None, 30, "the arena frame")
    grab("3_arena_default")
    if prefix == "cu":  # half way through drawing corner B, no scale yet
        s.set_fit(corners_fit(drawn_b=2))
        arena_page.refresh()
        grab("3_arena_drawing")
    s.set_fit(position_fit(assay_id))
    arena_page.refresh()
    grab("3_arena")
    if prefix == "wm":  # the pool's sizes in cm, below the real diameter
        side = arena_page.findChild(QScrollArea)
        side.verticalScrollBar().setValue(side.verticalScrollBar().maximum())
        grab("3_arena_sizes")
        side.verticalScrollBar().setValue(0)
    if prefix == "pp":  # the drug-paired side of this video, said on the Arena step
        arena_page.cpp_right.click()
        assert s.good_videos[0].paired_side == "right"
        grab("3_arena_paired")
    win.advance(2)
    check.start_check()
    wait_until(lambda: s.check_done, 300, "the tracking check")
    grab("4_check")
    win.advance(3)
    s.out_dir = out / f"{prefix}_results"
    run.refresh()
    run.start()
    wait_until(lambda: s.run_finished(), 900, "the analysis")
    failed = [r.message for r in s.results.values() if r.status != "done"]
    if failed:
        print("FAILED:", failed)
        return 1
    key = s.good_videos[0].key
    r = s.results[key]
    win.advance(4)
    wait_until(lambda: review.view.image() is not None, 30, "the review frame")
    grab("6_review")
    win.advance(5)
    wait_until(lambda: validate.current_frame() is not None, 30, "the first check picture")
    grab("7_validate_start")

    def tracked(frame: int) -> tuple[float, float] | None:
        row = int(r.tracks.frame.searchsorted(frame))
        xy = r.tracks.point("body_centre")[row]
        return (float(xy[0]), float(xy[1])) if bool((xy == xy).all()) else None

    while validate.mode == "check":
        f = validate.current_frame()
        wait_until(lambda f=f: validate.shown_frame == f.frame, 30, "a check picture")
        xy = tracked(f.frame)
        if xy is None:
            validate.cannot_tell()
        else:
            validate.click(xy[0] + 3.0, xy[1] - 2.0)
    wait_until(lambda: validate.shown_frame is not None, 30, "the result picture")
    grab("7_validate_result")
    if prefix in ("pp", "bm", "tm", "cu"):
        watch_screens(validate, s, key, grab, with_stand_in=True)
    if prefix == "no":
        explore_screens(win, validate, s, key, grab)
    win.advance(6)

    def results_ready() -> bool:
        from vole.app.page_results import has_rule_table

        return (key in results._pictures and key in results._sensitivity
                and (s.results[key].comparison is not None or not has_rule_table(s.arena_kind)))

    wait_until(results_ready, 300, "pictures, the entry-rule comparison and the outline check")
    area = results.findChild(QScrollArea)
    grab("8_results")
    area.verticalScrollBar().setValue(area.verticalScrollBar().maximum())
    grab("8_results_end")
    area.verticalScrollBar().setValue(0)
    results.body.grab().save(str(out / f"{prefix}_8_results_full_light.png"))
    results.export()
    wait_until(lambda: results.status.text().startswith(("Saved", "Export failed")), 120, "the export")
    print(results.status.text())
    if prefix in CHOICE_PREFIXES:  # the per-video choice given on the Arena step after the run: measures only
        assert win.go(2), "the Arena step could not be shown"
        wait_until(lambda: arena_page.editor.image() is not None, 30, "the arena frame")
        side = arena_page.findChild(QScrollArea)
        side.verticalScrollBar().setValue(side.verticalScrollBar().maximum())
        (arena_page.choice_a if CHOICE_PREFIXES[prefix] in ("object_1", "left") else arena_page.choice_b).click()
        assert s.good_videos[0].paired_side == CHOICE_PREFIXES[prefix]
        grab("3_arena_choice")
        side.verticalScrollBar().setValue(0)
        assert win.go(7), "the Results step could not be shown"
        wait_until(results_ready, 300, "results after the choice")
        grab("8_results_choice")

    win.appearance.setCurrentIndex(win.appearance.findData("dark"))
    for step, name in ((2, "3_arena"), (7, "8_results")):
        assert win.go(step), f"step {step} could not be shown"
        if step == 2:
            wait_until(lambda: arena_page.editor.image() is not None, 30, "the arena frame")
        if step == 7:
            wait_until(results_ready, 120, "results")
        grab(name)
    win.appearance.setCurrentIndex(win.appearance.findData("light"))
    res = r.analysis.result
    summary = {"video": video.name, "window_s": list(res.window_s),
               "measures": {k: (round(x, 2) if x == x else None) for k, x in res.values.items()},
               "warnings": list(res.warnings),
               "entry_rules": r.comparison, "check": r.validation["random"] if r.validation else None}
    (out / f"{prefix}_summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    print(json.dumps(summary, indent=1, default=str))
    win.close()
    return 0


def social_pass(out: Path, seconds: float = 60.0) -> int:
    """The social test on a drawn video of two look-alike mice sharing an open field (``so_*.png``): the
    Assay step with the number of animals, the Arena, the Check step's note, the Review step with the
    contacts card and a contact chosen (and with every contact shown), the Validate step's message, and the
    Results in two parts, before and after the contacts are answered. Light and dark."""
    from dataclasses import replace

    from PySide6.QtWidgets import QScrollArea

    from vole.app import theme
    from vole.app.threads import busy_tasks
    from vole.app.window import MainWindow
    from vole.synth import render_scenario, social_scenarios

    sc = replace(social_scenarios("test")["social_pair"], duration_s=seconds)
    video = Path(render_scenario(sc, out / "videos" / "social_pair").video_path)
    win = MainWindow(appearance="light")
    win.resize(*SIZE)
    win.show()
    s = win.session
    videos, assay, arena_page, check, run, review, validate, results = win.pages

    def grab(name: str) -> None:
        wait_until(lambda: busy_tasks() == 0, 300, "background tasks")
        path = out / f"so_{name}_{theme.current().name}.png"
        win.grab().save(str(path))
        print("saved", path, flush=True)

    videos.add_files([video])
    wait_until(lambda: s.is_complete(0), 60, "the video to be read")
    key = s.good_videos[0].key
    assay_step = 1
    assay.assay_buttons["social_interaction"].click()  # chosen first, so the Videos step shows its hint
    win.go(0)
    s.set_subject(key, animal="Rex, Tom")  # as typed in the Animal column
    videos.refresh()
    grab("1_videos")
    win.advance(0)
    assay.shared_animals.setValue(2)
    grab("2_assay")
    win.advance(assay_step)
    arena_page.refresh()
    wait_until(lambda: arena_page.editor.image() is not None, 30, "the arena frame")
    s.set_fit(position_fit("open_field"))
    arena_page.refresh()
    grab("3_arena")
    win.advance(2)
    check.start_check()
    wait_until(lambda: s.check_done, 300, "the tracking check")
    grab("4_check")
    win.advance(3)
    s.out_dir = out / "so_results"
    run.refresh()
    grab("5_run_before")
    run.start()
    wait_until(lambda: s.run_finished(), 900, "the analysis")
    failed = [r.message for r in s.results.values() if r.status != "done"]
    if failed:
        print("FAILED:", failed)
        return 1
    contacts = s.contacts(key)
    listed = [i for i, c in enumerate(contacts) if c["listed"]]
    print(f"{len(contacts)} contacts, {len(listed)} listed", flush=True)
    win.advance(4)
    card = review.contacts
    wait_until(lambda: review.view.image() is not None, 30, "the review frame")
    if listed:
        target = contacts[card.selected_index()]["frame"] if card.selected_index() is not None else None
        if target is not None:
            wait_until(lambda: review.current == target, 30, "the frame after the contact")
    grab("6_review")
    card.show_all.setChecked(True)
    grab("6_review_all")
    card.show_all.setChecked(False)
    win.advance(5)
    grab("7_validate")
    win.advance(6)

    def results_ready() -> bool:
        return key in results._pictures

    wait_until(results_ready, 300, "the picture of the paths")
    area = results.findChild(QScrollArea)
    grab("8_results")
    area.verticalScrollBar().setValue(area.verticalScrollBar().maximum())
    grab("8_results_end")
    area.verticalScrollBar().setValue(0)
    results.body.grab().save(str(out / "so_8_results_full_light.png"))
    results.export()
    wait_until(lambda: results.status.text().startswith(("Saved", "Export failed")), 120, "the export")
    print(results.status.text())

    win.appearance.setCurrentIndex(win.appearance.findData("dark"))
    for step, name in ((1, "2_assay"), (2, "3_arena"), (5, "6_review"), (6, "7_validate"), (7, "8_results")):
        assert win.go(step), f"step {step} could not be shown"
        if step == 2:
            wait_until(lambda: arena_page.editor.image() is not None, 30, "the arena frame")
        if step == 5:
            wait_until(lambda: review.view.image() is not None, 30, "the review frame")
        if step == 7:
            wait_until(results_ready, 120, "results")
        grab(name)
    win.appearance.setCurrentIndex(win.appearance.findData("light"))
    # every listed contact answered (names right), then the Results again: no warning about the names
    assert win.go(5)
    for i in listed:
        card.select(i)
        card.answer("right")
    grab("6_review_answered")
    assert win.go(7)
    wait_until(results_ready, 120, "results")
    grab("8_results_answered")
    summary = {"video": video.name, "contacts": len(contacts), "listed": len(listed),
               "animals": {n: {k: (round(v, 2) if v == v else None) for k, v in r.values.items()}
                           for n, r in s.results[key].analysis.results_by_animal}}
    (out / "so_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    win.close()
    return 0


POSE_VIDEO = "eval/data/sturman/OFT_11.mp4"
POSE_CSV = "eval/data/sturman_dlc/OFT/OFT_11.csv"
POSE_MODEL = "eval/out/pose_general/general_2lab.onnx"


def pose_pass(out: Path) -> int:
    """Pose mode on Sturman et al.'s open-field video OFT_11 (``p_*.png``): the DeepLabCut import dialog,
    the Run step with imported points, the Review, Validate and Results steps on them, the Run step's
    line for the general pose model, and the labelling window with frames labelled from the DeepLabCut
    file and a 2-step training finished. Light and dark."""
    import numpy as np
    from PySide6.QtWidgets import QApplication, QScrollArea

    from vole.app import theme
    from vole.app.arena_fit import OpenFieldFit
    from vole.app.threads import busy_tasks
    from vole.app.window import MainWindow
    from vole.pose.importers import read_dlc_results

    video, csv, model = Path(POSE_VIDEO), Path(POSE_CSV), Path(POSE_MODEL)
    for p in (video, csv, model):
        if not p.exists():
            print("pose screens skipped: missing", p)
            return 1
    table = read_dlc_results(csv)
    corners = [tuple(float(v) for v in np.nanmedian(table.xy[:, 0, table.points.index(k)], axis=0))
               for k in ("tl", "tr", "br", "bl")]
    win = MainWindow(appearance="light")
    win.resize(*SIZE)
    win.show()
    s = win.session
    videos, assay, arena_page, check, run, review, validate, results = win.pages

    def grab(name: str, widget=None) -> None:  # noqa: ANN001
        wait_until(lambda: busy_tasks() == 0, 600, "background tasks")
        for _ in range(10):
            QApplication.processEvents()
        path = out / f"p_{name}_{theme.current().name}.png"
        (widget or win).grab().save(str(path))
        print("saved", path, flush=True)

    def set_theme(name: str) -> None:
        win.appearance.setCurrentIndex(win.appearance.findData(name))
        QApplication.processEvents()

    videos.add_files([video])
    wait_until(lambda: s.is_complete(0), 120, "the video to be read")
    key = s.good_videos[0].key
    win.advance(0)
    assay.assay_buttons["open_field"].click()
    win.advance(1)
    s.set_fit(OpenFieldFit(corners=corners, side_cm=45.0))
    arena_page.refresh()
    wait_until(lambda: arena_page.editor.image() is not None, 30, "the arena frame")
    win.advance(2)
    check.start_check()
    wait_until(lambda: s.check_done, 600, "the tracking check")
    win.advance(3)
    s.out_dir = out / "p_results"
    run.refresh()
    grab("5_run_tracking")

    # points from DeepLabCut for this video
    dialog = run.open_points_dialog(key)
    dialog.resize(700, 600)
    grab("5_points_empty", dialog)
    assert dialog.load_file(csv)
    grab("5_points_file", dialog)
    dialog.apply()
    grab("5_points_applied", dialog)
    dialog.close()
    grab("5_run_points")
    run.start()
    wait_until(lambda: s.run_finished(), 900, "the analysis")
    failed = [r.message for r in s.results.values() if r.status != "done"]
    if failed:
        print("FAILED:", failed)
        return 1
    grab("5_run_points_done")
    r = s.results[key]
    win.advance(4)
    wait_until(lambda: review.view.image() is not None, 30, "the review frame")
    grab("6_review")
    win.advance(5)
    wait_until(lambda: validate.current_frame() is not None, 30, "the first check picture")
    while validate.mode == "check":
        f = validate.current_frame()
        wait_until(lambda f=f: validate.shown_frame == f.frame, 30, "a check picture")
        row = int(r.tracks.frame.searchsorted(f.frame))
        xy = r.tracks.point("body_centre")[row]
        if np.isfinite(xy).all():
            validate.click(float(xy[0]) + 3.0, float(xy[1]) - 2.0)
        else:
            validate.cannot_tell()
    grab("7_validate_result")
    win.advance(6)

    def results_ready() -> bool:
        return key in results._pictures and key in results._sensitivity

    wait_until(results_ready, 300, "the results pictures")
    grab("8_results")
    area = results.findChild(QScrollArea)
    area.verticalScrollBar().setValue(area.verticalScrollBar().maximum())
    grab("8_results_end")
    area.verticalScrollBar().setValue(0)
    set_theme("dark")
    grab("8_results")
    set_theme("light")
    summary = {k: (round(x, 2) if x == x else None) for k, x in r.analysis.result.values.items()}
    print(json.dumps(summary, indent=1))

    # the pose model line on the Run step
    assert win.go(4), "the Run step could not be shown"
    assert run.set_model(model)
    grab("5_run_model")
    bad = out / "p_not_a_model.onnx"
    bad.write_bytes(b"not a model")
    run.set_model(bad)
    grab("5_run_model_refused")
    bad.unlink()
    run.pose_problem.setVisible(False)

    # labelling: frames labelled from the DeepLabCut file (row r = frame r, the offset used above)
    label_window = run.open_labelling()
    label_window.resize(1180, 780)
    wait_until(lambda: len(label_window.frames) > 0, 600, "frames to label")
    wait_until(label_window.ready, 60, "the first frame to label")
    grab("9_label_first", label_window)
    names = {"nose": "nose", "left_ear": "earl", "right_ear": "earr", "body_centre": "bodycentre",
             "tail_base": "tailbase"}
    cols = [table.points.index(names[p]) for p in s.labels.skeleton.points]

    def dlc_points(frame: int) -> np.ndarray:
        row = min(frame, table.n_rows - 1)
        xy = table.xy[row, 0, cols].astype(float)
        xy[table.score[row, 0, cols] < 0.9] = np.nan
        return xy

    frames = list(label_window.frames)
    n_frames = s.video(key).index.n_frames
    with_animal = [p for p in frames if np.isfinite(dlc_points(p.frame)).all(axis=1).sum() >= 3
                   and 0.1 * n_frames < p.frame < 0.9 * n_frames]  # not the hand putting in or taking out
    last = with_animal[-1]  # labelled by clicks below, the others at once
    for p in frames:
        if p is not last:
            s.set_frame_label(p.video, p.frame, dlc_points(p.frame))
    label_window.pos = frames.index(last)
    label_window._show_pos()
    wait_until(label_window.ready, 60, "a frame to label")
    target = dlc_points(last.frame)
    for k in range(2):  # nose and left ear by clicks, then the right ear "not visible"
        if np.isfinite(target[k]).all():
            label_window.click(*target[k])
    label_window.not_visible()
    grab("9_label_partly", label_window)
    label_window.go(-1)
    wait_until(label_window.ready, 60, "a labelled frame")
    grab("9_label_done_frame", label_window)
    while s.labels.n_labelled() < 20:  # more frames until training is possible
        before = len(label_window.frames)
        label_window.propose_more()
        wait_until(lambda: not label_window._proposing, 600, "more frames to label")
        if len(label_window.frames) == before:
            break
        for p in label_window.frames[before:]:
            s.set_frame_label(p.video, p.frame, dlc_points(p.frame))
    label_window.steps_combo.addItem("2 steps", 2)
    label_window.steps_combo.setCurrentIndex(label_window.steps_combo.count() - 1)
    assert label_window.train()
    wait_until(lambda: not label_window.trainer.busy, 600, "the training")
    grab("9_label_trained", label_window)

    set_theme("dark")
    grab("9_label_trained", label_window)
    label_window.hide()
    assert win.go(4)
    grab("5_run_model")
    dialog = run.open_points_dialog(key)
    dialog.resize(700, 600)
    grab("5_points_file", dialog)
    dialog.close()
    set_theme("light")
    label_window.shutdown()
    win.close()
    return 0


def behaviours_pass(out: Path, seconds: float = 60.0) -> int:
    """The Behaviours window on four drawn plus-maze videos (``bh_*.png``): opened from Results, the head-dip
    and grooming rules and a behaviour to teach, the videos scored by hand (through the session, standing in
    for a person: the head-dip rule's bouts are scored as "sniffing"), training, suggested stretches, the Watch
    step with a bout chosen, the scoring window, patterns found without labels and watched (lane, bout, clips),
    and the Groups step (two groups of two). Light and dark."""
    from dataclasses import replace

    import numpy as np

    from vole.app import theme
    from vole.app.arena_fit import PlusMazeFit
    from vole.app.threads import busy_tasks
    from vole.app.window import MainWindow
    from vole.synth import render_scenario, standard_scenarios
    from vole.tracks import IntervalLayer

    paths, synth = [], None
    for i, seed in enumerate((3, 11, 17, 23, 29, 31)):  # six: two groups of three for the Groups step
        sc = replace(standard_scenarios()["standard_plus_maze"], name=f"bh_maze_{i + 1}", duration_s=seconds, seed=seed)
        synth = render_scenario(sc, out / "videos" / f"bh_maze_{i + 1}")
        paths.append(Path(synth.video_path))
    zones = synth.zones
    centre = zones["centre"].mean(axis=0)
    width = float(zones["centre"][:, 0].max() - zones["centre"][:, 0].min())
    length = float(zones["open_north"][:, 1].max() - zones["open_north"][:, 1].min())
    fit = PlusMazeFit(centre=tuple(centre), arm_width_px=width, open_axis="vertical",
                      arm_lengths_px={a: length for a in ("left", "right", "up", "down")},
                      arm_length_cm=length / synth.px_per_cm)

    win = MainWindow(appearance="light")
    win.resize(*SIZE)
    win.show()
    s = win.session
    videos, assay, arena_page, check, run, review, validate, results = win.pages
    s.animal_length_cm = 9.0
    s.duration_min = seconds / 60.0  # the whole drawn video
    bw = None

    def settle() -> None:
        wait_until(lambda: busy_tasks() == 0 and not getattr(bw, "busy", ""), 600, "background tasks")

    def grab(widget, name: str) -> None:  # noqa: ANN001
        settle()
        path = out / f"bh_{name}_{theme.current().name}.png"
        widget.grab().save(str(path))
        print("saved", path, flush=True)

    videos.add_files(paths)
    wait_until(lambda: all(v.index is not None or v.error for v in s.videos), 60, "the videos to be read")
    win.advance(0)
    assay.assay_buttons["elevated_plus_maze"].click()
    win.advance(1)
    arena_page.refresh()
    wait_until(lambda: arena_page.editor.image() is not None, 30, "the arena frame")
    s.set_fit(PlusMazeFit(**fit.__dict__))
    arena_page.refresh()
    arena_page.arm_cm.setValue(fit.arm_length_cm)  # as typed: the open-axis change on refresh read the empty field
    win.advance(2)
    if not s.is_complete(2):
        print("ARENA:", s.fit, getattr(s.fit, "missing", list)(), s.fit.px_per_cm if s.fit else None)
        return 1
    check.start_check()
    wait_until(lambda: s.check_done, 300, "the tracking check")
    win.advance(3)
    s.out_dir = out / "bh_results"
    run.refresh()
    run.start()
    wait_until(lambda: s.run_finished(), 900, "the analysis")
    failed = [r.message for r in s.results.values() if r.status != "done"]
    if failed:
        print("FAILED:", failed)
        return 1
    for step in (4, 5, 6):  # the run seen, Review and Validate passed over
        win.advance(step)
    keys = [v.key for v in s.good_videos]
    assert win.go(7), "the Results step could not be shown"
    wait_until(lambda: keys[0] in results._pictures, 300, "the result pictures")
    grab(win, "1_results")

    results.open_behaviours()
    bw = results.behaviours_window
    bw.resize(1280, 860)
    grab(bw, "2_empty")
    bw.add_rule("head_dip")
    bw.add_rule("grooming")
    bw.name_edit.setText("sniffing")
    bw.key_edit.setText("n")
    bw.teach()
    bw.find_all()
    grab(bw, "3_rules_found")

    for k in keys:  # a stand-in for a person: the head-dip rule's bouts scored as sniffing, 40% of the window
        w0, w1 = s.behaviour_window(k)
        until = w0 + 0.4 * (w1 - w0)
        bouts = [(a, b) for a, b in s.behaviour_result(k)["head dip"]["bouts"] if b < until]
        layer = IntervalLayer("manual", "manual:stand-in", np.array([a for a, _ in bouts], float),
                              np.array([b for _, b in bouts], float), ["sniffing"] * len(bouts), [""] * len(bouts))
        s.set_behaviour_score(k, layer, until)
    grab(bw, "4_scored")
    bw.train("sniffing")
    wait_until(lambda: bw.training is None and not bw.busy, 600, "the training")
    grab(bw, "5_trained")
    bw.suggest("sniffing")
    area = bw.behaviours_area
    settle()
    area.verticalScrollBar().setValue(area.verticalScrollBar().maximum())
    grab(bw, "6_suggestions")
    area.verticalScrollBar().setValue(0)

    # Watch: head dips on the second video, one bout chosen and shown while it lasts
    bw.show_tab(1)
    bw.video_list.setCurrentRow(1)
    bw.choose("behaviour", "head dip")
    if bw.bout_items:
        bw.go_to_bout(min(2, len(bw.bout_items) - 1))
        _, a, b = bw.bout_items[bw.selected]
        bw.player.seek_time((a + b) / 2)  # paused in the bout: its name on the picture
    bw.measures_button.setChecked(True)
    wait_until(lambda: bw.player.view.image() is not None, 30, "the player's picture")
    grab(bw, "7_watch_bout")
    bw.measures_button.setChecked(False)

    start = bw.suggested["sniffing"][0] if bw.suggested.get("sniffing") else None
    dialog = bw.scoring_dialog(start[0] if start else keys[0], start[1] if start else None)
    dialog.show()
    wait_until(lambda: dialog.view.image() is not None, 30, "the scoring picture")
    dialog.press_key("n")
    dialog.press_key("g")
    grab(dialog, "8_scoring")
    dialog.reject()

    # patterns found without labels, then watched: a pattern's typical bout, the patterns lane, the clips
    bw.show_tab(0)
    bw.n_patterns.setValue(8)
    bw.discover()
    wait_until(lambda: not bw.busy, 900, "the patterns")
    settle()
    area.verticalScrollBar().setValue(area.verticalScrollBar().maximum())
    grab(bw, "9_patterns")
    area.verticalScrollBar().setValue(0)
    bw.patterns_view.selectRow(0)
    bw._watch_pattern_row(0)
    if bw.bout_items:
        _, a, b = bw.bout_items[0]
        bw.player.seek_time((a + b) / 2)
    wait_until(lambda: bw.player.view.image() is not None, 30, "the player's picture")
    grab(bw, "10_watch_pattern")
    bw.clips_box.setChecked(True)
    wait_until(lambda: len(bw.overview.clips) > 0, 120, "the clips")
    bw.watch_area.verticalScrollBar().setValue(bw.watch_area.verticalScrollBar().maximum())
    grab(bw, "11_clips")
    bw.clips_box.setChecked(False)
    bw.watch_area.verticalScrollBar().setValue(0)

    # Groups: two groups of three videos
    for i, k in enumerate(keys):
        s.set_subject(k, group="control" if i % 2 == 0 else "treated")
    bw.show_tab(2)
    grab(bw, "12_groups_empty")
    bw.compare()
    wait_until(lambda: not bw.busy, 300, "the comparison")
    if bw.diff_table.rowCount():
        bw.diff_table.selectRow(0)
    grab(bw, "13_groups")

    win.appearance.setCurrentIndex(win.appearance.findData("dark"))
    bw.show_tab(0)
    grab(bw, "5_trained")
    bw.show_tab(1)
    grab(bw, "10_watch_pattern")
    bw.show_tab(2)
    grab(bw, "13_groups")
    grab(win, "1_results")
    win.appearance.setCurrentIndex(win.appearance.findData("light"))
    results.export()
    wait_until(lambda: results.status.text().startswith(("Saved", "Export failed")), 120, "the export")
    print(results.status.text())
    print(results.methods.toPlainText())
    bw.close()
    win.close()
    return 0

if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
