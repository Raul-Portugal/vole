"""The owner's three social-interaction videos (two black mice in an open field, about 5 minutes each), driven
through the real application from start to finish with Vole's general pose model, as a user would: Videos, the
social test with two animals, the floor fitted on each video, the Check step, the Run step with the general
model, Review (outline on and off, pose points), Validate's message and Results with the export.

    uv run --extra train python eval/tools/si_owner.py FOLDER [--out eval/out/si_app] [--tag gpu]
    VOLE_DEVICE=cpu uv run --extra train python eval/tools/si_owner.py FOLDER --out eval/out/si_app_cpu --tag cpu

FOLDER holds the three ``SI_Test_*.mp4`` videos (never in git). The floor corners were read off the first video by
eye; the other two are the same corners moved by the shift measured between the videos' empty-floor pictures
(phase correlation: (2.4, 8.4) and (5.0, 17.8) px). The box's side is NOT known: 50 cm is assumed, so distances
in cm are provisional. The drawn centre square is half the side (a quarter of the floor).
Writes screens (``*.png``), ``summary.json`` (timings, where the pose model ran, contacts, measures) to OUT.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("VOLE_CONFIG_DIR", str(Path(__file__).resolve().parents[1] / "out" / "app_screens_config"))
if sys.platform == "win32" and Path("C:/Windows/Fonts").exists():
    os.environ.setdefault("QT_QPA_FONTDIR", "C:/Windows/Fonts")

SIZE = (1280, 800)
CORNERS = [(332.0, 58.0), (950.0, 45.0), (962.0, 666.0), (343.0, 667.0)]  # first video, by eye
SHIFTS = {"393x394": (0.0, 0.0), "395x396": (2.4, 8.4), "397x398": (5.0, 17.8)}
SIDE_CM = 50.0  # assumed, not given by the owner


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--out", type=Path, default=Path("eval/out/si_app"))
    ap.add_argument("--tag", default="gpu")
    args = ap.parse_args()
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    videos = sorted(args.folder.glob("SI_Test_*.mp4"))
    if len(videos) != 3:
        print("expected three SI_Test_*.mp4 videos in", args.folder)
        return 1

    from app_screens import wait_until  # noqa: E402 - eval/tools on sys.path when run as a script
    from PySide6.QtWidgets import QApplication, QLabel, QScrollArea

    from vole.app.arena_fit import OpenFieldFit
    from vole.app.page_run import GENERAL
    from vole.app.threads import busy_tasks
    from vole.app.window import MainWindow

    win = MainWindow(appearance="light")
    win.resize(*SIZE)
    win.show()
    s = win.session
    videos_page, assay, arena_page, check, run, review, validate, results = win.pages

    def grab(name: str, widget=None) -> None:  # noqa: ANN001
        wait_until(lambda: busy_tasks() == 0, 600, "background tasks")
        for _ in range(10):
            QApplication.processEvents()
        path = out / f"{name}.png"
        (widget or win).grab().save(str(path))
        print("saved", path, flush=True)

    def texts(page) -> list[str]:  # noqa: ANN001
        return [w.text() for w in page.findChildren(QLabel) if w.isVisibleTo(page) and w.text().strip()]

    assay.assay_buttons["social_interaction"].click()
    videos_page.add_files(videos)
    for i in range(len(videos)):
        wait_until(lambda i=i: s.is_complete(0) or len(s.good_videos) > i, 120, "the videos to be read")
    wait_until(lambda: s.is_complete(0), 120, "the videos to be read")
    keys = {}
    for v in s.good_videos:
        pair = next(k for k in SHIFTS if k in v.path.name)
        keys[pair] = v.key
        s.set_subject(v.key, animal=", ".join(pair.split("x")))
    videos_page.refresh()
    grab("1_videos")
    win.advance(0)
    assay.shared_animals.setValue(2)
    grab("2_assay")
    win.advance(1)
    arena_page.refresh()
    wait_until(lambda: arena_page.editor.image() is not None, 60, "the arena frame")
    s.set_fit(OpenFieldFit(corners=CORNERS, centre_share=0.25, side_cm=SIDE_CM))
    for pair, key in keys.items():
        dx, dy = SHIFTS[pair]
        s.set_video_fit(key, OpenFieldFit(corners=[(x + dx, y + dy) for x, y in CORNERS], centre_share=0.25,
                                          side_cm=SIDE_CM))
    arena_page.refresh()
    grab("3_arena")
    win.advance(2)
    t0 = time.perf_counter()
    check.start_check()
    wait_until(lambda: s.check_done, 900, "the tracking check")
    check_s = time.perf_counter() - t0
    grab("4_check")
    check_words = texts(check)
    win.advance(3)
    s.out_dir = out / "results"
    run.refresh()
    run.set_choice(GENERAL)
    wait_until(lambda: getattr(run, "_gpu_words", None) is not None, 120, "the graphics card line")
    run.refresh()
    grab("5_run_before")
    run_words = texts(run)
    t0 = time.perf_counter()
    run.start()
    wait_until(lambda: s.run_finished(), 7200, "the analysis")
    run_s = time.perf_counter() - t0
    grab("5_run_done")
    failed = {k: r.message for k, r in s.results.items() if r.status != "done"}
    if failed:
        print("FAILED:", failed)
    summary: dict = {"tag": args.tag, "VOLE_DEVICE": os.environ.get("VOLE_DEVICE", ""), "check_s": round(check_s, 1),
                     "run_s": round(run_s, 1), "check_words": check_words, "run_words": run_words, "failed": failed,
                     "videos": {}}
    win.advance(4)
    for pair, key in keys.items():
        r = s.results.get(key)
        if r is None or r.status != "done":
            continue
        contacts = s.contacts(key)
        rec = r.analysis.record if hasattr(r.analysis, "record") else {}
        summary["videos"][pair] = {
            "contacts": len(contacts), "listed": sum(1 for c in contacts if c["listed"]),
            "pose_device": ((rec.get("tracker") or {}).get("pose_model") or {}).get("device"),
            "identity_device": (rec.get("learned_identity") or {}).get("device"),
            "window_s": (rec.get("analysis") or {}).get("window_s"),
            "found_share": [float(r.tracks.found(i).mean()) for i in range(r.tracks.n_individuals)],
            "keypoints": list(r.tracks.keypoints),
            "animals": {n: {k: (round(v, 3) if v == v else None) for k, v in res.values.items()}
                        for n, res in r.analysis.results_by_animal},
        }
    wait_until(lambda: review.view.image() is not None, 60, "the review frame")
    grab("6_review")
    review.show_outline.setChecked(False)
    grab("6_review_outline_off")
    review.show_points.setChecked(False)
    grab("6_review_nothing")
    review.show_outline.setChecked(True)
    review.show_points.setChecked(True)
    summary["review_words"] = texts(review)
    win.advance(5)
    grab("7_validate")
    win.advance(6)
    area = results.findChild(QScrollArea)
    wait_until(lambda: len(results._pictures) > 0, 600, "the picture of the paths of the video on show")
    grab("8_results")
    area.verticalScrollBar().setValue(area.verticalScrollBar().maximum())
    grab("8_results_end")
    results.export()
    wait_until(lambda: results.status.text().startswith(("Saved", "Export failed")), 300, "the export")
    summary["export"] = results.status.text()
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "videos"}, indent=1, default=str)[:3000])
    win.close()
    return 0 if not failed else 1


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from PySide6.QtGui import QFont
    from PySide6.QtWidgets import QApplication

    from vole.app import theme

    app = QApplication.instance() or QApplication(sys.argv)
    if sys.platform == "win32":
        app.setFont(QFont("Segoe UI"))
    theme.apply(app, "light")
    raise SystemExit(main())
