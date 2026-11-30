"""Screens of movement syllables in the Behaviours window, on real pose runs: six mice of the Bohacek lab's diazepam
open field (three after saline, three after 3 mg/kg; ``eval/tools/diazepam.py``, points from ``diazepam.py pose``).

    uv run python eval/tools/syllable_screens.py [--out eval/out/app_screens] [--mice 3]

Saves ``syl_*.png``: the discovery card with syllables found, a syllable's bouts on the video, the groups.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "eval" / "tools"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "eval" / "out" / "app_screens"))
    ap.add_argument("--mice", type=int, default=3, help="per group")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    import diazepam as dz

    from vole.app import theme
    from vole.app.arena_fit import OpenFieldFit
    from vole.app.behaviours_window import BehavioursWindow
    from vole.app.session import Session
    from vole.app.threads import busy_tasks
    from vole.tracks import load_tracks
    from vole.video import build_index

    theme.apply(app, "light")
    s = Session()
    s.out_dir = out / "syl_results"
    s.set_assay_choice("open_field")
    s.set_fit(OpenFieldFit(corners=__import__("numpy").array(dz.CORNERS, float), side_cm=dz.SIDE_CM))
    s.duration_min = 10.0
    chosen = {0.0: [], 3.0: []}
    for m in dz.metadata():
        if m["dose"] in chosen and len(chosen[m["dose"]]) < a.mice:
            chosen[m["dose"]].append(m)
    mice = [(dose, m) for dose, ms in chosen.items() for m in ms]
    for dose, m in mice:  # every video first: adding a video clears the study's results
        video = dz._video_path(m["video"])
        s.add_video(video)
        s.set_index(str(video), build_index(video))
        s.set_subject(str(video), animal=m["animal"], group="saline" if dose == 0 else "diazepam 3 mg/kg")
    for dose, m in mice:
        key = str(dz._video_path(m["video"]))
        s.set_tracks(key, load_tracks(REPO / "eval/out/diazepam_pose" / f"{Path(m['video']).stem}.vole-tracks.nc"))
        print("added", m["animal"], dose, flush=True)

    bw = BehavioursWindow(s)
    bw.resize(1400, 950)
    bw.show()
    bw.refresh()

    def wait(cond, secs: float) -> bool:  # noqa: ANN001
        t = time.monotonic()
        while not cond() and time.monotonic() - t < secs:
            app.processEvents()
            time.sleep(0.05)
        return cond()

    def grab(name: str) -> None:
        wait(lambda: busy_tasks() == 0, 120)
        for _ in range(20):
            app.processEvents()
        bw.grab().save(str(out / f"syl_{name}.png"))
        print("saved", name, flush=True)

    bw.show_tab(0)
    bw.discover_kind.setCurrentIndex(bw.discover_kind.findData("syllables"))
    print("kind words:", bw.discover_kind_words.text(), flush=True)
    t0 = time.monotonic()
    bw.discover()
    ok = wait(lambda: not bw.busy, 3600)
    print("found", ok, round(time.monotonic() - t0), "s:", s.discovery_words(), flush=True)
    print(s.discovery_comparison_words(), flush=True)
    grab("1_found")
    bw.patterns_view.selectRow(0)
    bw._watch_pattern_row(0)
    wait(lambda: bw.player.view.image() is not None, 60)
    grab("2_watch")
    bw.show_tab(2)
    grab("3_groups")
    for row in s.discovery_table()[:8]:
        print(row["pattern"], row["share"], row["median_bout_s"], row["stable"], s.pattern_words(row["pattern"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
