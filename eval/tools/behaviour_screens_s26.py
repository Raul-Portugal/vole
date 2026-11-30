"""Screens of the two Behaviours-window additions of session 26 (docs/PARITY.md section 13), on drawn videos:

    uv run python eval/tools/behaviour_screens_s26.py   -> eval/out/app_screens/s26_*.png

* ``s26_motifs_*``: "Motifs of the pair" on six copies of a drawn two-mouse open field (two groups);
* ``s26_posture_*``: the Groups step with "Posture and gait" on six drawn walking mice with pose points (two groups
  with different stride frequencies).

The interface only: the numbers on these screens are from drawn animals.
"""

from __future__ import annotations

import copy as copy_mod
import shutil
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "eval" / "tools"))

from app_screens import wait_until  # noqa: E402


def main() -> int:
    from PySide6.QtWidgets import QApplication
    from tests.behaviour.test_posture import walking_mouse

    from vole.app import theme
    from vole.app.arena_fit import OpenFieldFit
    from vole.app.behaviours_window import BehavioursWindow
    from vole.app.session import Session
    from vole.app.threads import busy_tasks
    from vole.evaluation.harness import context_for
    from vole.synth import ArenaSpec, MouseSpec, Scenario, render_scenario
    from vole.tracking.classical.multi import track_video_multi
    from vole.video import build_index

    app = QApplication.instance() or QApplication(sys.argv)
    out = REPO / "eval" / "out" / "app_screens"
    work = REPO / "eval" / "out" / "s26_screens"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)

    def grab(w, name: str) -> None:  # noqa: ANN001
        wait_until(lambda: busy_tasks() == 0 and not w.busy, 600, "background tasks")
        p = out / f"s26_{name}_{theme.current().name}.png"
        w.grab().save(str(p))
        print("saved", p, flush=True)

    # motifs of the pair
    sc = Scenario(name="pair", duration_s=40.0, seed=307, arena=ArenaSpec.open_field(), animals=(
        MouseSpec(name="a", unstick=True, min_separation_lengths=0.4),
        MouseSpec(name="b", unstick=True, min_separation_lengths=0.4, follow=0, follow_share=1.0)))
    res = render_scenario(sc, work / "pair")
    tracks = track_video_multi(res.video_path, context_for(res, n_animals=2))
    s = Session()
    s.set_assay_choice("social_interaction")
    s.out_dir = work / "results_pairs"
    keys = []
    for i in range(6):
        copy = work / f"pair{i + 1}.mp4"
        shutil.copy(res.video_path, copy)
        v = s.add_video(copy)
        s.set_index(v.key, build_index(v.path))
        keys.append(v.key)
    c = np.array([[120, 40], [520, 40], [520, 440], [120, 440]], float) - 0.5
    s.set_fit(OpenFieldFit(corners=c, side_cm=40.0))
    s.duration_min = 0.0
    for i, k in enumerate(keys):
        s.set_subject(k, animal="Rex, Tom", group="saline" if i < 3 else "drug")
    for i, k in enumerate(keys):  # each copy a little different, so the pairs differ
        t = copy_mod.deepcopy(tracks)
        t.position[:] += np.random.default_rng(i).normal(0, 3.0, t.position.shape)
        s.set_tracks(k, t)
    theme.apply(app, "light")
    bw = BehavioursWindow(s)
    bw.refresh()
    bw.show()
    bw.show_tab(0)
    bw.discover_kind.setCurrentIndex(bw.discover_kind.findData("pairs"))
    bw.n_patterns.setValue(6)
    grab(bw, "motifs_1_chosen")
    bw.discover()
    wait_until(lambda: not bw.busy, 900, "the motifs")
    grab(bw, "motifs_2_found")
    bw.show_tab(2)
    bw.compare()
    wait_until(lambda: not bw.busy, 300, "the comparison")
    grab(bw, "motifs_3_groups")
    bw.close()

    # posture and gait
    p = Session()
    p.set_assay_choice("open_field")
    p.out_dir = work / "results_posture"
    p.animal_length_cm = 9.0
    p.set_fit(OpenFieldFit(corners=c, side_cm=40.0))
    for i in range(6):
        copy = work / f"mouse{i + 1}.mp4"
        shutil.copy(res.video_path, copy)
        v = p.add_video(copy)
        p.set_index(v.key, build_index(v.path))
        p.set_subject(v.key, group="slow" if i < 3 else "fast")
    for i, v in enumerate(p.videos):  # after all are added: adding a video clears earlier results
        p.set_tracks(v.key, walking_mouse(stride_hz=4.0 + 0.1 * i if i < 3 else 6.0 + 0.1 * i, seed=i))
    p.duration_min = 2.0
    for appearance in ("light", "dark"):
        theme.apply(app, appearance)
        bw = BehavioursWindow(p)
        bw.refresh()
        bw.show()
        bw.show_tab(2)
        bw.compare()
        wait_until(lambda: not bw.busy, 300, "the comparison")  # noqa: B023
        if bw.diff_table.rowCount():
            bw.diff_table.selectRow(0)
        grab(bw, "posture_groups")
        bw.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
