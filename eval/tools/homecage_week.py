"""Home-cage step H1 bar (docs/HOMECAGE.md): a drawn week of hourly files placed on the room's clock.

    uv run python eval/tools/homecage_week.py [--data DIR]

Draws 168 hourly files (each only 4 s long, 5 frames a second, small, so the week takes minutes), with a
cage change on day 3. Then, as a real rig would: three files go missing (the camera stopped), and one file
is renamed to start 2 s after the file before it (the Pi's clock jumped back an hour, less 2 s). The folder is scanned with ``vole.homecage`` and
checked against what was drawn: every file's start exact, the missing hours found as gaps of the right
length, the renamed file found as an overlap, Zeitgeber time right, and a second scan with nothing changed
re-reads no file. Results in ``eval/results/homecage/h1_week.json``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from vole.homecage import LightSchedule, scan_folder  # noqa: E402
from vole.homecage import series as series_mod  # noqa: E402
from vole.synth.homecage import CageChange, HomeCageSpec, render_homecage  # noqa: E402

MISSING = (40, 41, 42)  # files deleted: the camera stopped for three hours
JUMPED = 100  # file renamed to overlap the one before it


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    a = ap.parse_args()
    root = Path(a.data) if a.data else Path(os.environ.get("VOLE_DATA", REPO / "eval" / "out")) / "homecage"
    d = root / "h1_week"
    if d.exists():
        shutil.rmtree(d)
    spec = HomeCageSpec(cage="week", seed=21, fps=5, px_per_cm=6.0, start="2026-12-01T00:00:00",
                        file_s=4.0, period_s=3600.0, n_files=168,
                        cage_changes=(CageChange(at_s=3 * 86400 + 10 * 3600 + 1, out_s=2.0),))
    t = time.perf_counter()
    series = render_homecage(spec, d)
    drawn_s = time.perf_counter() - t
    files = series["files"]
    truth_start = {f["file"]: dt.datetime.fromisoformat(f["start"]) for f in files}
    for i in MISSING:
        (d / files[i]["file"]).unlink()
    old = d / files[JUMPED]["file"]
    jumped_start = truth_start[files[JUMPED - 1]["file"]] + dt.timedelta(seconds=2)
    new_name = f"week_{jumped_start.strftime('%Y%m%d_%H%M%S')}.mp4"
    old.rename(d / new_name)

    t = time.perf_counter()
    tl = scan_folder(d, now=time.time() + 1e6)
    scan_s = time.perf_counter() - t
    lights = LightSchedule("07:00", 12)
    starts_right = 0
    for f in tl.files:
        want = truth_start.get(f.path.name)
        if f.path.name == new_name:
            want = jumped_start
        starts_right += int(f.start == want)
    # drawn files are 4 s long, so every hour leaves 3596 s between files; longer is a missing file
    gaps = [(j.before.name, round(j.gap_s, 1)) for j in tl.gaps(at_least_s=3600.0)]
    overlaps = [(j.before.name, j.after.name, round(j.gap_s, 1)) for j in tl.overlaps()]
    expected_gap = (files[MISSING[0] - 1]["file"], round(3 * 3600 + 3600 - 4.0, 1))
    zt_ok = all(abs(lights.zt_hours(f.start) - ((f.start.hour - 7) % 24 + f.start.minute / 60 + f.start.second / 3600)) < 1e-9
                for f in tl.files)
    # a second scan with nothing changed reads no file again
    reads = {"n": 0}
    real = series_mod.describe_file

    def counting(p):  # noqa: ANN001, ANN202
        reads["n"] += 1
        return real(p)
    series_mod.describe_file = counting
    try:
        tl2 = scan_folder(d, known={str(f.path): f for f in tl.files + tl.unplaced}, now=time.time() + 1e6)
    finally:
        series_mod.describe_file = real
    res = {
        "files_drawn": len(files), "files_in_folder": len(tl.files) + len(tl.unplaced),
        "files_placed": len(tl.files), "starts_exact": starts_right,
        "gaps_found": gaps,
        "overlaps_found": overlaps, "zt_right": zt_ok,
        "rescan_files_reread": reads["n"], "rescan_same": [f.path.name for f in tl2.files] == [f.path.name for f in tl.files],
        "complete_files": len(tl.complete_files()),
        "cage_change_event": series["events"],
        "seconds": {"draw_week": round(drawn_s, 1), "scan": round(scan_s, 2)},
        "summary": tl.summary(),
    }
    hole = (new_name, round(2 * 3600 - 6.0, 1))  # the renamed file's hour is now empty
    res["gaps_expected"] = [list(expected_gap), list(hole)]
    res["passed"] = bool(res["starts_exact"] == res["files_placed"] == 165 and gaps == [expected_gap, hole]
                         and len(overlaps) == 1 and zt_ok and reads["n"] == 0 and res["rescan_same"])
    out = REPO / "eval" / "results" / "homecage"
    out.mkdir(parents=True, exist_ok=True)
    res.pop("summary")
    (out / "h1_week.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
