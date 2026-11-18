"""Time and memory of one long video analysed the way the application does it: what a worker
does (index, track and measure, save), then what the window does with the result (load the
tracks, measure again, the zone strip of Review and Validate).

    uv run python eval/tools/long_run.py VIDEO FIT.json OUT_DIR [--scale 1.5]

``--scale`` enlarges a saved plus-maze fit for a video enlarged by ``eval/tools/long_video.py``.
Writes ``OUT_DIR/long_run.json``: seconds per stage, the longest stretch without a progress report
(the application stops a worker silent for 10 minutes), and the peak memory of this process
(Windows' peak working set) after each stage.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import sys
import time
from ctypes import wintypes
from pathlib import Path


def peak_mb() -> float | None:
    """Peak working set of this process in MB (Windows), or None elsewhere."""
    if sys.platform != "win32":
        return None

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

    c = Counters()
    c.cb = ctypes.sizeof(c)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    kernel32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
    if not kernel32.K32GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(c), c.cb):
        return None
    return c.PeakWorkingSetSize / 2**20


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("fit")
    ap.add_argument("out")
    ap.add_argument("--scale", type=float, default=1.0)
    args = ap.parse_args()

    from vole.app.arena_fit import load_fit
    from vole.measures import BUILT_IN
    from vole.pipeline import analyse_video, measure, save_analysis
    from vole.scoring import zone_timeline
    from vole.tracks import load_tracks
    from vole.video import build_index

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fit = load_fit(args.fit)
    if args.scale != 1.0:
        s = args.scale
        fit.centre = (fit.centre[0] * s, fit.centre[1] * s)
        fit.arm_width_px *= s
        fit.arm_lengths_px = {k: v * s for k, v in fit.arm_lengths_px.items()}
    arena = fit.to_arena()
    definition = BUILT_IN["elevated_plus_maze"]()
    report: dict = {"video": Path(args.video).name, "stages": {}}

    def stage(name: str, started: float) -> None:
        report["stages"][name] = {"seconds": round(time.perf_counter() - started, 1), "peak_mb": peak_mb()}
        print(name, report["stages"][name], flush=True)

    t = time.perf_counter()
    index = build_index(args.video)
    report["frames"], report["duration_s"] = index.n_frames, float(index.time_s[-1])
    report["size"] = [index.width, index.height]
    stage("index", t)

    calls: list[float] = []

    def progress(fraction: float) -> bool:
        calls.append(time.perf_counter())
        return True

    t = time.perf_counter()
    analysis = analyse_video(args.video, arena, definition, progress=progress)
    end = time.perf_counter()
    stage("track_and_measure", t)
    marks = [t, *calls, end]
    gaps = [b - a for a, b in zip(marks, marks[1:], strict=False)]
    report["progress_reports"] = len(calls)
    report["silent_before_first_report_s"] = round((calls[0] - t) if calls else end - t, 1)
    report["silent_after_last_report_s"] = round((end - calls[-1]) if calls else end - t, 1)
    report["longest_silence_s"] = round(max(gaps), 1)

    t = time.perf_counter()
    paths = save_analysis(analysis, arena, out)
    stage("save", t)
    report["files_mb"] = {k: round(Path(p).stat().st_size / 2**20, 1) for k, p in paths.items()}
    del analysis

    # what the application window does with a finished video
    t = time.perf_counter()
    tracks = load_tracks(paths["tracks"])
    stage("window_load_tracks", t)
    t = time.perf_counter()
    again = measure(Path(args.video), tracks, arena, definition)
    stage("window_measure", t)
    t = time.perf_counter()
    timeline = zone_timeline(again.result, arena, again.tracks)
    stage("window_zone_strip", t)
    report["zone_strip_frames"] = len(timeline.frame)
    report["found_share"] = (again.record.get("quality") or {}).get("found_share")
    (out / "long_run.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
