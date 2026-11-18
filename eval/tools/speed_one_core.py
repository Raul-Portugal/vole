"""Measure the fast tracker's speed with the whole process confined to one processor core.

    uv run python eval/tools/speed_one_core.py [VIDEO] [--core 0] [--free]

The process is pinned to one logical core by the operating system, so decoding, OpenCV and
NumPy all share it, whatever their own thread settings. ``--free`` runs unpinned for comparison.
Default video: the first of the owner's plus-maze videos, with the arena from ``epm_real.py``.
Run it on an otherwise idle machine; a busy machine gives lower figures.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def pin_to_core(core: int) -> None:
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {core})
        return
    if sys.platform == "win32":
        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        kernel32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        if not kernel32.SetProcessAffinityMask(kernel32.GetCurrentProcess(), 1 << core):
            raise OSError("could not pin the process to one core")
        return
    raise OSError("pinning to a core is not supported on this system")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video", nargs="?", default=None)
    ap.add_argument("--core", type=int, default=0)
    ap.add_argument("--free", action="store_true", help="do not pin; use whatever threads the libraries choose")
    ap.add_argument("--cv-threads", type=int, default=None, help="OpenCV's thread count (default: its own)")
    ap.add_argument("--decode-threads", default=None, help="the decoder's thread_type: AUTO (default), SLICE, FRAME or NONE")
    args = ap.parse_args()
    if not args.free:
        pin_to_core(args.core)
    if args.cv_threads is not None:
        import cv2

        cv2.setNumThreads(args.cv_threads)
    if args.decode_threads:
        from vole.video import reader as _reader

        _reader.DECODE_THREAD_TYPE = args.decode_threads

    from epm_real import VIDEOS, owner_epm_arena  # noqa: E402  (after pinning, before heavy imports run)

    from vole.pipeline import track
    from vole.video import build_index

    video = Path(args.video) if args.video else VIDEOS[0]
    arena = owner_epm_arena()
    index = build_index(video)
    duration = float(index.time_s[-1] - index.time_s[0])
    t0 = time.perf_counter()
    tracks = track(video, arena)
    elapsed = time.perf_counter() - t0
    print(json.dumps({
        "video": video.name, "size": [index.width, index.height], "frames": index.n_frames,
        "video_seconds": round(duration, 1), "pinned_to_core": None if args.free else args.core,
        "seconds_to_track": round(elapsed, 1), "frames_per_second": round(index.n_frames / elapsed, 1),
        "times_real_time": round(duration / elapsed, 2),
        "found_share": round(float(tracks.found(0).mean()), 4),
        "cv_threads": args.cv_threads, "decode_threads": args.decode_threads or "AUTO",
    }))


if __name__ == "__main__":
    main()
