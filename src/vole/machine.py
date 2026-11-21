"""What this computer offers the analysis: processor threads and free memory, and from them how many
videos to analyse at once. No Qt; no third-party packages.

Each video's tracker uses up to ``OPENCV_THREADS_MAX`` (4) threads: one video alone was fastest at 4
(more threads were slower, ``docs/notes/speed-margin-on-reference-laptop.md``), so a machine with more
threads analyses more videos at once rather than giving one video more threads. A worker's memory
peaked at 488 MB on an hour of 1080p video (session 11); 0.75 GB each is kept free, and a little more
when a pose model runs, since PyTorch and its graphics libraries are loaded in each worker.
"""

from __future__ import annotations

import ctypes
import os
import sys

from vole.tracking import OPENCV_THREADS_MAX

WORKER_GB = 0.75  # memory kept per video analysed at once (measured peak 0.49 GB)
WORKER_GB_POSE = 1.25  # with a pose model on the graphics card (PyTorch in every worker)
MAX_WORKERS = 8


def cpu_threads() -> int:
    return os.cpu_count() or 1


def available_memory_gb() -> float | None:
    """Memory free for new work, in GB (None when it cannot be told)."""
    try:
        if sys.platform == "win32":
            class Status(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong),
                            ("avail", ctypes.c_ulonglong), ("total_page", ctypes.c_ulonglong),
                            ("avail_page", ctypes.c_ulonglong), ("total_virtual", ctypes.c_ulonglong),
                            ("avail_virtual", ctypes.c_ulonglong), ("avail_extended", ctypes.c_ulonglong)]

            st = Status()
            st.length = ctypes.sizeof(Status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return st.avail / 1024 ** 3
            return None
        if os.path.exists("/proc/meminfo"):
            with open("/proc/meminfo", encoding="ascii") as f:
                for line in f:
                    if line.startswith("MemAvailable:"):
                        return int(line.split()[1]) / 1024 ** 2
            return None
        pages, size = os.sysconf("SC_AVPHYS_PAGES"), os.sysconf("SC_PAGE_SIZE")
        return pages * size / 1024 ** 3
    except (OSError, ValueError, AttributeError):
        return None


def videos_at_once(n_videos: int | None = None, pose: bool = False) -> int:
    """How many videos to analyse at the same time: one per ``OPENCV_THREADS_MAX`` processor threads, as
    many as free memory allows, at most ``MAX_WORKERS``, and never more than there are videos."""
    threads = cpu_threads()
    # never fewer than before this rule (half the threads, at most four): only larger machines gain
    n = max(1, min(MAX_WORKERS, max(threads // OPENCV_THREADS_MAX, min(4, threads // 2))))
    free = available_memory_gb()
    if free is not None:
        n = max(1, min(n, int(free // (WORKER_GB_POSE if pose else WORKER_GB))))
    if n_videos is not None:
        n = max(1, min(n, n_videos))
    return n
