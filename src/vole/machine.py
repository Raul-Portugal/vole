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
from collections.abc import Iterator
from contextlib import contextmanager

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


def is_remote_path(path: str | os.PathLike) -> bool:
    """Whether ``path`` is on a network drive or in a folder a cloud service keeps in step (OneDrive,
    Dropbox, Google Drive, iCloud): places where a database shared by several processes is not safe and
    reading a video is slow. A guess from the drive type and the folder's name; False when unsure."""
    p = os.path.abspath(os.fspath(path))
    low = p.replace("\\", "/").lower()
    if any(f"/{name}" in low for name in ("onedrive", "dropbox", "google drive", "googledrive", "icloud")):
        return True
    if low.startswith("//"):  # \\server\share
        return True
    if sys.platform == "win32":
        try:
            drive = os.path.splitdrive(p)[0]
            if drive:
                DRIVE_REMOTE = 4
                return int(ctypes.windll.kernel32.GetDriveTypeW(drive + "\\")) == DRIVE_REMOTE
        except (OSError, AttributeError, ValueError):
            return False
    return False


def keep_awake(on: bool) -> None:
    """Ask Windows not to sleep while videos are being analysed (a sleep in the middle of a batch used to
    fail every video in progress), and allow it again afterwards. The screen may still turn off. Nothing
    on other systems."""
    if sys.platform != "win32":
        return
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
    try:
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0))
    except (OSError, AttributeError):
        pass


def limit_worker_threads(threads: int = OPENCV_THREADS_MAX) -> None:
    """Keep one worker process within its share of the processor: PyTorch (learned identity, the pose
    model) otherwise starts one thread per core in every worker, on top of OpenCV's and the decoder's,
    and four workers at once then fight over the cores."""
    # read by PyTorch and NumPy's libraries when they start; importing PyTorch here only to set it would
    # cost every worker a second and a few hundred MB
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = str(threads)
    torch = sys.modules.get("torch")
    if torch is not None:
        try:
            torch.set_num_threads(threads)
        except RuntimeError:
            pass


_GPU_LOCK = None  # set in each batch worker: one lock shared by all the workers of a batch


def share_gpu(lock: object) -> None:
    """Give this process the batch's graphics-card lock (``multiprocessing`` lock, or None)."""
    global _GPU_LOCK
    _GPU_LOCK = lock


@contextmanager
def gpu_slot() -> Iterator[bool]:
    """``with gpu_slot() as free:`` - True when this process may use the graphics card for a heavy stage
    (learning identity puts every picture of a video on it), False when another worker of the batch is
    using it, in which case the stage runs on the processor. Outside a batch it is always True."""
    lock = _GPU_LOCK
    got = lock is None or bool(lock.acquire(False))
    try:
        yield got
    finally:
        if got and lock is not None:
            lock.release()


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


HOMECAGE_GB = 0.5  # memory kept per home-cage file tracked at once (H5: 387 MB peak each, 20-minute drawn file)


def homecage_processes(n_files: int | None = None) -> int:
    """How many home-cage files to track at once: one per two processor threads (H5 measured near-linear gains
    up to eight processes on 16 threads: 27, 54, 103, 143 tracked frames a second for 1, 2, 4, 8), as many as
    free memory allows, at most ``MAX_WORKERS``, never more than there are files."""
    n = max(1, min(MAX_WORKERS, cpu_threads() // 2))
    free = available_memory_gb()
    if free is not None:
        n = max(1, min(n, int(free // HOMECAGE_GB)))
    if n_files is not None:
        n = max(1, min(n, n_files))
    return n
