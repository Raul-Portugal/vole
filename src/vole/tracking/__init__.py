"""Finding and following animals."""

OPENCV_THREADS_MAX = 4


def limit_opencv_threads(limit: int = OPENCV_THREADS_MAX) -> None:
    """Let OpenCV use at most ``limit`` threads in this process. Its default, one per logical core,
    made tracking slower, not faster: on a 16-core laptop the owner's first plus-maze video ran at
    3.4x real time with 16 threads and at 5.35x with 4 (2026-11-18, eval/tools/speed_one_core.py).
    The application runs up to four videos at once, one process each, so four threads each fill
    the cores without crowding them."""
    import cv2

    if cv2.getNumThreads() > limit:
        cv2.setNumThreads(limit)
