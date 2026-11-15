"""A worker that never reports anything, for the test of the time limit (importable by a
spawned process)."""

import time


def hang(job, queue, cancel):  # noqa: ANN001, ARG001
    time.sleep(600)
