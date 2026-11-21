"""What the machine offers: videos at once from threads and free memory."""

from __future__ import annotations

import vole.machine as M


def test_videos_at_once_follows_threads_memory_and_videos(monkeypatch):
    monkeypatch.setattr(M, "available_memory_gb", lambda: 64.0)
    for threads, expected in ((2, 1), (4, 2), (8, 4), (16, 4), (32, 8), (128, 8)):
        monkeypatch.setattr(M, "cpu_threads", lambda t=threads: t)
        assert M.videos_at_once() == expected, threads  # never fewer than half the threads up to four
    monkeypatch.setattr(M, "cpu_threads", lambda: 32)
    assert M.videos_at_once(n_videos=3) == 3
    monkeypatch.setattr(M, "available_memory_gb", lambda: 2.0)
    assert M.videos_at_once() == 2 and M.videos_at_once(pose=True) == 1
    monkeypatch.setattr(M, "available_memory_gb", lambda: None)  # unknown: threads decide
    assert M.videos_at_once() == 8


def test_free_memory_is_read_on_this_computer():
    free = M.available_memory_gb()
    assert free is None or free > 0
