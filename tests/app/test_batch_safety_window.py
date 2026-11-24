"""The batch runner's window side: a sleep of the computer does not fail the videos in progress, and a long
video may stay silent longer (second review, 2026-11-24)."""

from __future__ import annotations

import time

import pytest

from tests.test_batch import _definition, two_videos  # noqa: F401 - the fixture
from vole import batch


@pytest.fixture
def one_run(tmp_path, two_videos):  # noqa: F811
    videos, arena = two_videos
    project = batch.create_batch(tmp_path / "study", videos[:1], arena, _definition())
    return project, project.list_runs()[0].id


def test_a_sleep_does_not_fail_the_videos_in_progress(qapp, one_run):
    """The window's clock jumps by an hour (the computer slept): nothing is failed or taken back."""
    from tests.app import batch_workers
    from vole.app.batch_runner import BatchRunner
    from vole.app.jobs import Job

    project, run_id = one_run
    run = project.get_run(run_id)
    video = project.get_video(run.video_id).abs_path
    rec = run.record
    job = Job(key="v", video=video, arena=rec["arena"], definition=rec["definition"], polarity=rec["polarity"],
              animal_length_cm=rec["animal_length_cm"], out_dir=str(project.path))
    project.close()
    runner = BatchRunner(max_workers=1, stall_s=5.0, target=batch_workers.hang, stall_per_video_s=0)
    failed = []
    runner.failed.connect(lambda k, m: failed.append(m))
    runner.start([job])
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        qapp.processEvents()
        states = runner._project.run_states(runner._runs.values())
        if any(s.status == "running" for s in states.values()):
            break
        time.sleep(0.05)
    runner.poll()
    # an hour passes for the window's clock between two checks
    runner._polled -= 3600
    runner._last = {k: (v[0], v[1] - 3600) for k, v in runner._last.items()}
    runner.poll()
    states = runner._project.run_states(runner._runs.values())
    assert not failed and all(s.status == "running" for s in states.values())
    runner.shutdown()


def test_a_long_video_may_stay_silent_longer(one_run):
    from vole.app.batch_runner import BatchRunner

    project, run_id = one_run
    runner = BatchRunner(max_workers=1, stall_s=600.0, stall_per_video_s=1.0)
    runner._project = project
    duration = project.get_video(project.get_run(run_id).video_id).duration_s
    assert runner._limit(run_id) == max(600.0, duration)
    runner.stall_per_video_s = 1000.0
    assert runner._limit(run_id) == pytest.approx(1000.0 * duration)
    runner._project = None
