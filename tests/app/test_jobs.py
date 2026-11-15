"""Analysis in worker processes, end to end on a short synthetic video."""

from __future__ import annotations

from dataclasses import replace

import pytest

from vole.app.jobs import Job, plain_error
from vole.measures import elevated_plus_maze

from .conftest import process_until


def _job(key, video, fit, out, animal_cm=9.0):
    definition = replace(elevated_plus_maze(), duration_s=None)
    return Job(key=key, video=str(video), arena=fit.to_arena().to_dict(), definition=definition.to_dict(),
               polarity="dark", animal_length_cm=animal_cm, out_dir=str(out))


def test_worker_process_analyses_one_video_and_a_bad_one_does_not_stop_it(qapp, synth_maze, tmp_path):
    from vole.app.runner import JobRunner
    from vole.tracks import load_tracks

    synth, fit, animal_cm = synth_maze
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"this is not a video")
    runner = JobRunner(max_workers=2)
    done, failed, progress = {}, {}, []
    runner.done.connect(lambda k, p: done.__setitem__(k, p))
    runner.failed.connect(lambda k, m: failed.__setitem__(k, m))
    runner.progress.connect(lambda k, f: progress.append(f))
    runner.start([_job("good", synth.video_path, fit, tmp_path / "out", animal_cm),
                  _job("bad", broken, fit, tmp_path / "out", animal_cm)])
    process_until(lambda: not runner.busy, timeout=120)

    assert set(done) == {"good"} and set(failed) == {"bad"}
    assert "could not be opened" in failed["bad"] and "try again" in failed["bad"]
    assert progress and max(progress) == 1.0
    tracks = load_tracks(done["good"]["tracks"])
    assert tracks.n_frames > 100 and tracks.found(0).mean() > 0.9
    for name in ("frames", "measures_long", "measures_wide", "run_record"):
        assert (tmp_path / "out").joinpath(done["good"][name]).exists()


def test_cancel_stops_the_worker(qapp, synth_maze, tmp_path):
    from vole.app.runner import JobRunner

    synth, fit, animal_cm = synth_maze
    runner = JobRunner(max_workers=1)
    outcome = {}
    runner.cancelled.connect(lambda k: outcome.__setitem__(k, "cancelled"))
    runner.done.connect(lambda k, _p: outcome.__setitem__(k, "done"))
    runner.start([_job("a", synth.video_path, fit, tmp_path, animal_cm),
                  _job("b", synth.video_path, fit, tmp_path, animal_cm)])
    runner.cancel()  # "a" has started (its process is loading), "b" is still waiting
    process_until(lambda: not runner.busy, timeout=120)
    assert outcome == {"a": "cancelled", "b": "cancelled"}


@pytest.mark.parametrize("exc, words", [
    (MemoryError(), "ran out of memory"),
    (PermissionError("denied"), "not writable"),
    (RuntimeError("boom"), "Something went wrong"),
])
def test_errors_are_explained_in_plain_words(exc, words):
    assert words in plain_error(exc, "x.mp4")


def test_a_worker_that_hangs_is_stopped_and_reported(qapp, tmp_path):
    from vole.app.runner import JobRunner

    from .hang_worker import hang

    runner = JobRunner(max_workers=1, stall_s=3.0, target=hang)
    failed = {}
    runner.failed.connect(lambda k, m: failed.__setitem__(k, m))
    runner.start([Job(key="stuck", video="x.mp4", arena={}, definition={}, polarity="dark",
                      animal_length_cm=9.0, out_dir=str(tmp_path))])
    process_until(lambda: not runner.busy, timeout=60)
    assert set(failed) == {"stuck"} and "no progress" in failed["stuck"]
