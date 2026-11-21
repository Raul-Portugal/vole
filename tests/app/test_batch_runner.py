"""The application's batch: analyses queued in the results folder, paused, resumed, reused,
and workers that crash or hang (worker processes on a short synthetic video)."""

from __future__ import annotations

from dataclasses import replace

import pytest

from vole.app.batch_runner import working_folder
from vole.app.jobs import Job
from vole.measures import elevated_plus_maze

from .conftest import process_until


def _job(key, video, fit, out, animal_cm=9.0, depth_cm=2.0):
    definition = replace(elevated_plus_maze(), duration_s=None)
    definition = replace(definition, zone_rule=replace(definition.zone_rule, entry_depth_cm=depth_cm))
    return Job(key=key, video=str(video), arena=fit.to_arena().to_dict(), definition=definition.to_dict(),
               polarity="dark", animal_length_cm=animal_cm, out_dir=str(out))


def _watch(runner):
    seen = {"done": {}, "failed": {}, "cancelled": [], "progress": [], "finished": 0}
    runner.done.connect(lambda k, p: seen["done"].__setitem__(k, p))
    runner.failed.connect(lambda k, m: seen["failed"].__setitem__(k, m))
    runner.cancelled.connect(lambda k: seen["cancelled"].append(k))
    runner.progress.connect(lambda k, f: seen["progress"].append(f))
    runner.all_finished.connect(lambda: seen.__setitem__("finished", seen["finished"] + 1))
    return seen


def test_a_batch_runs_reuses_what_is_done_and_retries_what_failed(qapp, synth_maze, tmp_path):
    from vole.app.batch_runner import BatchRunner
    from vole.project import Project
    from vole.tracks import load_tracks

    synth, fit, animal_cm = synth_maze
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"this is not a video")
    out = tmp_path / "results"
    runner = BatchRunner(max_workers=2)
    seen = _watch(runner)
    jobs = [_job("good", synth.video_path, fit, out, animal_cm)]
    runner.start(jobs + [_job("bad", broken, fit, out, animal_cm)])  # a file that is not a video
    process_until(lambda: not runner.busy, timeout=180)
    assert set(seen["done"]) == {"good"} and set(seen["failed"]) == {"bad"}
    assert "could not be opened" in seen["failed"]["bad"]
    assert seen["finished"] == 1 and runner.reused == 0 and seen["progress"]
    paths = seen["done"]["good"]
    tracks = load_tracks(paths["tracks"])
    assert tracks.n_frames > 100 and tracks.found(0).mean() > 0.9
    for name in ("frames", "measures_long", "measures_wide", "run_record"):
        assert (working_folder(out) / paths[name]).exists()
    assert (working_folder(out) / "project.sqlite").exists()

    # the same request again: nothing is analysed, the earlier files come back at once
    seen2 = _watch(runner)
    runner.start(jobs)
    process_until(lambda: not runner.busy, timeout=30)
    assert runner.reused == 1 and seen2["done"]["good"] == paths and not seen2["progress"]

    # another entry rule changes only the measures: the tracking is reused (the session measures again)
    seen_rule = _watch(runner)
    runner.start([_job("good", synth.video_path, fit, out, animal_cm, depth_cm=3.0)])
    process_until(lambda: not runner.busy, timeout=30)
    assert runner.reused == 1 and seen_rule["done"]["good"] == paths and not seen_rule["progress"]

    # another animal size changes what the tracker looks for: a new analysis
    seen3 = _watch(runner)
    runner.start([_job("good", synth.video_path, fit, out, animal_cm + 2.0)])
    process_until(lambda: not runner.busy, timeout=180)
    assert runner.reused == 0 and seen3["done"]["good"] != paths
    runner.shutdown()
    project = Project.open(working_folder(out))
    assert [r.status for r in project.list_runs()] == ["done", "done"]
    project.close()


def test_pause_keeps_the_video_in_the_queue_and_start_carries_on(qapp, synth_maze, tmp_path):
    from vole.app.batch_runner import BatchRunner
    from vole.project import Project

    synth, fit, animal_cm = synth_maze
    out = tmp_path / "results"
    runner = BatchRunner(max_workers=1)
    seen = _watch(runner)
    jobs = [_job("a", synth.video_path, fit, out, animal_cm)]
    runner.start(jobs)
    process_until(lambda: seen["progress"], timeout=120)  # it is being analysed
    runner.cancel()
    assert runner.paused
    process_until(lambda: not runner.busy, timeout=60)
    assert seen["cancelled"] == ["a"] and not seen["done"]
    project = Project.open(working_folder(out))
    assert [r.status for r in project.list_runs()] == ["queued"]
    project.close()

    seen2 = _watch(runner)
    runner.start(jobs)
    process_until(lambda: not runner.busy, timeout=180)
    assert set(seen2["done"]) == {"a"} and runner.reused == 0
    project = Project.open(working_folder(out))
    assert [r.status for r in project.list_runs()] == ["done"]  # the same run, finished
    project.close()
    runner.shutdown()


def test_work_left_running_by_a_crashed_window_is_taken_up_again(qapp, synth_maze, tmp_path, monkeypatch):
    import vole.app.batch_runner as br
    from vole.batch import open_project, request
    from vole.project import Project

    synth, fit, animal_cm = synth_maze
    out = tmp_path / "results"
    job = _job("a", synth.video_path, fit, out, animal_cm)
    from vole.arena import Arena
    from vole.measures import AssayDefinition

    project = open_project(working_folder(out))
    run_id = request(project, job.video, Arena.from_dict(job.arena), AssayDefinition.from_dict(job.definition),
                     job.polarity, job.animal_length_cm)
    assert project.claim_next_run("worker-of-a-window-that-crashed").id == run_id
    project.close()
    monkeypatch.setattr(br, "REQUEUE_S", 0.0)  # its last sign of life is "long" ago
    runner = br.BatchRunner(max_workers=1)
    seen = _watch(runner)
    runner.start([job])
    process_until(lambda: not runner.busy, timeout=180)
    assert set(seen["done"]) == {"a"}
    project = Project.open(working_folder(out))
    assert [(r.id, r.status) for r in project.list_runs()] == [(run_id, "done")]
    project.close()
    runner.shutdown()


def test_waiting_work_with_old_settings_is_cancelled(qapp, synth_maze, tmp_path):
    from vole.app.batch_runner import BatchRunner
    from vole.arena import Arena
    from vole.batch import open_project, request
    from vole.measures import AssayDefinition
    from vole.project import Project

    synth, fit, animal_cm = synth_maze
    out = tmp_path / "results"
    old = _job("a", synth.video_path, fit, out, animal_cm, depth_cm=1.0)
    project = open_project(working_folder(out))
    old_id = request(project, old.video, Arena.from_dict(old.arena), AssayDefinition.from_dict(old.definition),
                     old.polarity, old.animal_length_cm)
    project.close()
    runner = BatchRunner(max_workers=1)
    seen = _watch(runner)
    runner.start([_job("a", synth.video_path, fit, out, animal_cm)])
    process_until(lambda: not runner.busy, timeout=180)
    assert set(seen["done"]) == {"a"}
    project = Project.open(working_folder(out))
    assert {r.id: r.status for r in project.list_runs()}[old_id] == "cancelled"
    project.close()
    runner.shutdown()


@pytest.mark.parametrize("worker, words", [("crash", "stopped unexpectedly"), ("hang", "no progress")])
def test_a_worker_that_crashes_or_hangs_fails_its_video(qapp, synth_maze, tmp_path, worker, words):
    from vole.app.batch_runner import BatchRunner

    from . import batch_workers

    synth, fit, animal_cm = synth_maze
    runner = BatchRunner(max_workers=1, stall_s=3.0, target=getattr(batch_workers, worker))
    seen = _watch(runner)
    runner.start([_job("a", synth.video_path, fit, tmp_path / "results", animal_cm)])
    process_until(lambda: not runner.busy, timeout=90)
    assert set(seen["failed"]) == {"a"} and words in seen["failed"]["a"]
    runner.shutdown()


def test_a_finished_analysis_whose_files_are_gone_is_run_again(synth_maze, tmp_path):
    import shutil

    from vole.arena import Arena
    from vole.batch import open_project, request
    from vole.measures import AssayDefinition

    synth, fit, animal_cm = synth_maze
    out = tmp_path / "results"
    job = _job("a", synth.video_path, fit, out, animal_cm)
    args = (Arena.from_dict(job.arena), AssayDefinition.from_dict(job.definition), job.polarity, job.animal_length_cm)
    project = open_project(working_folder(out))
    first = request(project, job.video, *args)
    project.claim_next_run("w")
    project.finish_run(first, "tracks/x.h5", "w")
    assert request(project, job.video, *args) != first  # finished, but its files were never there
    project.close()
    shutil.rmtree(out)


def test_a_video_moved_to_another_folder_is_followed(synth_maze, tmp_path):
    import shutil

    from vole.arena import Arena
    from vole.batch import open_project, request
    from vole.measures import AssayDefinition

    synth, fit, animal_cm = synth_maze
    old = tmp_path / "old" / "mouse.mp4"
    old.parent.mkdir()
    shutil.copy(synth.video_path, old)
    out = tmp_path / "results"
    job = _job("a", old, fit, out, animal_cm)
    args = (Arena.from_dict(job.arena), AssayDefinition.from_dict(job.definition), job.polarity, job.animal_length_cm)
    project = open_project(working_folder(out))
    run = request(project, old, *args)
    new = tmp_path / "new" / "mouse.mp4"
    new.parent.mkdir()
    shutil.move(old, new)
    assert request(project, new, *args) == run  # the same recording and request
    assert project.resolve_video(project.get_run(run).video_id) == new
    project.close()
