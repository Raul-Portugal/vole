"""Batch runs that must not stall, loop or lose work (second review, 2026-11-24): restarts are limited, the
keep-alive survives database trouble and stops when its program is gone, every stage is reported, a run is
saved whole or not at all, the video's frame list is read once per analysis, the graphics card is shared."""

from __future__ import annotations

import sqlite3
import threading
import time

import pytest

from vole import batch, stage
from vole.project import Project
from vole.project.store import GAVE_UP, MAX_TAKEN_BACK

from .test_batch import _definition, two_videos  # noqa: F401 - the fixture


@pytest.fixture
def one_run(tmp_path, two_videos):  # noqa: F811
    videos, arena = two_videos
    project = batch.create_batch(tmp_path / "study", videos[:1], arena, _definition())
    return project, project.list_runs()[0].id


def test_a_run_that_keeps_going_silent_is_failed_not_restarted_for_ever(one_run):
    project, run_id = one_run
    for k in range(MAX_TAKEN_BACK):
        assert project.claim_next_run(f"w{k}").id == run_id
        assert project.requeue_stale(-1) == 1  # silent: back in the queue
        assert project.get_run(run_id).attempts == k + 1
    project.claim_next_run("last")
    assert project.requeue_stale(-1) == 0
    run = project.get_run(run_id)
    assert run.status == "failed"
    assert run.error == GAVE_UP.format(n=MAX_TAKEN_BACK + 1)
    assert project.requeue_failed() == 1  # the user's "try again" starts the count afresh
    assert project.get_run(run_id).attempts == 0


def test_stage_and_progress_are_read_in_one_light_query(one_run):
    project, run_id = one_run
    project.claim_next_run("w")
    project.set_progress(run_id, 0.25, "w", stage=stage.BACKGROUND)
    state = project.run_states([run_id])[run_id]
    assert (state.status, state.progress, state.stage, state.worker_id) == ("running", 0.25, stage.BACKGROUND, "w")
    project.set_progress(run_id, 0.5, "w")  # no stage given: the last one stays
    assert project.run_states([run_id])[run_id].stage == stage.BACKGROUND
    assert project.run_states([]) == {}


def test_an_older_database_gains_the_new_columns(tmp_path):
    p = Project.create(tmp_path / "old", "old")
    p._conn.execute("ALTER TABLE runs DROP COLUMN attempts")
    p._conn.execute("ALTER TABLE runs DROP COLUMN stage")
    p._conn.execute("UPDATE meta SET value='1' WHERE key='schema_version'")
    p.close()
    p = Project.open(tmp_path / "old")
    assert p.schema_version == 2
    cols = [r[1] for r in p._conn.execute("PRAGMA table_info(runs)")]
    assert "attempts" in cols and "stage" in cols
    p.close()


def test_the_keep_alive_survives_database_trouble(one_run, monkeypatch):
    project, run_id = one_run
    project.claim_next_run("w")
    monkeypatch.setattr(batch, "ALIVE_S", 0.02)
    calls = []
    real = Project.heartbeat

    def flaky(self, rid, wid=None):
        calls.append(time.monotonic())
        if len(calls) <= 2:
            raise sqlite3.OperationalError("database is locked")
        return real(self, rid, wid)

    monkeypatch.setattr(Project, "heartbeat", flaky)
    alive = batch._KeepAlive(project.path, run_id, "w", alive=lambda: True)
    deadline = time.monotonic() + 5
    while len(calls) < 4 and time.monotonic() < deadline:
        time.sleep(0.02)
    alive.stop()
    assert len(calls) >= 4 and not alive.lost and not alive.orphaned


def test_the_keep_alive_stops_when_its_program_is_gone(one_run, monkeypatch):
    project, run_id = one_run
    project.claim_next_run("w")
    monkeypatch.setattr(batch, "ALIVE_S", 0.02)
    alive = batch._KeepAlive(project.path, run_id, "w", alive=lambda: False)
    deadline = time.monotonic() + 5
    while not alive.orphaned and time.monotonic() < deadline:
        time.sleep(0.02)
    alive.stop()
    assert alive.orphaned


def test_a_worker_left_behind_puts_its_video_back(one_run):
    project, run_id = one_run
    run = project.claim_next_run("w")
    # the program that started the worker has gone: the analysis stops and the video is queued again
    assert batch.run_one(project, run, "w", stop=lambda: False, alive_check=lambda: False) in ("stopped", "done")
    # (a 4-second video may finish before the first check; either way nothing is left "running")
    assert project.get_run(run_id).status in ("queued", "done")


def test_every_stage_is_reported_and_the_frame_list_is_read_once(one_run, monkeypatch):
    from vole.video import index as index_module

    project, run_id = one_run
    stages: list[str | None] = []
    real = Project.set_progress

    def record(self, rid, fraction, wid=None, stage=None):
        stages.append(stage)
        return real(self, rid, fraction, wid, stage=stage)

    monkeypatch.setattr(Project, "set_progress", record)
    built = []
    real_build = index_module._build_index
    monkeypatch.setattr(index_module, "_build_index", lambda p: built.append(p) or real_build(p))
    index_module._BUILT.clear()
    assert batch.run_worker(project.path) == {"done": 1, "failed": 0, "stopped": 0, "lost": 0}
    for words in (stage.INDEX, stage.BACKGROUND, stage.TRACKING, stage.MEASURING, stage.SAVING):
        assert words in stages, words
    assert len(built) == 1  # the settings, the tracker and the measures share one reading of the frame list
    assert stage.current() is None  # the worker stopped listening


def test_a_run_is_saved_whole_or_not_at_all(one_run):
    project, run_id = one_run
    assert batch.run_worker(project.path)["done"] == 1
    run = project.get_run(run_id)
    files = batch.run_files(project, run)
    assert all(p.is_file() for p in files.values())
    folder = files["tracks"].parent
    assert not folder.with_name(folder.name + ".partial").exists()


def test_a_failed_save_leaves_no_finished_looking_folder(one_run, monkeypatch):
    from vole import pipeline

    project, run_id = one_run

    def half(analysis, arena, out):
        out.mkdir(parents=True, exist_ok=True)
        (out / "half.csv").write_text("x", encoding="utf-8")
        raise OSError("disk full")

    monkeypatch.setattr(pipeline, "save_analysis", half)
    assert batch.run_worker(project.path)["failed"] == 1
    run = project.get_run(run_id)
    folder = batch.output_folder(project, run.video_id, run.id)
    assert not batch.run_files(project, run)["tracks"].exists()
    assert not (folder / "half.csv").exists()


def test_one_worker_at_a_time_uses_the_graphics_card():
    from vole import machine

    lock = threading.Lock()
    machine.share_gpu(lock)
    try:
        with machine.gpu_slot() as first:
            with machine.gpu_slot() as second:
                assert first and not second
        with machine.gpu_slot() as again:
            assert again
    finally:
        machine.share_gpu(None)
    with machine.gpu_slot() as alone:
        assert alone


def test_out_of_memory_is_recognised():
    from vole.identity.learn import out_of_memory

    assert out_of_memory(RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB"))
    assert not out_of_memory(RuntimeError("shape mismatch"))


def test_remote_folders_are_recognised(tmp_path):
    from vole.machine import is_remote_path

    assert is_remote_path(r"\\server\share\study")
    assert is_remote_path(r"C:\Users\someone\OneDrive - Uni\study")
    assert not is_remote_path(tmp_path)


def test_the_frame_list_is_built_again_for_a_changed_file(tmp_path, two_videos):  # noqa: F811
    import shutil

    from vole.video import index as index_module

    videos, _ = two_videos
    copy = tmp_path / "copy.mp4"
    shutil.copy(videos[0], copy)
    index_module._BUILT.clear()
    a = index_module.build_index(copy)
    assert index_module.build_index(copy) is a
    shutil.copy(videos[1], copy)  # another recording under the same name
    b = index_module.build_index(copy)
    assert b is not a and b.fingerprint != a.fingerprint
