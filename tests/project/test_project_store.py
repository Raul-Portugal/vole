from __future__ import annotations

import multiprocessing as mp
import shutil
import sqlite3
import time
from pathlib import Path
from typing import Any

import pytest
from project_claim_worker import claim_all

from conftest import video_kwargs
from vole.project import (
    AlreadyExists,
    FingerprintMismatch,
    NotAProject,
    NotFound,
    Project,
    ProjectError,
    ProjectExists,
    RunStateError,
    SchemaTooNew,
    VideoNotFound,
)

# ------------------------------------------------------------------ lifecycle


def test_create_open_close(tmp_path: Path) -> None:
    folder = tmp_path / "S.vole"
    with Project.create(folder, "My study") as p:
        assert p.name == "My study"
        assert p.schema_version >= 1
        for sub in ("tracks", "arenas", "cache"):
            assert (folder / sub).is_dir()
        assert p._conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert p._conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    with Project.open(folder) as p2:
        assert p2.name == "My study"


def test_open_non_project(tmp_path: Path) -> None:
    with pytest.raises(NotAProject, match="does not contain"):
        Project.open(tmp_path)


def test_open_garbage_database(tmp_path: Path) -> None:
    (tmp_path / "project.sqlite").write_bytes(b"this is not a database" * 50)
    with pytest.raises(NotAProject):
        Project.open(tmp_path)


def test_create_over_existing(tmp_path: Path) -> None:
    Project.create(tmp_path / "S.vole", "a").close()
    with pytest.raises(ProjectExists, match="already contains"):
        Project.create(tmp_path / "S.vole", "b")


def test_newer_schema_refused(tmp_path: Path) -> None:
    folder = tmp_path / "S.vole"
    Project.create(folder, "a").close()
    conn = sqlite3.connect(folder / "project.sqlite")
    conn.execute("UPDATE meta SET value='999' WHERE key='schema_version'")
    conn.commit()
    conn.close()
    with pytest.raises(SchemaTooNew, match="newer version"):
        Project.open(folder)


# ------------------------------------------------------------------- subjects


def test_subjects_crud(project: Project) -> None:
    sid = project.add_subject("m1", group="ctl", sex="M", extra={"cage": 3})
    s = project.get_subject(sid)
    assert (s.name, s.group, s.sex, s.extra) == ("m1", "ctl", "M", {"cage": 3})
    project.update_subject(sid, treatment="saline", group="drug", extra={"cage": 4})
    s = project.get_subject(sid)
    assert (s.treatment, s.group, s.extra) == ("saline", "drug", {"cage": 4})
    project.add_subject("m2")
    assert [x.name for x in project.list_subjects()] == ["m1", "m2"]
    with pytest.raises(NotFound):
        project.get_subject(999)
    with pytest.raises(ProjectError):
        project.update_subject(sid, colour="red")


def test_subject_names_unique(project: Project) -> None:
    sid = project.add_subject("m1")
    with pytest.raises(AlreadyExists, match="m1"):
        project.add_subject("m1")
    other = project.add_subject("m2")
    with pytest.raises(AlreadyExists):
        project.update_subject(other, name="m1")
    assert project.get_subject(sid).name == "m1"


# --------------------------------------------------------------------- videos


def test_relative_path_stored(project: Project, video_id: int) -> None:
    v = project.get_video(video_id)
    assert v.rel_path == "../videos/a.mp4"
    assert Path(v.abs_path).is_absolute()
    assert project.resolve_video(video_id).is_file()


def test_moving_parent_folder_keeps_videos_found(tmp_path: Path) -> None:
    root = tmp_path / "old_place"
    (root / "videos").mkdir(parents=True)
    video = root / "videos" / "a.mp4"
    video.write_bytes(b"x")
    with Project.create(root / "Study.vole", "S") as p:
        vid = p.add_video(video, "fp", **video_kwargs())
    new_root = tmp_path / "somewhere" / "new_place"
    new_root.parent.mkdir()
    shutil.move(str(root), str(new_root))
    with Project.open(new_root / "Study.vole") as p:
        assert p.resolve_video(vid) == (new_root / "videos" / "a.mp4").resolve()


def test_missing_video(project: Project, video_id: int) -> None:
    project.resolve_video(video_id).unlink()
    with pytest.raises(VideoNotFound, match=r"a\.mp4"):
        project.resolve_video(video_id)


def test_relink(project: Project, video_id: int, tmp_path: Path) -> None:
    old = project.resolve_video(video_id)
    new = tmp_path / "elsewhere" / "renamed.mp4"
    new.parent.mkdir()
    shutil.move(str(old), str(new))
    with pytest.raises(FingerprintMismatch, match="not the same"):
        project.relink_video(video_id, new, "other-fp")
    with pytest.raises(VideoNotFound):
        project.resolve_video(video_id)
    project.relink_video(video_id, new, "fp-a")
    assert project.resolve_video(video_id) == new.resolve()


def test_duplicate_fingerprint(project: Project, video_id: int, tmp_path: Path) -> None:
    again = project.add_video(tmp_path / "copy.mp4", "fp-a", **video_kwargs())
    assert again == video_id
    assert len(project.list_videos()) == 1


def test_exclusion_needs_reason(project: Project, video_id: int) -> None:
    with pytest.raises(ProjectError, match="why"):
        project.exclude_video(video_id, "  ")
    project.exclude_video(video_id, "camera fell over")
    assert project.list_videos() == []
    (v,) = project.list_videos(include_excluded=True)
    assert v.excluded and v.exclusion_reason == "camera fell over"


def test_assign_subjects(project: Project, video_id: int) -> None:
    a, b = project.add_subject("a"), project.add_subject("b")
    project.assign_subject(video_id, b, "2")
    project.assign_subject(video_id, a)
    pairs = [(s, x.name) for s, x in project.subjects_in_video(video_id)]
    assert pairs == [("1", "a"), ("2", "b")]
    project.assign_subject(video_id, b, "1")  # reassigning a slot replaces it
    pairs = [(s, x.name) for s, x in project.subjects_in_video(video_id)]
    assert pairs == [("1", "b"), ("2", "b")]


# --------------------------------------------------------------------- arenas


def test_arena_versioning(project: Project) -> None:
    first = project.save_arena("epm", {"zones": [1]})
    second = project.save_arena("epm", {"zones": [1, 2]})
    project.save_arena("open", {})
    assert first != second
    assert project.get_arena(first).definition == {"zones": [1]}
    latest = project.latest_arena("epm")
    assert (latest.id, latest.version, latest.definition) == (second, 2, {"zones": [1, 2]})
    assert len(project.list_arenas()) == 3
    with pytest.raises(NotFound):
        project.latest_arena("nope")


# ---------------------------------------------------------------------- queue


def test_queue_order_and_states(project: Project, video_id: int) -> None:
    ids = [project.enqueue_run(video_id, "classical", {"n": i}) for i in range(3)]
    run = project.claim_next_run("w1")
    assert run is not None and run.id == ids[0] and run.status == "running"
    assert run.worker_id == "w1" and run.record == {"n": 0}
    assert len(run.record_sha256) == 64
    second = project.claim_next_run("w1")
    assert second is not None and second.id == ids[1]
    project.set_progress(ids[0], 0.5)
    assert project.get_run(ids[0]).progress == 0.5
    project.heartbeat(ids[0])
    project.finish_run(ids[0], "tracks/1.h5")
    done = project.get_run(ids[0])
    assert done.status == "done" and done.tracks_relpath == "tracks/1.h5" and done.progress == 1.0
    latest = project.latest_done_run(video_id)
    assert latest is not None and latest.id == ids[0]
    assert project.latest_done_run(video_id, "pose") is None
    assert [r.id for r in project.list_runs(status="queued")] == [ids[2]]
    assert len(project.list_runs(video_id=video_id)) == 3


def test_record_is_canonical(project: Project, video_id: int) -> None:
    a = project.enqueue_run(video_id, "classical", {"a": 1, "b": 2})
    b = project.enqueue_run(video_id, "classical", {"b": 2, "a": 1})
    assert project.get_run(a).record_sha256 == project.get_run(b).record_sha256


def test_invalid_transitions(project: Project, video_id: int) -> None:
    with pytest.raises(ProjectError, match="Unknown kind"):
        project.enqueue_run(video_id, "magic", {})
    rid = project.enqueue_run(video_id, "pose", {})
    for call in (
        lambda: project.finish_run(rid, "x"),
        lambda: project.fail_run(rid, "x"),
        lambda: project.heartbeat(rid),
        lambda: project.set_progress(rid, 0.1),
    ):
        with pytest.raises(RunStateError, match="queued"):
            call()
    project.claim_next_run("w")
    project.finish_run(rid, "x")
    with pytest.raises(RunStateError):
        project.finish_run(rid, "x")
    with pytest.raises(RunStateError):
        project.cancel_run(rid)
    with pytest.raises(NotFound):
        project.get_run(12345)


def test_cancel(project: Project, video_id: int) -> None:
    rid = project.enqueue_run(video_id, "manual", {})
    project.cancel_run(rid)
    assert project.get_run(rid).status == "cancelled"
    assert project.claim_next_run("w") is None
    with pytest.raises(RunStateError):  # a cancelled run cannot report progress
        project.set_progress(rid, 0.2)


def test_failed_run_keeps_error_and_can_requeue(project: Project, video_id: int) -> None:
    rid = project.enqueue_run(video_id, "classical", {})
    project.claim_next_run("w")
    project.fail_run(rid, "The video ended early.")
    run = project.get_run(rid)
    assert run.status == "failed" and run.error == "The video ended early."
    assert project.requeue_failed() == 1
    assert project.get_run(rid).status == "queued"


def test_requeue_stale_short_timeout(project: Project, video_id: int) -> None:
    rid = project.enqueue_run(video_id, "classical", {})
    project.claim_next_run("w")
    assert project.requeue_stale(60) == 0
    time.sleep(0.3)
    assert project.requeue_stale(0.1) == 1
    assert project.get_run(rid).status == "queued"
    # A heartbeat keeps a run alive.
    project.claim_next_run("w")
    time.sleep(0.3)
    project.heartbeat(rid)
    assert project.requeue_stale(0.2) == 0


def test_crash_recovery_in_new_project_object(tmp_path: Path) -> None:
    folder = tmp_path / "S.vole"
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x")
    p = Project.create(folder, "S")
    vid = p.add_video(video, "fp", **video_kwargs())
    rid = p.enqueue_run(vid, "classical", {"x": 1})
    assert p.claim_next_run("dead-worker") is not None
    # Simulate a crash: the run is left 'running' with an ancient heartbeat.
    p._conn.execute(
        "UPDATE runs SET heartbeat_at='2000-01-01T00:00:00.000000Z' WHERE id=?", (rid,)
    )
    p._conn.close()  # no clean shutdown of the project object
    with Project.open(folder) as fresh:
        assert fresh.get_run(rid).status == "running"
        assert fresh.requeue_stale(30) == 1
        again = fresh.claim_next_run("new-worker")
        assert again is not None and again.id == rid and again.worker_id == "new-worker"


# ---------------------------------------------------------------- concurrency


def test_four_processes_claim_each_run_once(tmp_path: Path) -> None:
    folder = tmp_path / "S.vole"
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x")
    with Project.create(folder, "S") as p:
        vid = p.add_video(video, "fp", **video_kwargs())
        expected = {p.enqueue_run(vid, "classical", {"i": i}) for i in range(60)}
    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    procs = [ctx.Process(target=claim_all, args=(str(folder), f"w{i}", out)) for i in range(4)]
    for proc in procs:
        proc.start()
    results = [out.get(timeout=120) for _ in procs]
    for proc in procs:
        proc.join(timeout=30)
        assert proc.exitcode == 0
    claimed = [rid for _, ids in results for rid in ids]
    assert len(claimed) == len(set(claimed)) == 60
    assert set(claimed) == expected
    with Project.open(folder) as p:
        assert len(p.list_runs(status="done")) == 60


# -------------------------------------------------------------------- results


def _rows(value: float) -> list[dict[str, Any]]:
    return [
        {"assay": "epm", "measure": "open_arm_time", "individual": "1", "value": value,
         "unit": "s", "definition": "time in open arms"},
        {"assay": "epm", "measure": "entries", "individual": "1", "value": 3,
         "unit": "count", "definition": "entries"},
    ]


def test_results_replace_stale_and_query(
    project: Project, video_id: int, tmp_path: Path
) -> None:
    other = tmp_path / "b.mp4"
    other.write_bytes(b"y")
    vid2 = project.add_video(other, "fp-b", **video_kwargs())
    r1 = project.enqueue_run(video_id, "classical", {})
    r2 = project.enqueue_run(vid2, "classical", {})
    project.save_results(r1, _rows(10.0))
    project.save_results(r2, _rows(20.0))
    project.save_results(r1, _rows(11.0))  # replaces, not appends
    got = project.get_results(run_id=r1)
    assert len(got) == 2 and got[0].value == 11.0 and not got[0].stale
    assert got[0].unit == "s" and got[0].definition == "time in open arms"
    project.mark_results_stale(r1)
    assert all(r.stale for r in project.get_results(run_id=r1))
    assert not any(r.stale for r in project.get_results(run_id=r2))
    assert {r.run_id for r in project.get_results(video_id=vid2)} == {r2}
    assert len(project.get_results()) == 4
    project.save_results(r1, _rows(12.0))  # fresh results are not stale
    assert not any(r.stale for r in project.get_results(run_id=r1))


def test_a_worker_that_lost_its_run_cannot_overwrite_the_new_owner(project: Project, video_id: int) -> None:
    rid = project.enqueue_run(video_id, "classical", {})
    assert project.claim_next_run("A").id == rid
    assert project.requeue_stale(timeout_s=-1) == 1  # A went silent; the run goes back in the queue
    assert project.claim_next_run("B").id == rid
    for late_call in (
        lambda: project.heartbeat(rid, "A"),
        lambda: project.set_progress(rid, 0.5, "A"),
        lambda: project.finish_run(rid, "from_A.h5", "A"),
        lambda: project.fail_run(rid, "boom", "A"),
    ):
        with pytest.raises(RunStateError, match="now belongs to 'B'"):
            late_call()
    project.finish_run(rid, "from_B.h5", "B")
    assert project.get_run(rid).tracks_relpath == "from_B.h5"


def test_finishing_a_run_can_store_its_results_in_the_same_step(project: Project, video_id: int) -> None:
    rid = project.enqueue_run(video_id, "classical", {})
    project.claim_next_run("A")
    rows = [{"assay": "epm", "measure": "open_time", "individual": "", "value": 1.5, "unit": "s"}]
    project.finish_run(rid, "t.h5", "A", results=rows)
    assert [r.value for r in project.get_results(run_id=rid)] == [1.5]
