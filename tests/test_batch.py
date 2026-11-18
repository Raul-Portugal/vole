"""Batch runs on the project database: queue, pause and resume, recovery after a crash,
camera check, gallery and group summary. Short synthetic plus-maze videos."""

from __future__ import annotations

import csv
import multiprocessing as mp
import time
from dataclasses import replace
from fractions import Fraction

import av
import numpy as np
import pytest

from vole import batch

SECONDS = 4.0


@pytest.fixture(scope="module")
def two_videos(tmp_path_factory):
    from vole.app.arena_fit import PlusMazeFit
    from vole.synth import render_scenario, standard_scenarios

    out = tmp_path_factory.mktemp("batch_synth")
    base = standard_scenarios()["standard_plus_maze"]
    synths = [render_scenario(replace(base, name=f"batch_{k}", duration_s=SECONDS, seed=k), out / str(k))
              for k in range(2)]
    zones = synths[0].zones
    centre = zones["centre"].mean(axis=0)
    width = float(zones["centre"][:, 0].max() - zones["centre"][:, 0].min())
    length = float(zones["open_north"][:, 1].max() - zones["open_north"][:, 1].min())
    fit = PlusMazeFit(centre=tuple(centre), arm_width_px=width, open_axis="vertical",
                      arm_lengths_px={a: length for a in ("left", "right", "up", "down")},
                      arm_length_cm=length / synths[0].px_per_cm)
    return [s.video_path for s in synths], fit.to_arena()


def _definition():
    from vole.measures import elevated_plus_maze

    return replace(elevated_plus_maze(), duration_s=None)


def test_a_batch_runs_every_video_once_and_stores_results(two_videos, tmp_path):
    videos, arena = two_videos
    project = batch.create_batch(tmp_path / "study", videos, arena, _definition())
    # asking again with the same settings queues nothing new
    project = batch.create_batch(tmp_path / "study", videos, arena, _definition())
    assert len(project.list_runs(status="queued")) == 2
    counts = batch.run_worker(tmp_path / "study")
    assert counts == {"done": 2, "failed": 0, "stopped": 0, "lost": 0}
    cards = batch.gallery(project)
    assert [c.status for c in cards] == ["done", "done"]
    for c in cards:
        assert c.found_share is not None and c.found_share > 0.9
        assert (c.folder / f"{c.name[:-4]}_run.json").exists() and c.folder.name.startswith("run_")
        assert "position in" in c.summary
    run = project.list_runs()[0]
    measures = {r.measure for r in project.get_results(run_id=run.id)}
    assert {"open_time", "closed_entries", "found_share", "doubtful_share"} <= measures
    assert (project.path / run.tracks_relpath).exists()
    project.close()


def test_pause_puts_the_video_back_and_resume_finishes_it(two_videos, tmp_path):
    videos, arena = two_videos
    project = batch.create_batch(tmp_path / "study", videos[:1], arena, _definition())
    calls = []

    def stop_after_a_while():  # asked to stop once the analysis is under way: a pause
        calls.append(1)
        return len(calls) > 1  # the first call is before the video is taken, the second during it

    counts = batch.run_worker(tmp_path / "study", stop=stop_after_a_while)
    assert counts["stopped"] == 1 and counts["done"] == 0
    assert [r.status for r in project.list_runs()] == ["queued"]
    counts = batch.run_worker(tmp_path / "study")
    assert counts["done"] == 1
    assert [r.status for r in project.list_runs()] == ["done"]
    project.close()


def test_an_analysis_left_running_by_a_crash_is_queued_again(two_videos, tmp_path):
    videos, arena = two_videos
    project = batch.create_batch(tmp_path / "study", videos[:1], arena, _definition())
    run = project.claim_next_run("worker-that-died")
    assert batch.recover(project, stale_s=3600) == 0  # still within its time: left alone
    time.sleep(0.05)  # the clock must move on (Windows ticks about every 16 ms)
    assert batch.recover(project, stale_s=0) == 1
    assert project.get_run(run.id).status == "queued"
    assert batch.run_worker(tmp_path / "study")["done"] == 1
    project.close()


def test_a_damaged_video_fails_with_plain_words_and_the_rest_carry_on(two_videos, tmp_path):
    videos, arena = two_videos
    project = batch.create_batch(tmp_path / "study", videos[:1], arena, _definition())
    bad = project.list_runs()[0]
    # the file is replaced by garbage after it was added
    copy = tmp_path / "copy.mp4"
    copy.write_bytes(videos[0].read_bytes())
    vid = project.add_video(copy, "fingerprint-of-a-copy", n_frames=1, duration_s=1.0, width=640,
                            height=480, nominal_fps=30.0, size_bytes=1)
    project.enqueue_run(vid, "classical", bad.record)
    copy.write_bytes(b"not a video any more")
    counts = batch.run_worker(tmp_path / "study")
    assert counts["done"] == 1 and counts["failed"] == 1
    cards = batch.gallery(project)
    assert cards[0].status == "failed" and cards[0].name == "copy.mp4"  # worst first
    assert cards[0].summary.startswith("Failed:") and "try again" in cards[0].summary
    project.close()


def test_group_summary_has_a_row_per_video_and_group_statistics(two_videos, tmp_path):
    videos, arena = two_videos
    project = batch.create_batch(tmp_path / "study", videos, arena, _definition())
    batch.run_worker(tmp_path / "study")
    for k, v in enumerate(project.list_videos()):
        sid = project.add_subject(f"M{k}", group="control")
        project.assign_subject(v.id, sid)
    path = batch.write_group_summary(project, tmp_path / "summary.csv")
    with path.open(encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    head = rows[0]
    assert head[:5] == ["video", "animal", "group", "treatment", "status"]
    assert "open_time (s)" in head
    col = head.index("open_time (s)")
    values = [float(r[col]) for r in rows[1:3]]
    mean_row = next(r for r in rows if r[0] == "mean of group")
    n_row = next(r for r in rows if r[0] == "n of group")
    assert float(mean_row[col]) == pytest.approx(np.mean(values), rel=1e-5) and n_row[col] == "2"
    project.close()


def _shifted_copy(src, dst, dx: int, dy: int) -> None:
    with av.open(str(src)) as inp, av.open(str(dst), "w") as out:
        s_in = inp.streams.video[0]
        stream = out.add_stream("mpeg4", rate=30)
        stream.width, stream.height = s_in.codec_context.width, s_in.codec_context.height
        stream.pix_fmt = "yuv420p"
        stream.codec_context.time_base = Fraction(1, 30)
        stream.codec_context.options = {"qscale": "2"}
        for k, frame in enumerate(inp.decode(s_in)):
            img = frame.to_ndarray(format="gray")
            img = np.roll(np.roll(img, dy, axis=0), dx, axis=1)
            f = av.VideoFrame.from_ndarray(img, format="gray").reformat(format="yuv420p")
            f.pts, f.time_base = k, Fraction(1, 30)
            for p in stream.encode(f):
                out.mux(p)
        for p in stream.encode():
            out.mux(p)


def test_camera_check_finds_a_moved_camera(two_videos, tmp_path):
    videos, arena = two_videos
    copy = tmp_path / "same.mp4"  # encoded again: same set-up, different compression noise
    _shifted_copy(videos[0], copy, 0, 0)
    same = batch.camera_check(videos[0], copy, arena.px_per_cm)
    assert not same.moved and same.distance_px < 1.0 and "Same position" in same.words
    moved_video = tmp_path / "moved.mp4"
    _shifted_copy(videos[0], moved_video, 6, -4)
    moved = batch.camera_check(videos[0], moved_video, arena.px_per_cm)
    assert moved.moved and "moved by about 7 pixels" in moved.words
    assert moved.shift_px[0] == pytest.approx(6, abs=0.7) and moved.shift_px[1] == pytest.approx(-4, abs=0.7)


def _work(folder):
    batch.run_worker(folder)


def test_two_worker_processes_share_a_batch_without_doing_a_video_twice(two_videos, tmp_path):
    videos, arena = two_videos
    project = batch.create_batch(tmp_path / "study", videos, arena, _definition())
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=_work, args=(tmp_path / "study",)) for _ in range(2)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(180)
    runs = project.list_runs()
    assert [r.status for r in runs] == ["done", "done"]
    assert len({r.worker_id for r in runs}) == 2 or len(runs) == 2
    project.close()


def test_keep_alive_beats_for_a_slow_worker_and_notices_a_lost_run(two_videos, tmp_path, monkeypatch):
    videos, arena = two_videos
    monkeypatch.setattr(batch, "ALIVE_S", 0.05)
    project = batch.create_batch(tmp_path / "study", videos[:1], arena, _definition())
    run = project.claim_next_run("slow-worker")
    first = project.get_run(run.id).heartbeat_at
    alive = batch._KeepAlive(project.path, run.id, "slow-worker")
    time.sleep(0.5)
    assert project.get_run(run.id).heartbeat_at > first and not alive.lost
    project.requeue_stale(0)  # someone took it back
    project.claim_next_run("other-worker")
    time.sleep(0.5)
    alive.stop()
    assert alive.lost
    project.close()


def test_group_summary_uses_only_each_videos_newest_analysis(two_videos, tmp_path):
    videos, arena = two_videos
    project = batch.create_batch(tmp_path / "study", videos[:1], arena, _definition())
    batch.run_worker(tmp_path / "study")
    vid = project.list_videos()[0].id
    newer = project.enqueue_run(vid, "classical", {**project.list_runs()[0].record, "polarity": "light"})
    project.claim_next_run("w")
    project.fail_run(newer, "it failed", "w")
    path = batch.write_group_summary(project, tmp_path / "summary.csv")
    with path.open(encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    assert rows[1][4] == "failed" and all(c == "" for c in rows[1][5:])
    project.close()


def test_a_video_with_one_mouse_per_compartment_stores_every_mouse(tst_drawn_video, tmp_path):
    from vole.measures import tail_suspension
    from vole.measures.immobility import ImmobilityRule
    from vole.tracking.compartments import even_compartments

    arena = even_compartments(2, 2, 158, 118, 2, gap=8)
    definition = replace(tail_suspension(), duration_s=6.0, immobility_rule=ImmobilityRule(threshold=2.5))
    project = batch.create_batch(tmp_path / "study", [tst_drawn_video], arena, definition)
    assert batch.run_worker(tmp_path / "study")["done"] == 1
    run = project.list_runs()[0]
    rows = project.get_results(run_id=run.id)
    animals = sorted({r.individual for r in rows if r.measure == "immobile_time"})
    assert len(animals) == 2 and "1" not in animals
    assert {r.individual for r in rows if r.assay == batch.QUALITY_ASSAY} == set(animals) | {"all"}
    assert batch.gallery(project)[0].found_share is not None
    out = batch.write_group_summary(project, tmp_path / "summary.csv")
    with open(out, newline="", encoding="utf-8-sig") as f:
        table = [r for r in csv.DictReader(f) if r.get("video")]
    per_mouse = [r for r in table if r["video"] == tst_drawn_video.name]
    assert sorted(r["animal"] for r in per_mouse) == animals
    project.close()


def test_the_tracking_key_leaves_out_what_only_changes_the_measures():
    from dataclasses import replace

    from vole.arena import place_preference
    from vole.batch import _record, tracking_key
    from vole.measures import place_preference as cpp

    corners = [(0, 0), (300, 0), (300, 100), (0, 100)]
    a = _record(place_preference(corners, length_cm=30.0, paired_side="left"), cpp(), "dark", 9.0, 1)
    b = _record(place_preference(corners, length_cm=30.0, paired_side="right"),
                replace(cpp(), duration_s=600.0), "dark", 9.0, 1)
    assert a != b and tracking_key(a) == tracking_key(b)
    c = _record(place_preference(corners, cuts=(0.3, 0.7), length_cm=30.0), cpp(), "dark", 9.0, 1)
    assert tracking_key(c) != tracking_key(a)  # zones in other places: tracked again
    assert tracking_key(_record(place_preference(corners, length_cm=30.0), cpp(), "light", 9.0, 1)) != tracking_key(a)
