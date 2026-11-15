"""Tail suspension in the session (no windows): the compartments fit, one result per mouse,
names and groups per mouse, the immobility settings, saving, and a real worker run."""

from __future__ import annotations

from fractions import Fraction

import av
import numpy as np
import pytest

from vole.app.arena_fit import CompartmentsFit, load_fit
from vole.app.jobs import Job
from vole.app.saved_session import open_session, save_session
from vole.app.session import ARENA, ASSAY, Session

from .conftest import process_until

TST = "tail_suspension"


@pytest.fixture(scope="module")
def tst_video(tmp_path_factory):
    """Two compartments on a cream background: a dark 'mouse' hung in the left one from frame
    10 that struggles (changes shape) for 3 s then hangs still, and one hung in the right one
    from frame 30 that stays still, red tape above both. 10 frames per second, 12 s."""
    folder = tmp_path_factory.mktemp("tst")
    path = folder / "TST_M01-02_test.mp4"
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=Fraction(10))
        stream.width, stream.height = 160, 120
        stream.pix_fmt = "yuv420p"
        stream.codec_context.qmin = stream.codec_context.qmax = 2
        stream.codec_context.max_b_frames = 0
        for k in range(120):
            img = np.full((120, 160, 3), (190, 215, 225), np.uint8)
            img[:, 78:82] = (60, 80, 100)
            if k >= 10:
                img[5:40, 37:41] = (30, 30, 200)
                if k < 40:  # struggling: the body grows and shrinks
                    w = 6 + 5 * (k % 2)
                    img[40:90, 39 - w:39 + w] = (25, 25, 25)
                else:
                    img[40:90, 31:47] = (25, 25, 25)
            if k >= 30:
                img[5:40, 118:122] = (30, 30, 200)
                img[40:90, 112:128] = (25, 25, 25)
            frame = av.VideoFrame.from_ndarray(img, format="bgr24").reformat(format="yuv420p")
            frame.pts = k
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return path


def _session(path, out):
    from vole.video import build_index

    s = Session()
    s.out_dir = out
    s.add_video(path)
    s.set_index(str(path), build_index(path))
    s.set_assay_choice(TST)
    s.fit = CompartmentsFit(left=2, top=2, right=158, bottom=118, n=2, gap_px=8)
    return s, str(path)


def test_choosing_tail_suspension_gives_compartments_and_needs_no_scale(qapp, tst_video, tmp_path):
    s, key = _session(tst_video, tmp_path)
    assert s.has_compartments and s.compartment_count() == 2 and s.duration_min == 6.0
    d = s.definition()
    assert d.id == TST and d.immobility_rule == s.immobility_rule and d.duration_s == 360.0
    s.confirm(ASSAY)
    s.confirm(ARENA)
    assert s.is_complete(ARENA)  # no real length is asked for
    path = s.fit.save(tmp_path / "fit.json")
    assert load_fit(path, "compartments").to_dict() == s.fit.to_dict()
    with pytest.raises(ValueError, match="compartments"):
        load_fit(path, "plus_maze")


def test_one_result_per_mouse_named_from_the_file_or_as_typed(qapp, tst_video, tmp_path):
    from vole.tracking.compartments import track_compartments

    s, key = _session(tst_video, tmp_path)
    assert s.animal_names(key) == ["M01", "M02"]  # from "TST_M01-02_..."
    s.duration_min = 0.1  # 6 s windows
    s.set_tracks(key, track_compartments(tst_video, s.arena()))
    a = s.results[key].analysis
    assert [n for n, _ in a.results_by_animal] == ["M01", "M02"]
    first, second = (r for _, r in a.results_by_animal)
    assert first.window_s[0] == pytest.approx(1.0) and second.window_s[0] == pytest.approx(3.0)
    assert first.values["immobile_latency"] > 1.5  # struggling at first
    assert second.values["immobile_latency"] == pytest.approx(0.0, abs=0.6)  # still from the start
    s.set_subject(key, animal="left, right", group="control, treated")
    s.remeasure(key)
    assert [n for n, _ in s.results[key].analysis.results_by_animal] == ["left", "right"]
    rows, measures, titles = s.group_rows()
    assert [(r["animal"], r["group"]) for r in rows] == [("left", "control"), ("right", "treated")]
    assert "immobile_time" in measures and titles["immobile_time"] == "Time immobile (s)"
    assert rows[0]["immobile_time"] == first.values["immobile_time"]
    s.set_subject(key, group="all")  # one group for both
    assert s.animal_groups(key) == ["all", "all"]
    s.set_subject(key, animal="only one name")  # not one per compartment: back to the file name
    assert s.animal_names(key) == ["M01", "M02"]


def test_changing_the_threshold_measures_again_without_tracking_again(qapp, tst_video, tmp_path):
    from vole.tracking.compartments import track_compartments

    s, key = _session(tst_video, tmp_path)
    s.duration_min = 0.1
    from vole.tracks import save_tracks

    s.set_tracks(key, track_compartments(tst_video, s.arena()))
    tracks = s.results[key].tracks
    s.results[key].paths = {"tracks": str(save_tracks(tracks, tmp_path / "tst_tracks.h5"))}
    before = s.results[key].analysis.results_by_animal[0][1].values["immobile_time"]
    s.set_immobility(threshold=0.0)  # nothing is still enough
    after = s.results[key].analysis.results_by_animal[0][1].values["immobile_time"]
    assert s.results[key].tracks is tracks and after == 0.0 < before
    imm = s.immobility_of(key, 0)
    assert imm is not None and imm.rule.threshold == 0.0
    t = Session()
    open_session(t, save_session(s))
    assert isinstance(t.fit, CompartmentsFit) and t.fit.to_dict() == s.fit.to_dict()
    assert t.immobility_rule == s.immobility_rule
    assert t.results[key].analysis.results_by_animal[0][1].values["immobile_time"] == 0.0


def test_a_worker_analyses_a_tail_suspension_video(qapp, tst_video, tmp_path):
    from vole.app.batch_runner import BatchRunner
    from vole.tracks import load_tracks

    s, key = _session(tst_video, tmp_path)
    runner = BatchRunner(max_workers=1)
    done = {}
    runner.done.connect(lambda k, p: done.__setitem__(k, p))
    runner.start([Job(key=key, video=key, arena=s.arena().to_dict(), definition=s.definition().to_dict(),
                      polarity="dark", animal_length_cm=9.0, out_dir=str(tmp_path / "results"))])
    process_until(lambda: not runner.busy, timeout=120)
    runner.shutdown()
    tracks = load_tracks(done[key]["tracks"])
    assert tracks.n_individuals == 2 and "changed_share" in tracks.signals
    head = (tmp_path / "results").joinpath(done[key]["frames"]).read_text(encoding="utf-8-sig").splitlines()[0]
    assert head.startswith("animal,frame,time_s") and head.endswith("movement_per_s,immobile")
    wide = (tmp_path / "results").joinpath(done[key]["measures_wide"]).read_text(encoding="utf-8-sig").splitlines()
    assert len(wide) == 3  # a row per mouse
