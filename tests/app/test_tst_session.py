"""Tail suspension in the session (no windows): the compartments fit, one result per mouse,
names and groups per mouse, the immobility settings, saving, and a real worker run."""

from __future__ import annotations

import pytest

from vole.app.arena_fit import CompartmentsFit, load_fit
from vole.app.jobs import Job
from vole.app.saved_session import open_session, save_session
from vole.app.session import ARENA, ASSAY, Session

from .conftest import process_until

TST = "tail_suspension"


@pytest.fixture(scope="module")
def tst_video(tst_drawn_video):
    """Two compartments with a mouse in each (the drawn video of ``tests/conftest.py``)."""
    return tst_drawn_video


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
    assert first.window_s[0] == pytest.approx(1.5) and second.window_s[0] == pytest.approx(3.0)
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
    assert s.label_problems(key) == []
    s.set_subject(key, group="a, b, c")  # three groups for two mice: no group, and the table says why
    assert s.animal_groups(key) == ["", ""]
    assert s.label_problems(key) and "3 groups typed for 2 mice" in s.label_problems(key)[0]
    rows, _, _ = s.group_rows()
    assert all(r["group"] == "" and "3 groups typed for 2 mice" in r["status"] for r in rows)
    s.set_subject(key, group="all")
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
