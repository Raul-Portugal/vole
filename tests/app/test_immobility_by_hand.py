"""Scoring a mouse of a compartment test by hand as still or moving: the keys, the software's layer,
the comparison per mouse, the timeline, saving, and export."""

from __future__ import annotations

import csv

import numpy as np
import pytest

from vole.app.arena_fit import CompartmentsFit
from vole.app.saved_session import open_session, save_session
from vole.app.session import Session
from vole.scoring import (
    IMMOBILE,
    MOBILE,
    ManualScore,
    immobility_layer,
    immobility_scheme,
    immobility_timeline,
)
from vole.tracks import IntervalLayer


def test_the_keys_follow_the_tests_word():
    assert [b.key for b in immobility_scheme("immobile").behaviours] == ["I", "M"]
    assert [b.key for b in immobility_scheme("floating").behaviours] == ["F", "M"]
    assert [b.key for b in immobility_scheme("freezing").behaviours] == ["F", "M"]
    assert [b.label for b in immobility_scheme("floating").behaviours] == [IMMOBILE, MOBILE]
    assert immobility_scheme("floating").behaviours[0].words == "Floating"


def test_the_software_layer_covers_the_window_and_skips_frames_without_the_mouse():
    t = np.arange(10) * 0.5  # 0, 0.5 ... 4.5 s
    known = np.ones(10, bool)
    known[6] = False  # 3.0-3.5 s: not found
    still = np.array([0, 0, 1, 1, 1, 1, 1, 1, 0, 0], bool)
    layer = immobility_layer(t, known, still, (0.5, 4.25))
    got = list(zip(layer.start_s.tolist(), layer.stop_s.tolist(), layer.label, strict=True))
    assert got == [(0.5, 1.0, MOBILE), (1.0, 3.0, IMMOBILE), (3.5, 4.0, IMMOBILE), (4.0, 4.25, MOBILE)]


def test_the_timeline_says_where_hand_and_software_differ():
    t = np.arange(8) * 1.0
    still = np.array([0, 0, 1, 1, 1, 1, 0, 0], bool)
    score = ManualScore(immobility_scheme())
    score.press(MOBILE, 0.0)
    score.press(IMMOBILE, 3.0)  # one second later than the software
    score.press(MOBILE, 6.0)
    manual = score.to_layer(8.0)
    tl = immobility_timeline(t, np.arange(8), np.ones(8, bool), still, (0.0, 8.0), manual)
    assert tl.software.tolist() == [MOBILE, MOBILE, IMMOBILE, IMMOBILE, IMMOBILE, IMMOBILE, MOBILE, MOBILE]
    assert tl.differs().tolist() == [False, False, True, False, False, False, False, False]
    assert tl.differences() == [{"start_s": 2.0, "stop_s": 3.0, "frame": 2, "software": IMMOBILE, "hand": MOBILE}]


@pytest.fixture(scope="module")
def scored(tst_drawn_video, tmp_path_factory):
    """The drawn two-mouse video, measured over 6 s windows."""
    from vole.tracking.compartments import track_compartments
    from vole.tracks import save_tracks
    from vole.video import build_index

    out = tmp_path_factory.mktemp("imm_by_hand")
    s = Session()
    s.out_dir = out
    s.add_video(tst_drawn_video)
    s.set_index(str(tst_drawn_video), build_index(tst_drawn_video))
    s.set_assay_choice("tail_suspension")
    s.fit = CompartmentsFit(left=2, top=2, right=158, bottom=118, n=2, gap_px=8)
    s.duration_min = 0.1
    key = str(tst_drawn_video)
    tracks = track_compartments(tst_drawn_video, s.arena())
    s.set_tracks(key, tracks)
    s.results[key].paths = {"tracks": str(save_tracks(tracks, out / "tracks.h5"))}
    return s, key, out


def _as_software(s: Session, key: str, animal: int) -> IntervalLayer:
    """A hand scoring that says exactly what the software says, over the mouse's window."""
    r = s.results[key]
    imm = s.immobility_of(key, animal)
    window = r.analysis.results_by_animal[animal][1].window_s
    layer = immobility_layer(r.analysis.tracks.time_s, imm.known, imm.immobile, window)
    return IntervalLayer(name="manual", source="manual:", start_s=layer.start_s, stop_s=layer.stop_s,
                         label=list(layer.label), individual=list(layer.individual))


def test_a_mouse_scored_like_the_software_agrees_and_is_saved_and_exported(qapp, scored, tmp_path):
    from vole.app.page_results import export_all

    s, key, _ = scored
    s.set_mouse_score(key, 1, _as_software(s, key, 1))
    r = s.results[key]
    assert set(r.mouse_comparisons) == {1}
    c = r.mouse_comparisons[1]
    assert c["agreement_share"] == pytest.approx(1.0)
    assert c["labels"][IMMOBILE]["difference_s"] == pytest.approx(0.0, abs=1e-9)
    assert s.mouse_score_agreement() is not None
    tl = s.immobility_timeline(key, 1)
    assert tl is not None and tl.hand is not None and not tl.differs().any()
    assert s.immobility_timeline(key, 0).hand is None  # the other mouse is not scored

    t = Session()
    open_session(t, save_session(s))
    assert set(t.results[key].mouse_scores) == {1}
    assert t.results[key].mouse_comparisons[1]["agreement_share"] == pytest.approx(1.0)

    written = export_all(s, tmp_path / "export")
    names = {p.name for p in written}
    stem = s.videos[0].path.stem
    assert f"{stem}_M02_scored_by_hand.csv" in names and f"{stem}_M02_scored_by_hand.json" in names
    with open(tmp_path / "export" / "scored_by_hand_measures.csv", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    still = next(row for row in rows if row["zone"] == IMMOBILE)
    assert still["video"].endswith("M02") and float(still["hand_s"]) == pytest.approx(float(still["software_s"]))
    s.set_mouse_score(key, 1, None)
    assert not s.results[key].mouse_comparisons and s.mouse_score_agreement() is None


def test_a_new_threshold_compares_again(qapp, scored):
    s, key, _ = scored
    s.set_mouse_score(key, 0, _as_software(s, key, 0))
    assert s.results[key].mouse_comparisons[0]["agreement_share"] == pytest.approx(1.0)
    rule = s.immobility_rule
    s.set_immobility(threshold=0.0)  # nothing is still now: the person's still seconds now disagree
    c = s.results[key].mouse_comparisons[0]
    assert c["labels"][IMMOBILE]["automatic_s"] == 0.0
    assert c["labels"][IMMOBILE]["manual_s"] > 0 and c["agreement_share"] < 1.0
    s.set_immobility(threshold=rule.threshold)
    s.set_mouse_score(key, 0, None)
