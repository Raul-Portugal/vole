"""Forced swim in the session (no windows): it uses the compartment pages of tail suspension, but its own
immobility threshold and its own words."""

from __future__ import annotations

from vole.app.assays import ASSAYS, FST_CHECKED, TST_CHECKED, checked_words
from vole.app.page_check import summary_words
from vole.app.saved_session import open_session, save_session
from vole.app.session import Session
from vole.measures import BUILT_IN, ImmobilityRule
from vole.measures.definitions import FST_THRESHOLD


def test_forced_swim_is_offered_with_compartments():
    a = ASSAYS["forced_swim"]
    assert a.kind == "compartments" and a.title == "Forced swim"
    assert a.placed == "put in the water" and a.still == "floating" and a.arena_words
    assert ASSAYS["tail_suspension"].placed == "hung"
    assert checked_words(a) == FST_CHECKED and checked_words(ASSAYS["tail_suspension"]) == TST_CHECKED


def test_each_test_brings_its_own_threshold(qapp):
    s = Session()
    s.set_assay_choice("forced_swim")
    assert s.has_compartments and s.immobility_rule.threshold == FST_THRESHOLD == 0.225
    d = s.definition()
    assert d.id == "forced_swim" and d.immobility_rule == ImmobilityRule(signal="flow_residual", threshold=0.225)
    assert d.duration_s == 360.0 and d.version == 3
    s.set_assay_choice("tail_suspension")  # never inherits forced swim's threshold, nor the other way round
    assert s.immobility_rule == BUILT_IN["tail_suspension"]().immobility_rule == ImmobilityRule(signal="flow_residual", threshold=0.30)
    s.set_assay_choice("forced_swim")
    assert s.immobility_rule.threshold == 0.225


def test_a_threshold_set_by_hand_is_kept_and_saved(qapp, tmp_path):
    s = Session()
    s.out_dir = tmp_path
    s.set_assay_choice("forced_swim")
    s.set_immobility(2.0)
    assert s.definition().immobility_rule.threshold == 2.0
    path = save_session(s)
    t = Session()
    open_session(t, path)
    assert t.assay_id == "forced_swim" and t.immobility_rule.threshold == 2.0


def test_the_check_speaks_of_the_water(qapp):
    class Frame:
        n_compartments, empty, found = 2, [1], True

    assert "before a mouse is put in the water" in summary_words([Frame()], "put in the water")
    assert "before a mouse is hung" in summary_words([Frame()])


def test_one_compartment_still_gets_its_own_mouse_record_and_methods(tst_drawn_video):
    """A video with one cylinder (one compartment) is measured per mouse like several, so its record
    has the mouse's own window, and the methods text speaks of water, not of hanging."""
    from vole.methods import methods_text
    from vole.pipeline import analyse_video
    from vole.tracking.compartments import even_compartments

    arena = even_compartments(2, 2, 77, 118, 1)  # the left compartment only: one mouse
    a = analyse_video(tst_drawn_video, arena, BUILT_IN["forced_swim"]())
    animals = a.record["animals"]
    assert len(animals) == 1 and animals[0]["quality"]["found_share"] is not None
    assert len(a.results_by_animal) == 1
    text = methods_text(a.record)
    assert "cylinders of water" in text and "put in the water" in text and "93.8%" in text
    assert "hung" not in text and "zone" not in text.lower()
