"""Freezing in the session (no windows): a compartment test with its own threshold (checked on two videos), its own
words, and a measure for each minute of the window the user sets."""

from __future__ import annotations

from vole.app.assays import ASSAYS, FREEZING_CHECKED, checked_words
from vole.app.session import Session
from vole.measures import BUILT_IN
from vole.measures.definitions import FREEZING_THRESHOLD


def test_freezing_is_offered_with_compartments_and_says_how_its_threshold_was_checked():
    a = ASSAYS["freezing"]
    assert a.kind == "compartments" and a.still == "freezing" and a.placed == "put in the chamber"
    assert checked_words(a) == FREEZING_CHECKED and "two fear-conditioning videos" in FREEZING_CHECKED
    assert "provisional" not in FREEZING_CHECKED and "0.9" in FREEZING_CHECKED
    assert "two videos" in a.defaults_words and "Validate" in a.defaults_words


def test_the_minutes_follow_the_length_of_the_window(qapp):
    s = Session()
    s.set_assay_choice("freezing")
    assert s.has_compartments and s.immobility_rule.threshold == FREEZING_THRESHOLD
    assert s.immobility_rule.signal == "changed_share_lagged"
    s.set_immobility(1.2)
    assert s.immobility_rule.signal == "changed_share_lagged"  # a new threshold keeps the signal
    assert s.definition().duration_s == BUILT_IN["freezing"]().duration_s == 300.0
    s.set_assay(8.0, s.entry_rule, s.entry_depth_cm)
    ids = [m.id for m in s.definition().measures]
    assert "freezing_pct_min_8" in ids and "freezing_pct_min_9" not in ids


def test_methods_text_says_freezing_and_how_the_threshold_was_checked(tst_drawn_video):
    from vole.methods import methods_text
    from vole.pipeline import analyse_video
    from vole.tracking.compartments import even_compartments

    a = analyse_video(tst_drawn_video, even_compartments(2, 2, 77, 118, 1), BUILT_IN["freezing"]())
    text = methods_text(a.record)
    assert "conditioning chambers" in text and "put in the chamber" in text and "provisional" not in text
    assert "0.2 s apart" in text and "Gabriel et al. 2022" in text and "not checked against scoring by hand in this study" in text
    assert "each minute" in text and "hung" not in text and "last 4 minutes" not in text


def test_the_whole_video_gives_thirty_minute_bins_and_no_window(qapp):
    s = Session()
    s.set_assay_choice("freezing")
    s.set_assay(0.0, s.entry_rule, s.entry_depth_cm)
    d = s.definition()
    ids = [m.id for m in d.measures]
    assert d.duration_s is None and "freezing_pct_min_30" in ids and "freezing_pct_min_31" not in ids
