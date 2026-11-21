"""The Results step: agreement with scoring by hand, why the software lags, the files written."""

from __future__ import annotations

import json
import math

import pytest

from vole.app.page_results import (
    AGREEMENT_FILE,
    DASH,
    ResultsPage,
    agreement_rows,
    entry_lag_sentence,
    export_all,
    json_safe,
    track_comparison_words,
)
from vole.app.session import Session
from vole.scoring import ManualScore, agreement_across, plus_maze_scheme
from vole.tracks import load_tracks


@pytest.fixture
def session(qapp, synth_maze, synth_tracks):
    from vole.app.arena_fit import PlusMazeFit
    from vole.video import build_index

    synth, fit, animal_cm = synth_maze
    _, paths = synth_tracks
    s = Session()
    s.animal_length_cm = animal_cm
    s.add_video(synth.video_path)
    key = str(synth.video_path)
    s.set_index(key, build_index(synth.video_path))
    s.set_fit(PlusMazeFit(**fit.__dict__))
    s.duration_min = 0.05
    s.set_tracks(key, load_tracks(paths["tracks"]))
    return s, key


def comparison(open_s, closed_s, centre_s, open_n=2, closed_n=3, centre_n=5, soft=(1.0, 2.0, 0.5)):
    labels = {}
    for lab, man, n, d in (("open", open_s, open_n, soft[0]), ("closed", closed_s, closed_n, soft[1]),
                           ("centre", centre_s, centre_n, soft[2])):
        labels[lab] = {"manual_s": man, "automatic_s": man + d, "manual_events": n,
                       "automatic_events": n + (1 if lab == "open" else 0)}
    return {"labels": labels, "window_s": [0.0, 300.0], "agreement_share": 0.9, "kappa": 0.8}


def three_comparisons():
    return [comparison(50.0, 150.0, 100.0), comparison(70.0, 120.0, 110.0, open_n=4),
            comparison(30.0, 190.0, 80.0, open_n=1)]


def test_the_lag_sentence_names_the_rule_in_force_for_both_rules():
    for rule in ("the body centre is at least 2 cm into the arm", "at least 80% of the body is in the arm"):
        text = entry_lag_sentence(rule)
        assert f"only once {rule}," in text
        assert "later" in text and text.endswith(".")


def test_the_table_matches_agreement_across_and_never_shows_nan():
    agreement = agreement_across(three_comparisons())
    rows = agreement_rows(agreement)
    assert len(rows) == 6  # three zones, time and entries
    assert rows[0][0] == "Open arms, time (s)" and rows[1][0] == "Open arms, entries"
    t = agreement["labels"]["open"]["seconds"]
    assert rows[0][1] == "3"
    assert rows[0][2] == "50.0" and rows[0][3] == "51.0"  # means by hand and by software
    assert rows[0][4] == f"{t['icc_a1']:.2f}"
    assert rows[0][5] == f"{t['bias']:+.1f}"
    assert rows[0][6] == f"{t['lower']:+.1f} to {t['upper']:+.1f}"
    # nothing varies: undefined values are dashes, never "nan" or 0
    same = comparison(10.0, 10.0, 10.0, soft=(0.0, 0.0, 0.0))
    flat = agreement_across([same, same, same])
    cells = [c for row in agreement_rows(flat) for c in row]
    assert not any("nan" in c.lower() for c in cells)
    assert any(math.isnan(v["seconds"]["icc_a1"]) for v in flat["labels"].values())
    assert DASH in cells


def test_card_hidden_without_hand_scoring_then_sentence_for_one_video(session):
    s, key = session
    page = ResultsPage(s)
    page.resize(1300, 900)
    page.show()
    page.refresh()
    assert not page.agreement_card.isVisible()
    w0, w1 = s.results[key].analysis.result.window_s
    score = ManualScore(plus_maze_scheme(), scorer="t")
    score.press("closed", w0)
    s.set_manual_score(key, score.to_layer(w1))
    page.refresh()
    assert page.agreement_card.isVisible()
    words = page.agreement_words.text()
    assert "1 video scored by hand" in words and "needs at least 3" in words
    assert not page.agreement_table.isVisible()
    assert "only once the body centre is at least" in page.agreement_lag.text()
    assert "only once the body centre is at least" in page.score_lag.text()
    s.set_manual_score(key, None)
    page.refresh()
    assert not page.agreement_card.isVisible()


def test_card_with_three_videos_fills_the_table(session, monkeypatch):
    s, key = session
    agreement = agreement_across(three_comparisons())
    monkeypatch.setattr(s, "score_agreement", lambda: agreement)
    page = ResultsPage(s)
    page.resize(1300, 900)
    page.show()
    page.refresh()
    t = page.agreement_table
    assert t.isVisible() and t.rowCount() == 6 and t.columnCount() == 7
    shown = [[t.item(r, c).text() for c in range(7)] for r in range(6)]
    assert shown == agreement_rows(agreement)
    assert "Across the 3 videos" in page.agreement_words.text()
    assert "limits of agreement" in page.agreement_explained.text().lower()
    text = " ".join(c for row in shown for c in row) + page.agreement_words.text()
    assert "nan" not in text.lower()
    s.entry_rule = "share"
    page.refresh()
    assert "80% of the body" in page.agreement_lag.text()


def test_track_comparison_sentence_in_centimetres_or_pixels():
    tc = {"n_marks": 10, "n_compared": 9, "n_tracker_missing": 1, "median_px": 4.0, "p95_px": 8.0,
          "max_px": 10.0, "px_per_cm": 4.0}
    text = track_comparison_words(tc)
    assert "1.00 cm" in text and "2.00 cm" in text and "2.50 cm" in text and "9 frames" in text
    assert "found no animal" in text
    no_scale = track_comparison_words({**tc, "px_per_cm": None, "n_tracker_missing": 0})
    assert "4.0 pixels" in no_scale and "cm" not in no_scale
    assert "nothing to compare" in track_comparison_words({**tc, "n_compared": 0})
    assert "nan" not in track_comparison_words({**tc, "p95_px": float("nan")}).lower()


def test_results_page_shows_the_track_comparison_line(session, synth_maze):
    from vole.corrections import manual_tracks

    s, key = session
    synth, _, _ = synth_maze
    r = s.results[key]
    truth = synth.truth.point("body_centre")
    clicks = {int(synth.truth.frame[i]): (float(truth[i, 0]), float(truth[i, 1])) for i in range(0, 150, 15)}
    page = ResultsPage(s)
    page.show()
    page.refresh()
    assert not page.track_line.isVisible()
    s.set_manual_tracks(key, manual_tracks(r.tracks.time_s, clicks, frame=r.tracks.frame, scorer="t"))
    page.refresh()
    assert page.track_line.isVisible() and " cm" in page.track_line.text()


def test_json_safe_writes_nan_as_null():
    out = json_safe({"a": float("nan"), "b": [1.0, float("inf")], "c": {"d": 2}})
    assert out == {"a": None, "b": [1.0, None], "c": {"d": 2}}
    json.dumps(out, allow_nan=False)


def _no_constants(c):
    raise ValueError(f"not strict JSON: {c}")


def test_export_writes_the_agreement_file_only_when_scored(session, tmp_path):
    s, key = session
    assert AGREEMENT_FILE == "hand_scoring_agreement.json"
    assert AGREEMENT_FILE not in [p.name for p in export_all(s, tmp_path / "a")]
    w0, w1 = s.results[key].analysis.result.window_s
    score = ManualScore(plus_maze_scheme(), scorer="t")
    score.press("closed", w0)
    s.set_manual_score(key, score.to_layer(w1))
    paths = export_all(s, tmp_path / "b")
    target = tmp_path / "b" / AGREEMENT_FILE
    assert target in paths
    data = json.loads(target.read_text(encoding="utf-8"), parse_constant=_no_constants)
    assert data["n_videos"] == 1 and "closed" in data["labels"]
    assert data["labels"]["closed"]["seconds"]["manual"] == pytest.approx(
        s.score_agreement()["labels"]["closed"]["seconds"]["manual"])
    per_video = tmp_path / "b" / "videos" / s.video(key).path.stem / f"{s.video(key).path.stem}_scored_by_hand.json"
    json.loads(per_video.read_text(encoding="utf-8"), parse_constant=_no_constants)
