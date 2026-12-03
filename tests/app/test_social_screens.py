"""The social test on the screens (offscreen Qt): the number of animals on the Assay step, the names on
the Videos step, the Check step's note, the Contacts card of the Review step (answering with R and X,
choosing two of three animals), the Validate step's message, the Results in two parts and the export
with one row per animal."""

from __future__ import annotations

import csv

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from vole.app.session import VALIDATE, Session

from .conftest import process_until

SOCIAL = "social_interaction"


def _drawn(tmp_path_factory, n: int, seed: int):
    """A drawn 15 s open field with ``n`` look-alike mice, each seeking the one before, and its tracks."""
    from vole.evaluation.harness import context_for
    from vole.synth import ArenaSpec, MouseSpec, Scenario, render_scenario
    from vole.tracking.classical import multi
    from vole.tracking.classical.multi import track_video_multi

    animals = [MouseSpec(name="a", unstick=True, min_separation_lengths=0.4)]
    animals += [MouseSpec(name=f"m{k}", unstick=True, min_separation_lengths=0.4, follow=k - 1, follow_share=1.0)
                for k in range(1, n)]
    sc = Scenario(name=f"group{n}", duration_s=15.0, seed=seed, arena=ArenaSpec.open_field(), animals=tuple(animals))
    res = render_scenario(sc, tmp_path_factory.mktemp(f"social{n}"))
    # the screens need listed contacts: the classical split, whose contacts these videos were chosen for
    keep, multi.LEARNED_SPLIT = multi.LEARNED_SPLIT, False
    try:
        return res, track_video_multi(res.video_path, context_for(res, n_animals=n))
    finally:
        multi.LEARNED_SPLIT = keep


@pytest.fixture(scope="module")
def pair_video(tmp_path_factory):
    return _drawn(tmp_path_factory, 2, 307)  # two contacts: one decided from movement, one listed


@pytest.fixture(scope="module")
def trio_video(tmp_path_factory):
    return _drawn(tmp_path_factory, 3, 311)  # four contacts, two listed; the last one of all three mice


def _session(video, names: str, tmp_path) -> tuple[Session, str]:
    from vole.app.arena_fit import OpenFieldFit
    from vole.video import build_index

    res, tracks = video
    s = Session()
    s.set_assay_choice(SOCIAL)
    s.set_shared_animals(tracks.n_individuals)
    s.out_dir = tmp_path / "results"
    v = s.add_video(res.video_path)
    s.set_index(v.key, build_index(v.path))
    c = np.array([[120, 40], [520, 40], [520, 440], [120, 440]], float) - 0.5  # the drawn 40 cm floor
    s.set_fit(OpenFieldFit(corners=c, side_cm=40.0))
    s.duration_min = 0.0
    s.set_subject(v.key, animal=names)
    s.set_tracks(v.key, tracks)
    return s, v.key


def _review(s: Session):
    from vole.app.page_review import ReviewPage

    page = ReviewPage(s)
    page.resize(1200, 800)
    page.refresh()
    return page


# ------------------------------------------------------------------------------- assay, videos, check
def test_assay_step_sets_the_animals_in_the_arena(qapp):
    from vole.app.assays import SOCIAL_CHECKED
    from vole.app.page_assay import AssayPage

    s = Session()
    page = AssayPage(s)
    assert not page.social_box.isVisibleTo(page)
    page.assay_buttons[SOCIAL].setChecked(True)
    assert s.is_social and page.social_box.isVisibleTo(page)
    assert not page.rule_box.isVisibleTo(page)  # no zone entries in this test
    assert page.shared_animals.value() == 2 and s.shared_animals == 2
    page.shared_animals.setValue(3)
    assert s.shared_animals == 3 and s.compartment_count() == 3
    assert page.social_checked.text() == SOCIAL_CHECKED
    assert "separated by commas" in page.social_box.findChildren(type(page.social_checked))[1].text()
    page.assay_buttons["open_field"].setChecked(True)
    assert not page.social_box.isVisibleTo(page) and s.shared_animals == 1
    page.assay_buttons[SOCIAL].setChecked(True)
    assert page.shared_animals.value() == 3  # the number chosen before is kept


def test_videos_step_asks_for_names_separated_by_commas(qapp, pair_video, tmp_path):
    from vole.app.page_videos import NOTES, SUBJECT_HINT, VideosPage

    s, key = _session(pair_video, "Rex, Tom", tmp_path)
    page = VideosPage(s)
    page.refresh()
    assert "separated by commas, one per animal" in page.subject_hint.text()
    assert page.table.item(0, NOTES).text().startswith("Frame timing") or "names" not in page.table.item(0, NOTES).text()
    s.set_subject(key, animal="Rex, Tom, Ann")
    page.refresh()
    note = page.table.item(0, NOTES).text()
    assert "3 names typed for 2 animals" in note and "Animal 1, Animal 2" in note
    s.set_assay_choice("open_field")
    page.refresh()
    assert page.subject_hint.text() == SUBJECT_HINT


def test_check_step_says_what_the_preview_shows_of_several_animals(qapp, pair_video, tmp_path):
    from vole.app.page_check import CheckPage

    s, _ = _session(pair_video, "Rex, Tom", tmp_path)
    page = CheckPage(s)
    page.refresh()
    assert page.social_words.isVisibleTo(page)
    words = page.social_words.text()
    assert "outlines every animal" in words and "touching" in words and "all 2 animals" in words
    # a black and a white mouse: the third choice, for several animals only
    assert page.both.isVisibleTo(page)
    page.both.setChecked(True)
    assert s.polarity == "both"
    s.set_assay_choice("open_field")
    page.refresh()
    assert not page.social_words.isVisibleTo(page)
    assert not page.both.isVisibleTo(page) and s.polarity == "dark" and page.dark.isChecked()


# ------------------------------------------------------------------------------- review
def test_contacts_card_lists_the_listed_contacts_and_the_counts(qapp, pair_video, tmp_path):
    s, key = _session(pair_video, "Rex, Tom", tmp_path)
    page = _review(s)
    card = page.contacts
    assert card.isVisibleTo(page) and not hasattr(page, "hand_card")
    assert not page.move_button.isVisibleTo(page)  # the fixes of one animal's position are not offered
    contacts = s.contacts(key)
    listed = [i for i, c in enumerate(contacts) if c["listed"]]
    assert len(contacts) == 2 and len(listed) == 1
    assert card.counts.text() == ("1 contact after which the names may have been exchanged; 1 still to check "
                                  "(2 contacts in all).")
    assert card.list.count() == 1 and "not sure: please check" in card.list.item(0).text()
    assert "Rex and Tom" in card.list.item(0).text()
    card.show_all.setChecked(True)
    assert card.list.count() == 2
    assert any("names kept: clear from their movement" in card.list.item(k).text() for k in range(2))
    card.show_all.setChecked(False)
    # the video opens on the contact to check, just after it, with the contact marked on the timeline
    assert card.selected_index() == listed[0]
    process_until(lambda: page.current == contacts[listed[0]]["frame"] and page.view.image() is not None)
    assert page.timeline.stretch == (contacts[listed[0]]["start_s"], contacts[listed[0]]["stop_s"])
    page.view.grab()  # every animal drawn with its name, without error
    page.shutdown()


def test_keys_r_and_x_answer_and_move_to_the_next(qapp, trio_video, tmp_path):
    s, key = _session(trio_video, "Rex, Tom, Ann", tmp_path)
    page = _review(s)
    card = page.contacts
    contacts = s.contacts(key)
    listed = [i for i, c in enumerate(contacts) if c["listed"]]
    assert len(listed) == 2 and len(contacts[listed[1]]["names"]) == 3
    assert card.selected_index() == listed[0]
    assert not card.pair_box.isVisibleTo(page)  # two animals: nothing to choose
    QTest.keyClick(page, Qt.Key.Key_R)
    assert s.contacts(key)[listed[0]]["answer"] == "right"
    assert s.contacts_to_check(key) == 1
    assert card.selected_index() == listed[1]  # on to the next contact still to check
    # three animals in the contact: say which two carry each other's names
    assert card.pair_box.isVisibleTo(page) and card.pair_words.isVisibleTo(page)
    assert [card.pair_a.itemText(k) for k in range(3)] == ["Rex", "Tom", "Ann"]
    card.pair_a.setCurrentText("Tom")
    card.pair_b.setCurrentText("Tom")
    QTest.keyClick(page, Qt.Key.Key_X)  # the same animal twice: nothing happens
    assert s.contacts(key)[listed[1]]["answer"] == "" and "two different animals" in page.status.text()
    card.pair_b.setCurrentText("Ann")
    QTest.keyClick(card.list, Qt.Key.Key_X)  # the key reaches the page from the list too
    assert s.contacts(key)[listed[1]]["answer"] == "exchanged"
    last = s.results[key].corrections[-1]
    assert last.kind == "exchange_names" and {last.individual, last.other} == {"Tom", "Ann"}
    assert s.contacts_to_check(key) == 0
    assert "Every listed contact" in page.status.text()
    # the answers are corrections: listed on the page, and undone like any other
    assert len(page.correction_rows) == 2 and "exchanged" in page.correction_rows[1][0].text()
    page.undo()
    assert s.contacts(key)[listed[1]]["answer"] == "" and s.contacts_to_check(key) == 1
    assert card.list.count() == 2
    # the buttons do the same as the keys
    card.select(listed[1])
    card.pair_a.setCurrentText("Rex")
    card.pair_b.setCurrentText("Ann")
    card.exchange_button.click()
    last = s.results[key].corrections[-1]
    assert {last.individual, last.other} == {"Rex", "Ann"}
    card.right_button.click()  # a second answer replaces the first
    assert s.contacts(key)[listed[1]]["answer"] == "right" and len(s.results[key].corrections) == 2
    page.shutdown()


# ------------------------------------------------------------------------------- validate
def test_validate_step_is_a_plain_message(qapp, pair_video, tmp_path):
    from vole.app.assays import SOCIAL_VALIDATE
    from vole.app.page_social import SocialValidatePage
    from vole.app.window import MainWindow

    s, key = _session(pair_video, "Rex, Tom", tmp_path)
    win = MainWindow(s)
    page = win.page_for(VALIDATE)
    assert isinstance(page, SocialValidatePage)
    page.refresh()
    assert SOCIAL_VALIDATE in [w.text() for w in page.findChildren(type(page.left_words))]
    assert "1 contact still to check" in page.left_words.text()
    s.set_assay_choice("open_field")
    assert not isinstance(win.page_for(VALIDATE), SocialValidatePage)
    win.close()


# ------------------------------------------------------------------------------- results and export
def test_results_one_column_per_animal_in_two_parts(qapp, pair_video, tmp_path):
    from vole.app.assays import SOCIAL_GROUP_WORDS, SOCIAL_NAMED_WORDS
    from vole.app.page_results import ResultsPage

    s, key = _session(pair_video, "Rex, Tom", tmp_path)
    page = ResultsPage(s)
    page.resize(1200, 900)
    page.show()
    page.refresh()
    t = page.table
    assert [t.horizontalHeaderItem(c).text() for c in range(t.columnCount())] == ["Measure", "Rex", "Tom", "Unit"]
    titles = [t.item(i, 0).text() for i in range(t.rowCount())]
    g, n = titles.index(SOCIAL_GROUP_WORDS), titles.index(SOCIAL_NAMED_WORDS)
    assert g == 0 and n > g + 1 and t.columnSpan(g, 0) == 4
    contact = titles.index("Time in contact (any two animals)")
    assert g < contact < n and t.columnSpan(contact, 1) == 2  # shown once, across both animals
    (_, rex), (_, tom) = s.results[key].analysis.results_by_animal
    assert t.item(contact, 1).text() == f"{rex.values['contact_time']:.1f}"
    dist = titles.index("Distance travelled (this animal)")
    assert dist > n
    assert t.item(dist, 1).text() == f"{rex.values['distance_total']:.1f}"
    assert t.item(dist, 2).text() == f"{tom.values['distance_total']:.1f}"
    assert titles[-1] == "Animal found in the window"
    t.selectRow(dist)
    assert "Distance travelled" in page.explain.text()
    # the contact still to check, above everything else
    assert page.contacts_warning.isVisibleTo(page)
    assert page.contacts_warning.text().startswith("1 contact after which")
    assert "still to be checked" not in page.warning.text()
    assert "1 listed contact" in page.corrections_line.text() and "0 of the 1" in page.corrections_line.text()
    assert not page.rules_card.isVisibleTo(page) and not page.heat_pic.isVisibleTo(page)
    listed = next(i for i, c in enumerate(s.contacts(key)) if c["listed"])
    s.answer_contact(key, listed, "right")
    page.refresh()
    assert not page.contacts_warning.isVisibleTo(page)
    process_until(lambda: key in page._pictures, 60)  # every animal's path, drawn in the background
    page.close()


def test_export_writes_one_row_per_animal(qapp, pair_video, tmp_path):
    from vole.app.page_results import export_all

    s, key = _session(pair_video, "Rex, Tom", tmp_path)
    out = tmp_path / "export"
    written = export_all(s, out)
    names = {p.name for p in written}
    stem = s.video(key).path.stem
    assert f"{stem}_paths.png" in names and f"{stem}_path.png" not in names
    with open(out / "measures_wide.csv", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    video = s.video(key).name
    assert [r[next(iter(r))] for r in rows] == [f"{video} Rex", f"{video} Tom"]
    with open(out / "group_table.csv", encoding="utf-8-sig") as f:
        text = f.read()
    assert "Rex" in text and "Tom" in text
    rows, _, _ = s.group_rows()
    assert [r["animal"] for r in rows] == ["Rex", "Tom"]
    assert rows[0]["contact_time"] == rows[1]["contact_time"]
    with open(out / "videos" / stem / f"{stem}_frames.csv", encoding="utf-8-sig") as f:
        animals = {r["animal"] for r in csv.DictReader(f)}
    assert animals == {"Rex", "Tom"}


def test_three_animals_all_misnamed_need_two_exchanges(qapp, trio_video, tmp_path):
    """A contact of three can end with all three names moved round (the real Aeon clip's huddle): two
    exchanges answer it, both kept; the same pair again takes its exchange back; 'right' replaces both."""
    s, key = _session(trio_video, "A, B, C", tmp_path)
    contacts = s.contacts(key)
    i = next(k for k, c in enumerate(contacts) if len(c["names"]) == 3)
    s.answer_contact(key, i, "exchanged", pair=("A", "B"))
    s.answer_contact(key, i, "exchanged", pair=("B", "C"))
    c = s.contacts(key)[i]
    assert c["answer"] == "exchanged" and len(c["exchanges"]) == 2
    s.answer_contact(key, i, "exchanged", pair=("C", "B"))
    assert s.contacts(key)[i]["exchanges"] == [("A", "B")]
    s.answer_contact(key, i, "right")
    assert s.contacts(key)[i]["answer"] == "right" and s.contacts(key)[i]["exchanges"] == []
    assert len(s.results[key].corrections) == 1
