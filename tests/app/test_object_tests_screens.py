"""Screens of the tests explored with the nose (novel object, object location, three-chamber,
hole-board): the Arena step's drawing, handles and per-video choice, the Results texts, the group
table's choice column and a saved session. Qt runs offscreen."""

from __future__ import annotations

import pytest

from vole.app.arena_fit import default_fit
from vole.app.arena_fit_objects import HoleBoardFit, ObjectBoxFit, ThreeChamberFit

NEW_TESTS = ("novel_object", "object_location", "three_chamber_sociability", "three_chamber_novelty", "hole_board")


@pytest.fixture
def one_video(qapp, tmp_path):  # noqa: ARG001
    from tests.conftest import write_numbered_video
    from vole.app.session import Session
    from vole.video import build_index

    v = tmp_path / "a.mp4"
    write_numbered_video(v, 10)
    s = Session()
    s.out_dir = tmp_path / "results"
    s.add_video(v)
    s.set_index(str(v), build_index(v))
    return s, str(v)


def _arena_page(s):  # noqa: ANN001, ANN202
    from tests.app.conftest import process_until
    from vole.app.page_arena import ArenaPage

    page = ArenaPage(s)
    page.resize(1200, 800)
    page.refresh()
    process_until(lambda: page._key is not None, 10)
    return page


@pytest.mark.parametrize("assay_id", NEW_TESTS)
def test_arena_step_shows_the_controls_of_each_test(one_video, assay_id):
    from vole.app.page_arena import CHOICE_QUESTION, FIT_FILE, INTRO, LENGTH_HINT, SIZE_TITLE

    s, _ = one_video
    s.set_assay_choice(assay_id)
    s.set_fit(default_fit(s.arena_kind, 160, 120))
    page = _arena_page(s)
    kind = s.arena_kind
    assert page.size_title.text() == SIZE_TITLE[kind] and page.length_hint.text() == LENGTH_HINT[kind]
    assert page.intro.text() == (s.assay.arena_words or INTRO[kind]) and FIT_FILE[kind].endswith(".json")
    assert page.choice_box.isHidden() == (kind == "hole_board")
    assert page.holes_box.isHidden() == (kind != "hole_board")
    assert page.centre_box.isHidden() == (kind != "object_box")
    if kind != "hole_board":
        assert page.choice_title.text() == CHOICE_QUESTION[assay_id]
        assert page.choice_none.isChecked()
    assert not page.next_button.isEnabled()  # no real size yet
    page.arm_cm.setValue(40.0)
    assert getattr(s.fit, {"three_chamber": "length_cm"}.get(kind, "side_cm")) == 40.0
    assert page.next_button.isEnabled() and "pixels per cm" in page.scale_label.text()
    page.shutdown()


@pytest.mark.parametrize(("assay_id", "button", "value", "tag"), [
    ("novel_object", "choice_b", "object_2", {"object_2": "novel"}),
    ("object_location", "choice_a", "object_1", {"object_1": "moved"}),
    ("three_chamber_sociability", "choice_b", "right", {"cup_right": "stranger"}),
    ("three_chamber_novelty", "choice_a", "left", {"cup_left": "new mouse"}),
])
def test_the_per_video_choice_is_said_on_the_arena_step(one_video, assay_id, button, value, tag):
    s, key = one_video
    s.set_assay_choice(assay_id)
    s.set_fit(default_fit(s.arena_kind, 160, 120))
    page = _arena_page(s)
    assert page.choice_words.text() == "Not given yet." and page.editor.tags == {}
    words = ("Object 1", "Object 2") if s.arena_kind == "object_box" else ("Left", "Right")
    assert (page.choice_a.text(), page.choice_b.text()) == words
    getattr(page, button).click()
    assert s.video(key).paired_side == value
    assert page.choice_words.text() == "Given for this video."
    assert page.editor.tags == tag
    page.choice_none.click()
    assert s.video(key).paired_side == "" and page.editor.tags == {}
    page.shutdown()


def test_hole_board_holes_and_size(one_video):
    s, _ = one_video
    s.set_assay_choice("hole_board")
    s.set_fit(HoleBoardFit.default_for(160, 120))
    page = _arena_page(s)
    page.holes.setValue(5)
    assert s.fit.holes == 5 and len(s.arena().layers["holes"]) == 25
    page.hole_size.setValue(10.0)
    assert s.fit.hole_diameter_frac == pytest.approx(0.10)
    page.holes.setValue(8)  # 10% no longer fits 8 holes a side: the size is capped
    assert s.fit.hole_diameter_frac <= 0.9 / 8 + 1e-9
    assert page.hole_size.maximum() == pytest.approx(round(90 / 8, 1))
    page.arm_cm.setValue(40.0)
    assert "64 holes" in page.hole_words.text() and "cm across" in page.hole_words.text()
    page.shutdown()


def _editor(fit):  # noqa: ANN001, ANN202
    from PySide6.QtGui import QImage

    from vole.app.widgets import ArenaEditor

    ed = ArenaEditor()
    ed.resize(640, 480)
    image = QImage(640, 480, QImage.Format.Format_RGB888)
    image.fill(0x808080)
    ed.set_image(image)
    ed.set_fit(fit)
    return ed


@pytest.mark.parametrize("fit", [ObjectBoxFit.default_for(640, 480), ThreeChamberFit.default_for(640, 480),
                                 HoleBoardFit.default_for(640, 480)], ids=lambda f: f.kind)
def test_editor_draws_each_fit_and_every_handle_can_be_dragged(qapp, fit):  # noqa: ARG001
    ed = _editor(fit)
    ed.set_tags({"object_2": "novel", "cup_right": "stranger"})
    assert not ed.grab().isNull()  # draws without error
    for name in fit.handle_names:
        if name == "centre":
            continue
        x, y = fit.handles()[name]
        assert ed.handle_at(ed.to_widget(x, y)) == name
        before = fit.to_dict()
        assert ed.press(ed.to_widget(x, y))
        ed.move(ed.to_widget(x - 6, y - 4))
        ed.release()
        assert fit.to_dict() != before, name


def test_editor_drags_an_object_and_its_size(qapp):  # noqa: ARG001
    fit = ObjectBoxFit.default_for(640, 480)
    ed = _editor(fit)
    x, y, r = fit.objects[0]
    ed.press(ed.to_widget(x + r, y))  # the square handle on the object's right edge
    ed.move(ed.to_widget(x + r + 10, y))
    ed.release()
    assert fit.objects[0][2] == pytest.approx(r + 10)
    ed.press(ed.to_widget(x, y))
    ed.move(ed.to_widget(x + 20, y + 5))
    ed.release()
    assert fit.objects[0][:2] == pytest.approx((x + 20, y + 5))


def test_legends_and_layer_colours():
    from vole.app import theme

    for kind in ("object_box", "three_chamber", "hole_board"):
        assert len(theme.LEGENDS[kind]) >= 3
    for layer in ("objects", "cups", "holes"):
        assert layer in theme.LAYER_COLOURS


def test_results_texts():
    from vole.app.assays import ASSAYS
    from vole.app.page_results import (
        PATH_WORDS,
        RULE_HEADERS,
        choice_missing,
        has_rule_table,
        nose_from_model,
        rule_spec,
        scale_source,
    )
    from vole.measures.definitions import BUILT_IN

    assert "on the Arena step" in choice_missing("novel_object") and "novel" in choice_missing("novel_object")
    assert "moved" in choice_missing("object_location")
    assert "stranger" in choice_missing("three_chamber_sociability")
    assert "new" in choice_missing("three_chamber_novelty")
    assert not has_rule_table("object_box") and not has_rule_table("hole_board")
    assert has_rule_table("three_chamber") and len(RULE_HEADERS["three_chamber"]) == 4
    for tid in ("three_chamber_sociability", "three_chamber_novelty"):
        ids, _, units = rule_spec("three_chamber", BUILT_IN[tid]())
        assert set(ids) <= {m.id for m in BUILT_IN[tid]().measures} and len(units) == 3
    for tid in NEW_TESTS:
        assert PATH_WORDS[ASSAYS[tid].kind]
    fit = ThreeChamberFit.default_for(640, 480)
    fit.length_cm = 60.0
    assert scale_source(fit) == "from a 60 cm long box"

    class T:
        attrs = {"tracker": "import:dlc"}

    assert nose_from_model(T()) and not nose_from_model(type("U", (), {"attrs": {}})())


@pytest.mark.parametrize("assay_id", NEW_TESTS)
def test_hand_scoring_keys_are_the_zone_groups(qapp, assay_id):  # noqa: ARG001
    from vole.app.session import Session

    s = Session()
    s.set_assay_choice(assay_id)
    labels = {b.label for b in s.scoring_scheme().behaviours}
    assert labels == set(s.zone_words()) == set(default_fit(s.arena_kind, 640, 480).to_arena().groups)


@pytest.mark.parametrize(("assay_id", "value", "column", "words"), [
    ("novel_object", "object_2", "Novel object", "object 2"),
    ("object_location", "object_1", "Moved object", "object 1"),
    ("three_chamber_sociability", "left", "Stranger side", "left"),
])
def test_group_table_has_a_column_for_the_choice(one_video, tmp_path, assay_id, value, column, words):
    s, key = one_video
    s.set_assay_choice(assay_id)
    s.set_fit(default_fit(s.arena_kind, 160, 120))
    s.set_paired_side(key, value)
    rows, _, _ = s.group_rows()
    assert rows[0]["paired_side"] == words
    text = s.write_group_table(tmp_path / "group.csv").read_text(encoding="utf-8")
    assert column in text and words in text


@pytest.mark.parametrize(("assay_id", "value"), [("novel_object", "object_2"), ("three_chamber_novelty", "right"),
                                                 ("hole_board", "")])
def test_a_saved_session_keeps_the_fit_and_the_choice(one_video, assay_id, value):
    from vole.app.saved_session import open_session, save_session
    from vole.app.session import Session

    s, key = one_video
    s.set_assay_choice(assay_id)
    fit = default_fit(s.arena_kind, 160, 120)
    if isinstance(fit, ObjectBoxFit):
        fit.drag("object_1", 40, 30)
        fit.side_cm = 40.0
    elif isinstance(fit, ThreeChamberFit):
        fit.drag("cup_size", *fit.handles()["cup_size"][:1], fit.handles()["cup_size"][1] + 5)
        fit.length_cm = 60.0
    else:
        fit.holes, fit.side_cm = 6, 40.0
    s.set_fit(fit)
    if value:
        s.set_paired_side(key, value)
    path = save_session(s)
    t = Session()
    assert open_session(t, path) == []
    assert t.assay_id == assay_id and t.fit.to_dict() == s.fit.to_dict()
    assert t.video(key).paired_side == value
    if value:
        assert t.arena(key).roles == s.arena(key).roles
