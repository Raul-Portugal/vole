"""The screens of the test builder: the dialog, the Assay step's card, drawing zones on the Arena
step, and the colours of a built test's zones on screen and in the pictures."""

from __future__ import annotations

import numpy as np
import pytest

from vole.app.arena_fit import CustomFit
from vole.measures.builder import BuiltTest


def objects() -> BuiltTest:
    return BuiltTest(name="Object test", zones=["novel", "familiar"], duration_s=None, entry_depth_cm=0.0,
                     measures=[("time_in", {"zones": ("novel",), "id": "novel_time", "label": "Novel time"}),
                               ("time_in", {"zones": ("familiar",), "id": "familiar_time", "label": "Familiar"}),
                               ("formula", {"label": "DI", "id": "di",
                                            "expression": "(novel_time - familiar_time) / (novel_time + familiar_time)"})])


def drawn() -> CustomFit:
    sq = lambda x, w=100: [(x, 0), (x + w, 0), (x + w, 100), (x, 100)]  # noqa: E731
    return CustomFit(floor=sq(0, 300), zone_names=["novel", "familiar"],
                     zones={"novel": sq(0), "familiar": sq(200)}, scale_a=(0, -10), scale_b=(300, -10), scale_cm=30.0)


def test_the_dialog_builds_a_test_from_typed_input(qapp):  # noqa: ARG001
    from vole.app.test_builder import TestBuilderDialog

    d = TestBuilderDialog()
    try:
        assert not d.ok_button.isEnabled() and d.status.text().startswith("Not ready yet")
        d.name_edit.setText("Object recognition")
        assert "zone" in d.status.text() and not d.ok_button.isEnabled()
        assert d.add_zone("Novel object") == "novel_object"
        assert "novel_object" in d.zone_note.text()  # says how the typed name was kept
        assert d.add_zone("Familiar") == "familiar"
        assert d.add_zone("elsewhere") is None and d.add_zone("familiar") is None
        assert "measure" in d.status.text().lower() and not d.ok_button.isEnabled()
        assert not d.add_measure("time_in", [])  # needs a zone: refused, with words
        assert d.measure_note.isVisibleTo(d) and "zone" in d.measure_note.text()
        assert d.add_measure("time_in", ["novel_object"], "Novel time")
        assert d.add_measure("time_in", ["familiar"], "Familiar time")
        assert d.add_measure("latency", ["novel_object"], capped=True)
        assert d.add_measure("distance_total")
        assert d.measure_id(0) == "novel_time"
        assert d.measure_tree.topLevelItem(0).text(3) == "novel_time"  # the name a formula uses, on screen
        assert "novel_time" in d.formula_hint.text()
        assert d.ok_button.isEnabled() and d.status.text().startswith("Ready")
        # a formula over an unknown name keeps OK off and says why
        assert d.add_formula("Bad", "novel_time - nothing")
        assert not d.ok_button.isEnabled() and "Bad" in d.status.text()
        d.remove_measure(len(d.measures) - 1)
        assert d.ok_button.isEnabled()
        assert d.add_formula("Discrimination index", "(novel_time - familiar_time) / (novel_time + familiar_time)")
        d.move_measure(len(d.measures) - 1, -1)
        assert d.measures[-1][0] == "distance_total"
        d.whole_video.setChecked(True)
        d.depth.setValue(0.0)
        test = d.result_test()
        assert test.duration_s is None and test.entry_depth_cm == 0.0 and test.zones == ["novel_object", "familiar"]
        definition = test.definition()
        ids = [m.id for m in definition.measures]
        assert "discrimination_index" in ids and ids.index("discrimination_index") < ids.index(d.measure_id(len(d.measures) - 1))
        latency = next(m for m in definition.measures if m.kind == "latency")
        assert latency.options  # counted as the full window
        # renaming a zone carries into the measures and the formulas that use them
        d.add_measure("time_in", ["familiar"])  # default name: Time in zones: familiar
        old = d.measure_id(len(d.measures) - 1)
        d.add_formula("Twice", f"2 * {old}")
        assert d.rename_zone("familiar", "Old object") == "old_object"
        assert d.measures[1][1]["zones"] == ("old_object",)
        assert d.measure_id(len(d.measures) - 2) in d.measures[-1][1]["expression"]
        assert d.ok_button.isEnabled(), d.status.text()
        # removing a zone takes the measures only about it
        n = len(d.measures)
        d.remove_zone("old_object")
        assert len(d.measures) < n and "Familiar time" in d.zone_note.text()
    finally:
        d.close()


def test_open_and_save_through_the_dialog(qapp, tmp_path):  # noqa: ARG001
    from vole.app.test_builder import TestBuilderDialog
    from vole.measures.builder import load_test

    d = TestBuilderDialog(objects())
    try:
        assert d.ok_button.isEnabled()
        assert d.default_file_name() == "object_test.vole-assay.json"
        path = d.save_file(tmp_path / d.default_file_name())
        assert path is not None and load_test(path).to_dict() == objects().to_dict()
        e = TestBuilderDialog()
        assert e.open_file(path)
        assert e.result_test().to_dict() == objects().to_dict() and e.whole_video.isChecked()
        bad = tmp_path / "bad.json"
        bad.write_text("{}", encoding="utf-8")
        assert not e.open_file(bad) and "Not opened" in e.status.text()
        e.close()
    finally:
        d.close()


def test_the_assay_step_shows_the_built_test(qapp, tmp_path):  # noqa: ARG001
    from vole.app.page_assay import AssayPage
    from vole.app.session import Session
    from vole.measures.builder import save_test

    s = Session()
    page = AssayPage(s)
    try:
        assert page.custom_card.isHidden()
        page.assay_buttons["custom"].click()
        assert s.assay_id == "custom" and not page.custom_card.isHidden()
        assert "No test built yet" in page.custom_summary.text()
        assert not page.next_button.isEnabled()  # cannot go on without a test
        assert page.use_test(objects())
        text = page.custom_summary.text()
        assert "Object test" in text and "novel" in text and "Novel time" in text and "DI" in text
        assert page.build_button.text() == "Change this test…" and page.next_button.isEnabled()
        assert "Novel time" in page.measures_label.text()
        other = BuiltTest(name="Two zones", zones=["a", "b"], measures=[("time_in", {"zones": ("b",)})])
        assert page.open_test_path(save_test(tmp_path / "t.vole-assay.json", other))
        assert s.custom_test.name == "Two zones" and "Two zones" in page.custom_summary.text()
        assert not page.use_test(BuiltTest(name="", zones=["a"], measures=[]))
        assert page.custom_error.isVisibleTo(page) and s.custom_test.name == "Two zones"
        page.assay_buttons["open_field"].click()
        assert page.custom_card.isHidden() and page.next_button.isEnabled()
    finally:
        page.close()


def _editor(fit):  # noqa: ANN001, ANN202
    from PySide6.QtGui import QImage

    from vole.app.widgets import ArenaEditor

    editor = ArenaEditor()
    editor.resize(640, 360)
    img = QImage(640, 360, QImage.Format.Format_RGB32)
    img.fill(0)
    editor.set_image(img)
    editor.set_fit(fit)
    return editor


def test_the_editor_adds_a_corner_on_a_click_and_moves_one_on_a_drag(qapp):  # noqa: ARG001
    from PySide6.QtCore import QPointF

    fit = CustomFit(floor=[(20, 20), (620, 20), (620, 340), (20, 340)], zone_names=["novel", "familiar"],
                    zones={"novel": [(100, 100), (200, 100), (200, 200), (100, 200)]},
                    scale_a=(20, 10), scale_b=(620, 10), selected="familiar")
    editor = _editor(fit)
    changes = []
    editor.fit_changed.connect(lambda: changes.append(1))
    # inside a drawn zone, away from every handle: a corner of the selected zone, not a move
    inside = editor.to_widget(150, 160)
    assert editor.handle_at(inside) is None
    assert editor.press(inside)
    editor.release()
    assert fit.zones["familiar"] == [pytest.approx((150, 160))] and changes
    assert fit.zones["novel"][0] == (100, 100) and fit.floor[0] == (20, 20)
    # a drag on a corner moves that corner only
    start = editor.to_widget(200, 100)
    assert editor.handle_at(start) == "novel:1"
    assert editor.press(start)
    editor.move(QPointF(start.x() + 10, start.y() + 5))
    editor.release()
    assert fit.zones["novel"][1] == pytest.approx((210, 105))
    assert fit.zones["novel"][0] == (100, 100) and len(fit.zones["familiar"]) == 1
    # the cross moves everything
    cx, cy = fit.handles()["centre"]
    c = editor.to_widget(cx, cy)
    assert editor.handle_at(c) == "centre"
    editor.press(c)
    editor.move(QPointF(c.x() + 4, c.y()))
    editor.release()
    assert fit.zones["novel"][0] == pytest.approx((104, 100)) and fit.floor[0] == pytest.approx((24, 20))
    editor.grab()  # draws without error: a zone with one corner, a full zone, the floor, the scale line
    fit.scale_cm = 60.0
    fit.zones["familiar"].append((300, 300))
    editor.grab()


def test_the_arena_step_lists_what_is_still_to_draw(qapp):  # noqa: ARG001
    from vole.app.page_arena import ArenaPage
    from vole.app.session import Session

    s = Session()
    s.set_custom_test(objects())
    fit = drawn()
    fit.zones["familiar"] = [(200, 0), (300, 0)]
    fit.scale_cm = None
    s.set_fit(fit)
    page = ArenaPage(s)
    try:
        page._show_kind()
        page._show_fit()
        assert not page.drawn_box.isHidden() and page.cpp_box.isHidden()
        rows = [page.drawn_list.item(i).text() for i in range(page.drawn_list.count())]
        assert len(rows) == 3 and rows[0].startswith("✓") and "Whole floor" in rows[0]
        assert rows[1].startswith("✓") and "novel" in rows[1]
        assert "familiar" in rows[2] and "2 corners" in rows[2] and not rows[2].startswith("✓")
        assert "Still to draw: familiar" in page.status.text() and not page.next_button.isEnabled()
        page.drawn_list.setCurrentRow(2)
        assert fit.selected == "familiar"
        page.drawn_list.setCurrentRow(0)
        assert fit.selected == "elsewhere"
        page.drawn_list.setCurrentRow(2)
        fit.click(300, 100)
        page._fit_dragged()
        assert page.drawn_list.item(2).text().startswith("✓")
        assert "real length of the scale line" in page.status.text() and not page.next_button.isEnabled()
        page.arm_cm.setValue(30.0)
        assert fit.scale_cm == 30.0 and fit.px_per_cm == pytest.approx(10.0)
        assert page.next_button.isEnabled() and "10.00 pixels per cm" in page.scale_label.text()
        page.undo_corner()
        assert len(fit.zones["familiar"]) == 2 and not page.next_button.isEnabled()
        page.clear_zone()
        assert fit.zones["familiar"] == [] and "not drawn yet" in page.drawn_list.item(2).text()
    finally:
        page.close()


def test_built_test_zones_get_their_own_colours_on_screen_and_in_pictures(qapp):  # noqa: ARG001
    from vole.app import theme
    from vole.app.widgets import zone_colour, zone_legend
    from vole.plots import draw_zones
    from vole.plots import zone_colour as picture_colour

    arena = drawn().to_arena()
    screen = {z: zone_colour(arena, z) for z in arena.zone_names}
    assert screen["novel"] == "#E69F00" and screen["familiar"] == "#0072B2" and screen["elsewhere"] == "#8A9099"
    assert theme.zone_colours_for(arena) == screen
    for z, hex_colour in screen.items():  # the pictures use the same colours (BGR)
        rgb = tuple(int(hex_colour[i:i + 2], 16) for i in (1, 3, 5))
        assert picture_colour(arena, z) == rgb[::-1], z
    # a zone named like a template's group keeps the built test's colour
    odd = CustomFit(floor=drawn().floor, zone_names=["closed", "open"], zones={"closed": drawn().zones["novel"],
                    "open": drawn().zones["familiar"]}, scale_a=(0, 0), scale_b=(1, 0)).to_arena()
    assert zone_colour(odd, "closed") == "#E69F00" and zone_colour(odd, "open") == "#0072B2"
    many = theme.custom_zone_colours([f"z{i}" for i in range(9)])
    assert many["z7"] == many["z0"] and len(set(list(many.values())[:7])) == 7
    # the zones show over the whole floor in the picture (the floor is drawn first)
    img = draw_zones(np.zeros((120, 320, 3), np.uint8), arena, fill_alpha=0.5, thickness=1)
    b, g, r = img[50, 50]
    assert r > b  # orange inside the novel zone, not the grey of the floor
    legend = zone_legend("custom", arena.zone_names)
    from PySide6.QtWidgets import QLabel

    texts = [w.text() for w in legend.findChildren(QLabel)]
    assert {"novel", "familiar", "Elsewhere on the floor"} <= set(texts)


def test_the_zone_strips_use_the_built_test_colours(qapp):  # noqa: ARG001
    from types import SimpleNamespace

    from vole.app import theme
    from vole.app.widgets import ZoneLanes

    arena = drawn().to_arena()
    timeline = SimpleNamespace(time_s=np.arange(4) / 10.0, window_s=(0.0, 0.4), software=["closed", "closed", "open",
                               "elsewhere"], found=[1, 1, 1, 1], hand=None, scored_s=None)
    lanes = ZoneLanes()
    lanes.set_timeline(timeline, colours=theme.custom_zone_colours(["closed", "open"]))
    colours = [c for _a, _b, c in lanes.lanes[0][1]]
    assert colours == ["#e69f00", "#0072b2", "#8a9099"]
    assert theme.zone_colours_for(arena)["familiar"] == "#0072B2"
