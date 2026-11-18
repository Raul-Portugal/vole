"""The Validate step's card for exploration scored by hand (offscreen Qt): shown only for the tests
explored with the nose, keys become a layer, the comparison in words, forgetting, the export."""

from __future__ import annotations

import json

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtTest import QTest

from vole.scoring import NOT_EXPLORING
from vole.tracks.model import FrameState, Tracks

from .conftest import process_until


def _session(numbered_video, tmp_path, assay: str = "novel_object"):
    from vole.app.arena_fit_objects import ObjectBoxFit
    from vole.app.session import Session
    from vole.video import build_index

    video = numbered_video[0]
    s = Session()
    s.out_dir = tmp_path
    s.add_video(video)
    idx = build_index(video)
    s.set_index(str(video), idx)
    s.set_assay_choice(assay)
    if assay == "novel_object":
        s.fit = ObjectBoxFit(corners=[(0, 0), (160, 0), (160, 120), (0, 120)],
                             objects=[(40, 60, 10), (120, 60, 10)], side_cm=16.0)
    key = str(video)
    tr = Tracks.empty(idx.time_s, keypoints=["body_centre", "nose", "tail_base"])
    tr.state[:] = FrameState.GOOD
    tr.position[:, 0, 0] = (80, 100)
    tr.position[:, 0, 1] = (80, 90)
    tr.position[:, 0, 2] = (80, 110)
    half = tr.n_frames // 2  # first half: nose 1.5 cm right of object 1, facing it
    tr.position[:half, 0, 0] = (75, 60)
    tr.position[:half, 0, 1] = (65, 60)
    tr.position[:half, 0, 2] = (90, 60)
    s.set_tracks(key, tr)
    return s, key, idx, half


def _page(s):  # noqa: ANN001, ANN202
    from vole.app.page_validate import ValidatePage

    p = ValidatePage(s)
    p.resize(1200, 760)
    p.show()
    p.refresh()
    process_until(lambda: p.view.image() is not None)
    return p


def _score(p, presses: list[tuple[float, Qt.Key]]) -> None:
    def drive() -> None:
        d = p.dialog
        for t, k in presses:
            d.seek_time(t)
            QTest.keyClick(d, k)
        d.seek_time(d.window_s[1])
        d.finish()

    QTimer.singleShot(0, drive)
    p.explore_button.click()


def test_the_card_is_only_for_tests_explored_with_the_nose(qapp, numbered_video, tmp_path) -> None:  # noqa: ARG001
    s, key, _, _ = _session(numbered_video, tmp_path)
    p = _page(s)
    try:
        assert p.explore_box.isVisibleTo(p) and "within 2 cm" in p.explore_intro.text()
        assert "1 for object 1" in p.explore_intro.text() and "X when" in p.explore_intro.text()
        assert not p.explore_words.isVisibleTo(p) and not p.explore_forget_button.isVisibleTo(p)
        assert p.score_button.isVisibleTo(p)  # the zone scoring is still there
    finally:
        p.shutdown()
        p.close()
    from vole.app.page_validate import ValidatePage
    from vole.app.session import Session

    s = Session()
    s.set_assay_choice("open_field")
    p = ValidatePage(s)
    p.resize(1200, 760)
    p.show()
    p.refresh()
    try:
        assert not p.explore_box.isVisibleTo(p) and p.score_button.isVisibleTo(p)
    finally:
        p.shutdown()
        p.close()


def test_keys_become_a_layer_and_the_comparison_is_said(qapp, numbered_video, tmp_path) -> None:  # noqa: ARG001
    s, key, idx, half = _session(numbered_video, tmp_path)
    p = _page(s)
    try:
        mid = float(idx.time_s[half])
        _score(p, [(0.0, Qt.Key.Key_1), (mid, Qt.Key.Key_X)])
        layer = s.results[key].explore_score
        assert layer is not None and list(layer.label) == ["object_1", NOT_EXPLORING]
        text = p.explore_words.text()
        c = s.exploration_comparison(key)
        assert p.explore_words.isVisibleTo(p) and f"{100 * c['agreement_share']:.1f}%" in text
        assert "Object 1: you" in text and "Not exploring: you" in text and "kappa" in text
        assert p.explore_button.text() == "Score again" and p.explore_forget_button.isVisibleTo(p)
        p.explore_forget_button.click()
        assert s.results[key].explore_score is None and not p.explore_words.isVisibleTo(p)
        assert p.explore_button.text() == "Score the exploration by hand"
    finally:
        p.shutdown()
        p.close()


def test_the_export_writes_the_hand_scoring_and_its_comparison(qapp, numbered_video, tmp_path) -> None:  # noqa: ARG001
    from vole.app.page_results import export_all
    from vole.tracks import IntervalLayer

    s, key, idx, half = _session(numbered_video, tmp_path / "in")
    mid, end = float(idx.time_s[half]), float(idx.time_s[-1])
    s.set_explore_score(key, IntervalLayer("explore", "manual:me", np.array([0.0, mid]), np.array([mid, end]),
                                           ["object_1", NOT_EXPLORING], ["", ""]))
    out = tmp_path / "out"
    written = export_all(s, out)
    assert any(w.name.endswith("_exploration_by_hand.csv") for w in written)
    js = next(w for w in written if w.name.endswith("_exploration_by_hand.json"))
    data = json.loads(js.read_text(encoding="utf-8"))
    assert [i["label"] for i in data["intervals"]] == ["object_1", NOT_EXPLORING]
    assert data["compared_with_software"]["agreement_share"] > 0.95
    csv = next(w for w in written if w.name.endswith("_exploration_by_hand.csv"))
    assert "object_1" in csv.read_text(encoding="utf-8-sig")
