"""The learned finder (vole.tracking.finder) and how the tracker uses it: candidates from its map, the box it looks
at, and the choice between it and the brightness difference."""

from __future__ import annotations

import numpy as np
import pytest

from vole.tracking.classical.background import BackgroundModel
from vole.tracking.classical.segment import LEARNED_SCORE, SearchArea, scan_frame
from vole.tracking.classical.tracker import FinderChoice
from vole.tracking.finder import FinderBox, default_model_path


def _setup():
    h, w = 120, 160
    floor = np.zeros((h, w), bool)
    floor[20:100, 20:140] = True
    area = SearchArea.build(floor, (h, w), tolerance_px=4, watch_px=10, thin_width=3)
    bg = BackgroundModel(level=np.full((h, w), 200, np.float32), noise=np.full((h, w), 2, np.float32),
                         polarity="dark", n_samples=50)
    return area, bg


def test_a_mouse_as_bright_as_the_floor_is_found_only_on_the_learned_map():
    area, bg = _setup()
    frame = np.full((120, 160), 200, np.uint8)  # the white mouse on white bedding: no difference at all
    learned = np.zeros((120, 160), np.float32)
    learned[50:62, 60:90] = 0.9
    assert scan_frame(frame, bg, area=area).candidates == []
    scan = scan_frame(frame, bg, area=area, learned=learned)
    assert len(scan.candidates) == 1
    c = scan.candidates[0]
    assert c.core_area == 12 * 30 and c.area == 12 * 30
    assert c.centroid == pytest.approx((74.5, 55.5))
    assert c.strength == pytest.approx(0.9 * LEARNED_SCORE)


def test_learned_map_off_the_floor_is_ignored_and_the_band_still_watches_brightness():
    area, bg = _setup()
    frame = np.full((120, 160), 200, np.uint8)
    frame[0:60, 70:80] = 40  # an arm reaching in from the top edge onto the floor
    learned = np.zeros((120, 160), np.float32)
    learned[0:8, 0:30] = 0.95  # a mouse-like thing on the wall, outside the tolerance zone
    scan = scan_frame(frame, bg, area=area, learned=learned)
    assert scan.candidates == []  # the arm is not on the learned map; the wall thing is off the floor
    assert scan.outside_area > 0  # the arm crossing the watched band is still seen


def test_box_is_the_floor_grown_by_a_length_and_kept_in_the_picture():
    floor = np.zeros((100, 200), bool)
    floor[30:60, 50:120] = True
    b = FinderBox.around(floor, (100, 200), length_px=40)
    assert (b.x0, b.y0, b.x1, b.y1) == (10, 0, 160, 100)
    assert FinderBox.around(None, (100, 200), 40) == FinderBox(0, 0, 200, 100)


def test_choice_reasons():
    assert FinderChoice("learned", 0.4, 0.95, 0.9, 30).as_dict()["why"].startswith("the learned finder found")
    assert "found other things" in FinderChoice("learned", 0.9, 0.95, 0.3, 30, 0.0).as_dict()["why"]
    assert "found the animals" in FinderChoice("brightness", 1.0, 1.0, 0.95, 30).as_dict()["why"]


@pytest.mark.skipif(default_model_path() is None, reason="the learned finder is not installed")
def test_installed_finder_gives_a_map_of_the_picture_size():
    from vole.tracking.finder import Finder

    f = Finder()
    small = np.full((90, 130), 180, np.uint8)
    small[40:52, 50:80] = 30  # a dark mouse-sized blob
    box = FinderBox(10, 5, 120, 85)
    p = f.animal_map(small, box)
    assert p.shape == small.shape and p.dtype == np.float32
    assert p[0, 0] == 0 and p.max() <= 1.0


def test_old_records_find_by_brightness_and_never_narrow_the_band():
    from vole.pipeline import params_from_dict

    p = params_from_dict({"working_body_px": 40.0})
    assert p.finder == "brightness" and p.narrow_band == "off"
    assert params_from_dict({"finder": "learned", "narrow_band": "on"}).narrow_band == "on"


def test_model_identity_is_file_and_checksum(tmp_path):
    from vole.tracking.finder import model_identity

    f = tmp_path / "m.onnx"
    f.write_bytes(b"abc")
    ident = model_identity(f)
    assert ident["file"] == "m.onnx"
    assert ident["sha256"] == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
