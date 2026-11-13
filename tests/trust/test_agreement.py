"""Agreement statistics against worked examples from the papers that defined them."""

import math

import numpy as np
import pytest

from vole.agreement import (
    bland_altman,
    cohen_kappa,
    compare_totals,
    event_agreement,
    icc,
    pearson_r,
    position_error,
    time_confusion,
)
from vole.tracks import IntervalLayer, Tracks

# Shrout & Fleiss 1979, Table 2: six targets rated by four judges.
SHROUT_FLEISS = [[9, 2, 5, 8], [6, 1, 3, 2], [8, 4, 6, 8], [7, 1, 2, 6], [10, 5, 6, 9], [6, 2, 4, 7]]

# Bland & Altman 1986, Table 1: peak expiratory flow (l/min) of 17 people, first reading with
# the Wright meter and with the mini Wright meter.
WRIGHT = [494, 395, 516, 434, 476, 557, 413, 442, 650, 433, 417, 656, 267, 478, 178, 423, 427]
MINI = [512, 430, 520, 428, 500, 600, 364, 380, 658, 445, 432, 626, 260, 477, 259, 350, 451]


def test_icc_matches_shrout_and_fleiss():
    got = icc(SHROUT_FLEISS)
    assert got["icc_1"] == pytest.approx(0.17, abs=0.005)  # published: ICC(1,1) = .17
    assert got["icc_a1"] == pytest.approx(0.29, abs=0.005)  # ICC(2,1) = .29
    assert got["icc_c1"] == pytest.approx(0.71, abs=0.005)  # ICC(3,1) = .71
    assert (got["n"], got["k"]) == (6, 4)


def test_icc_by_hand_for_two_raters():
    # Three subjects, two raters: [1,2], [3,4], [5,6]. Rater 2 is always one higher.
    # Row means 1.5, 3.5, 5.5; column means 3, 4; grand mean 3.5.
    # SS rows = 2*(4+0+4) = 16 -> MSR = 8.  SS cols = 3*(0.25+0.25) = 1.5 -> MSC = 1.5.
    # SS total = 17.5 -> SS error = 0 -> MSE = 0.
    # Consistency: (8-0)/(8+0) = 1.  Absolute agreement: 8 / (8 + 0 + 2*(1.5-0)/3) = 8/9.
    got = icc([[1, 2], [3, 4], [5, 6]])
    assert got["icc_c1"] == pytest.approx(1.0)
    assert got["icc_a1"] == pytest.approx(8 / 9)


def test_icc_leaves_out_incomplete_rows_and_needs_two_of_each():
    assert icc([[1, 2], [3, 4], [5, 6], [math.nan, 9]])["n"] == 3
    assert math.isnan(icc([[1, 2]])["icc_a1"])
    assert math.isnan(icc([[1], [2], [3]])["icc_a1"])


def test_bland_altman_matches_the_1986_paper():
    got = bland_altman(WRIGHT, MINI)
    assert got["bias"] == pytest.approx(-2.1, abs=0.05)  # published: mean difference -2.1 l/min
    assert got["sd"] == pytest.approx(38.8, abs=0.05)  # published: SD 38.8
    # the paper rounds the multiplier to 2: limits -79.7 and 75.5
    assert got["bias"] - 2 * got["sd"] == pytest.approx(-79.7, abs=0.1)
    assert got["bias"] + 2 * got["sd"] == pytest.approx(75.5, abs=0.1)
    assert got["lower"] == pytest.approx(got["bias"] - 1.96 * got["sd"])
    assert got["upper"] == pytest.approx(got["bias"] + 1.96 * got["sd"])


def test_correlation_does_not_see_a_shift_but_agreement_does():
    x = np.array([10.0, 20.0, 30.0, 40.0])
    out = compare_totals(x, x + 15.0)
    assert out["r"] == pytest.approx(1.0)
    assert out["icc_c1"] == pytest.approx(1.0)
    assert out["icc_a1"] < 0.7
    assert out["bias"] == pytest.approx(-15.0) and out["sd"] == pytest.approx(0.0)
    assert math.isnan(pearson_r([1, 2], [1, 2]))  # two pairs always correlate perfectly: not reported


def test_cohen_kappa_by_hand():
    # 50 items: both yes 20, first yes / second no 5, first no / second yes 10, both no 15.
    # Observed agreement 35/50 = 0.7. Chance: 0.5*0.6 + 0.5*0.4 = 0.5. Kappa = 0.2/0.5 = 0.4.
    assert cohen_kappa([[20, 5], [10, 15]]) == pytest.approx(0.4)
    assert cohen_kappa([[5, 0], [0, 7]]) == pytest.approx(1.0)
    assert math.isnan(cohen_kappa([[9, 0], [0, 0]]))  # one category only: chance agreement is total


def _layer(spans):
    return IntervalLayer("x", "test", [a for a, _, _ in spans], [b for _, b, _ in spans],
                         [lab for _, _, lab in spans], [""] * len(spans))


def test_time_confusion_is_exact_and_gives_the_hand_kappa():
    manual = _layer([(0, 10, "open"), (10, 30, "closed")])
    auto = _layer([(0, 12, "open"), (12, 28, "closed")])
    labels, table = time_confusion(manual, auto, 0.0, 30.0)
    assert labels == ["", "closed", "open"]
    want = np.array([[0, 0, 0], [2, 16, 2], [0, 0, 10]], float)  # rows: manual; columns: automatic
    np.testing.assert_allclose(table, want)
    # observed 26/30; chance (0*2 + 20*16 + 10*12)/900 = 440/900
    assert cohen_kappa(table) == pytest.approx((26 / 30 - 440 / 900) / (1 - 440 / 900))


def test_time_confusion_respects_the_window():
    manual = _layer([(0, 10, "open"), (10, 30, "closed")])
    _, table = time_confusion(manual, manual, 5.0, 15.0)
    assert table.sum() == pytest.approx(10.0)
    assert np.trace(table) == pytest.approx(10.0)


def test_event_agreement_matches_one_to_one_within_the_tolerance():
    got = event_agreement([1.0, 5.0, 9.0], [1.4, 6.5, 9.2, 12.0], tolerance_s=1.0)
    assert got["n_matched"] == 2
    assert got["recall"] == pytest.approx(2 / 3)
    assert got["precision"] == pytest.approx(2 / 4)
    # one detected event cannot stand for two reference events
    assert event_agreement([1.0, 1.5], [1.2], 1.0)["n_matched"] == 1
    none = event_agreement([], [], 1.0)
    assert math.isnan(none["recall"]) and math.isnan(none["precision"])


def test_position_error_matches_frames_by_number_and_counts_what_is_missing():
    t = np.arange(6) / 10.0
    a = Tracks.empty(t, frame=np.arange(6) + 100)
    b = Tracks.empty(t[1:], frame=np.arange(1, 6) + 100)
    a.position[:, 0, 0] = [[0, 0], [10, 0], [20, 0], [30, 0], [np.nan, np.nan], [50, 0]]
    b.position[:, 0, 0] = [[10, 3], [20, 4], [np.nan, np.nan], [40, 0], [50, 12]]
    got = position_error(a, b)
    # frames 101, 102 and 105 have both: distances 3, 4, 12
    assert (got["n_frames"], got["n_both"], got["n_only_first"], got["n_only_second"]) == (5, 3, 1, 1)
    assert got["median_px"] == pytest.approx(4.0)
    assert got["max_px"] == pytest.approx(12.0)
    assert got["mean_px"] == pytest.approx(19 / 3)
