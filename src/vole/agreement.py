"""Agreement between two ways of measuring the same thing (usually a person and the software).

Everything here is plain arithmetic on small arrays, checked in the tests against worked
examples from the papers that defined each statistic:

* position error between two tracks (median, 95th percentile);
* Pearson correlation, intraclass correlation and Bland-Altman limits for per-video totals;
* Cohen's kappa for moment-by-moment agreement between two scorings;
* precision and recall for events (did both scorings see the same bouts or entries?).

Why several statistics: a high correlation only says two measures rise and fall together. One
can be twice the other and still correlate perfectly. The intraclass correlation for absolute
agreement and the Bland-Altman limits both punish such a shift, and kappa and the event measures
look at agreement in time, which totals hide.

References: Shrout & Fleiss 1979, Psychol Bull 86:420; McGraw & Wong 1996, Psychol Methods 1:30;
Bland & Altman 1986, Lancet 327:307; Cohen 1960, Educ Psychol Meas 20:37.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from vole.tracks import BODY_CENTRE, IntervalLayer, Tracks

NONE = ""  # the label for "nothing scored at this moment"


# ---------------------------------------------------------------------------- positions
def position_error(a: Tracks, b: Tracks, point: str = BODY_CENTRE, individual: int = 0,
                   window_s: tuple[float, float] | None = None) -> dict[str, Any]:
    """Distance between the same point in two tracks of one video, frame by frame, in pixels.

    Frames are matched by their number in the video. Returns the number of frames where both,
    only ``a`` or only ``b`` have a position, and the median, 95th percentile, mean and largest
    distance over the frames where both do.
    """
    common, ia, ib = np.intersect1d(a.frame, b.frame, return_indices=True)
    pa, pb = a.point(point, individual)[ia].astype(float), b.point(point, individual)[ib].astype(float)
    if window_s is not None:
        keep = (a.time_s[ia] >= window_s[0]) & (a.time_s[ia] < window_s[1])
        pa, pb = pa[keep], pb[keep]
    have_a, have_b = np.isfinite(pa).all(axis=1), np.isfinite(pb).all(axis=1)
    both = have_a & have_b
    d = np.hypot(*(pa[both] - pb[both]).T)
    out: dict[str, Any] = {
        "n_frames": int(len(pa)), "n_both": int(both.sum()),
        "n_only_first": int((have_a & ~have_b).sum()), "n_only_second": int((~have_a & have_b).sum()),
        "median_px": math.nan, "p95_px": math.nan, "mean_px": math.nan, "max_px": math.nan,
    }
    if len(d):
        out.update(median_px=float(np.median(d)), p95_px=float(np.percentile(d, 95)),
                   mean_px=float(d.mean()), max_px=float(d.max()))
    return out


# ---------------------------------------------------------------------------- totals
def _pairs(x: Any, y: Any) -> tuple[np.ndarray, np.ndarray]:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.shape != y.shape or x.ndim != 1:
        raise ValueError("the two sets of values must be lists of the same length")
    keep = np.isfinite(x) & np.isfinite(y)
    return x[keep], y[keep]


def pearson_r(x: Any, y: Any) -> float:
    """Pearson correlation; NaN with fewer than three pairs or when either set does not vary."""
    x, y = _pairs(x, y)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return math.nan
    return float(np.corrcoef(x, y)[0, 1])


def icc(ratings: Any) -> dict[str, float]:
    """Intraclass correlations for a table with one row per subject (video, animal) and one
    column per rater (person, software), single measures.

    * ``icc_1``: one-way random, ICC(1,1) of Shrout & Fleiss;
    * ``icc_a1``: two-way, **absolute agreement**, ICC(2,1) of Shrout & Fleiss / ICC(A,1) of
      McGraw & Wong. This is the one to report when the software is meant to replace a person;
    * ``icc_c1``: two-way, consistency, ICC(3,1) / ICC(C,1). It ignores a constant shift between
      raters.

    Rows with a missing value are left out. NaN with fewer than two rows or two columns, or when
    nothing varies.
    """
    m = np.asarray(ratings, float)
    if m.ndim != 2:
        raise ValueError("ratings must be a table: one row per subject, one column per rater")
    m = m[np.isfinite(m).all(axis=1)]
    n, k = m.shape
    nan = {"icc_1": math.nan, "icc_a1": math.nan, "icc_c1": math.nan, "n": float(n), "k": float(k)}
    if n < 2 or k < 2:
        return nan
    grand = m.mean()
    ss_rows = k * ((m.mean(axis=1) - grand) ** 2).sum()
    ss_cols = n * ((m.mean(axis=0) - grand) ** 2).sum()
    ss_total = ((m - grand) ** 2).sum()
    ss_err = ss_total - ss_rows - ss_cols
    msr = ss_rows / (n - 1)
    msc = ss_cols / (k - 1)
    mse = ss_err / ((n - 1) * (k - 1))
    msw = (ss_cols + ss_err) / (n * (k - 1))

    def ratio(num: float, den: float) -> float:
        return float(num / den) if den > 0 else math.nan

    return {
        "icc_1": ratio(msr - msw, msr + (k - 1) * msw),
        "icc_a1": ratio(msr - mse, msr + (k - 1) * mse + k * (msc - mse) / n),
        "icc_c1": ratio(msr - mse, msr + (k - 1) * mse),
        "n": float(n), "k": float(k),
    }


def bland_altman(x: Any, y: Any) -> dict[str, float]:
    """Bland-Altman agreement between two measures of the same things: the mean difference
    ``x - y`` (bias), its standard deviation, and the 95% limits of agreement
    (bias +/- 1.96 SD), within which 95% of differences are expected to lie."""
    x, y = _pairs(x, y)
    n = len(x)
    if n < 2:
        return {"n": float(n), "bias": math.nan, "sd": math.nan, "lower": math.nan, "upper": math.nan}
    d = x - y
    bias, sd = float(d.mean()), float(d.std(ddof=1))
    return {"n": float(n), "bias": bias, "sd": sd, "lower": bias - 1.96 * sd, "upper": bias + 1.96 * sd}


def compare_totals(first: Any, second: Any) -> dict[str, float]:
    """Everything usually reported when per-video totals from two methods are compared."""
    x, y = _pairs(first, second)
    out = {"n": float(len(x)), "r": pearson_r(x, y)}
    i = icc(np.c_[x, y]) if len(x) else {"icc_a1": math.nan, "icc_c1": math.nan}
    out.update(icc_a1=i["icc_a1"], icc_c1=i["icc_c1"])
    ba = bland_altman(x, y)
    out.update(bias=ba["bias"], sd=ba["sd"], lower=ba["lower"], upper=ba["upper"])
    return out


# ---------------------------------------------------------------------------- moment by moment
def cohen_kappa(confusion: Any) -> float:
    """Cohen's kappa from a square table: cell (i, j) holds how much (count or seconds) the first
    scoring said category i while the second said category j. NaN when chance agreement is
    already complete (both scorings used a single category)."""
    c = np.asarray(confusion, float)
    if c.ndim != 2 or c.shape[0] != c.shape[1]:
        raise ValueError("the table must be square")
    total = c.sum()
    if total <= 0:
        return math.nan
    p_observed = np.trace(c) / total
    p_chance = float((c.sum(axis=1) * c.sum(axis=0)).sum()) / total**2
    if p_chance >= 1.0:
        return math.nan
    return float((p_observed - p_chance) / (1.0 - p_chance))


def _label_at(layer: IntervalLayer, t: float, individual: str | None) -> str:
    for a, b, lab, ind in zip(layer.start_s, layer.stop_s, layer.label, layer.individual, strict=True):
        if a <= t < b and (individual is None or ind == individual):
            return lab
    return NONE


def time_confusion(first: IntervalLayer, second: IntervalLayer, t0: float, t1: float,
                   individual: str | None = None) -> tuple[list[str], np.ndarray]:
    """Seconds spent in every pairing of labels of two scorings between ``t0`` and ``t1``.

    Exact, not sampled: time is cut at every moment either scoring changes. Moments with nothing
    scored count as the label ``""``. Where a scoring has overlapping intervals the earliest
    listed wins, so this is meant for scorings with one state at a time (or one behaviour).
    """
    cuts = {t0, t1}
    for layer in (first, second):
        for t in np.concatenate([layer.start_s, layer.stop_s]):
            if t0 < t < t1:
                cuts.add(float(t))
    edges = sorted(cuts)
    labels = sorted({NONE, *first.label, *second.label})
    index = {lab: i for i, lab in enumerate(labels)}
    table = np.zeros((len(labels), len(labels)))
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        mid = (a + b) / 2.0
        table[index[_label_at(first, mid, individual)], index[_label_at(second, mid, individual)]] += b - a
    return labels, table


def event_agreement(reference_s: Any, detected_s: Any, tolerance_s: float = 1.0) -> dict[str, float]:
    """Match events of two scorings by their times, one to one, within ``tolerance_s``.

    ``recall`` is the share of reference events (the person's) that the other scoring also has;
    ``precision`` is the share of the other scoring's events that the reference has. Both are NaN
    when their denominator is zero.
    """
    ref = np.sort(np.asarray(reference_s, float))
    det = np.sort(np.asarray(detected_s, float))
    i = j = matched = 0
    while i < len(ref) and j < len(det):
        if abs(ref[i] - det[j]) <= tolerance_s:
            matched += 1
            i += 1
            j += 1
        elif ref[i] < det[j]:
            i += 1
        else:
            j += 1
    return {
        "n_reference": float(len(ref)), "n_detected": float(len(det)), "n_matched": float(matched),
        "recall": matched / len(ref) if len(ref) else math.nan,
        "precision": matched / len(det) if len(det) else math.nan,
    }


# ---------------------------------------------------------------------------- orders of events
def edit_distance(first: list[str], second: list[str]) -> int:
    """Fewest single items to add, drop or change to turn one order of events (for example arm
    entries) into the other. Zero means the two orders are identical."""
    row = list(range(len(second) + 1))
    for i, x in enumerate(first, 1):
        previous, row[0] = row[0], i
        for j, y in enumerate(second, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (x != y))
    return row[-1]
