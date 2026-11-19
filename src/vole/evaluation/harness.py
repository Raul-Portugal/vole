"""Running a tracker over test scenarios, scoring it, and keeping a history.

A *tracker* here is any function ``tracker(video_path, context) -> Tracks``. The context carries
only what a user would also supply: where the arena is, the scale, whether the animal is darker
or lighter than the floor, how many animals, and roughly how long the animal is.

Results are appended to ``eval/results/history.jsonl`` with the code revision and machine, so a
change that makes accuracy or speed worse is visible.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from vole import __version__
from vole.measures import motion
from vole.synth import (
    Scenario,
    SynthResult,
    assay_scenarios,
    render_scenario,
    social_scenarios,
    standard_scenarios,
)
from vole.tracking.context import TrackerContext
from vole.tracks import BODY_CENTRE, FrameState, Tracks, load_tracks
from vole.video import VideoReader

from .assay_check import assay_measures
from .identity import identity_metrics, position_metrics
from .metrics import STILL_SPEED_BODY_LENGTHS_PER_S, compare_tracks

REPO = Path(__file__).resolve().parents[3]
DEFAULT_WORK_DIR = REPO / "eval" / "out"
HISTORY_PATH = REPO / "eval" / "results" / "history.jsonl"


Tracker = Callable[[Path, TrackerContext], Tracks]


# ---------------------------------------------------------------------------- bars
@dataclass(frozen=True)
class Bar:
    """One acceptance bar from docs/DESIGN.md section 12."""

    name: str
    path: str  # dotted path into the metrics, e.g. "centre_error.mm.median"
    op: str  # "<=", ">=", "==", "between"
    limit: float | tuple[float, float]
    standard_only: bool = True  # hard conditions are reported, not gated, unless False
    # A required bar whose value is missing FAILS on a gated case: a tracker must not be able
    # to escape a bar by not reporting the thing it checks. Only bars that can legitimately
    # have nothing to check (no large errors to mark, no resting time) are not required.
    required: bool = True

    def check(self, metrics: dict[str, Any]) -> tuple[bool | None, float | None]:
        """``(passed, value)``; ``(None, None)`` when the bar does not apply to this case."""
        value: Any = metrics
        for key in self.path.split("."):
            if not isinstance(value, dict) or key not in value:
                return None, None
            value = value[key]
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return None, None
        v = float(value)
        if self.op == "<=":
            return v <= self.limit, v
        if self.op == ">=":
            return v >= self.limit, v
        if self.op == "==":
            return v == self.limit, v
        lo, hi = self.limit  # type: ignore[misc]
        return lo <= v <= hi, v


BARS: tuple[Bar, ...] = (
    Bar("no position when no animal is present", "found.positions_when_absent", "==", 0, standard_only=False),
    Bar("animal found when visible", "found.rate_when_present", ">=", 0.995),
    Bar("centre error, median (mm)", "centre_error.mm.median", "<=", 2.0),
    Bar("centre error, 95th percentile (% body length)", "centre_error.percent_body_length.p95", "<=", 10.0),
    Bar("frames of the video not analysed", "frames.truth_frames_not_analysed", "==", 0),
    Bar("heading reported (share of frames with the animal visible)", "heading_error.reported_rate", ">=", 0.99),
    Bar("heading error, median (degrees)", "heading_error.deg.median", "<=", 15.0),
    Bar("head/tail the wrong way round (share of frames)", "heading_error.flip_rate", "<=", 0.005),
    Bar("distance travelled (ratio to truth)", "distance_measure.ratio", "between", (0.98, 1.02)),
    Bar("distance credited while resting, tracker minus truth (cm per minute)",
        "distance_measure.excess_while_resting_cm_per_min", "between", (-1.0, 1.0), required=False),
    Bar("large errors that were marked doubtful (share)", "doubtful.problems_marked", ">=", 0.90, required=False),
    Bar("frames marked doubtful (share)", "doubtful.share_of_frames_marked", "<=", 0.05),
    Bar("time in each zone (worst zone, % of the test)", "assay.time_worst_zone_error_percent_of_test", "<=", 1.0),
    Bar("zone entries that differ from the truth (count)", "assay.entries_wrong", "==", 0),
    # applies only to mazes whose zones are arms entered in an order that matters (the Y-maze)
    Bar("order of arm entries: differences from the truth (count)", "assay.arm_sequence_differences", "==", 0,
        required=False),
)

# Animals sharing an arena (docs/DESIGN.md section 12, "Do identities hold?"). Gated on every social case.
SOCIAL_BARS: tuple[Bar, ...] = (
    Bar("no position when no animal is present", "found.positions_when_absent", "==", 0, standard_only=False),
    Bar("name changes not listed for review (count)", "identity.unlisted_name_changes", "==", 0, standard_only=False),
    # listing every contact would meet the bar above trivially: the review burden must stay below half
    Bar("contacts listed for review (share)", "identity.listed_share", "<=", 0.5, standard_only=False),
    # where the animals are, whatever their names (true and tracked animals paired frame by frame)
    Bar("animals found when present (share of animal-frames)", "found.rate_when_present", ">=", 0.98,
        standard_only=False),
    Bar("centre error, median (mm)", "centre_error.mm.median", "<=", 2.0, standard_only=False),
)

SMOKE = ("standard_open_field", "standard_plus_maze", "standard_y_maze")


# ---------------------------------------------------------------------------- cases
def _scenario_hash(scenario: Scenario) -> str:
    from vole.synth import save_scenario  # local import: keeps module import light

    tmp = DEFAULT_WORK_DIR / f"_hash_{os.getpid()}.json"  # per process: suites may run side by side
    tmp.parent.mkdir(parents=True, exist_ok=True)
    save_scenario(scenario, tmp)
    digest = hashlib.sha256(tmp.read_bytes()).hexdigest()[:16]
    tmp.unlink(missing_ok=True)
    return digest


def prepare_case(scenario: Scenario, work_dir: Path = DEFAULT_WORK_DIR) -> SynthResult:
    """Render a scenario, or reuse the files from an earlier identical render."""
    out = Path(work_dir) / "synth" / scenario.name
    stamp = out / "case.json"
    digest = _scenario_hash(scenario)
    cached = json.loads(stamp.read_text()) if stamp.exists() else {}
    if cached.get("digest") == digest and (out / f"{scenario.name}.mp4").exists():
        stem = scenario.name
        with np.load(out / f"{stem}_extras.npz", allow_pickle=False) as z:
            extras = {k: z[k] for k in z.files}
        zones = {k: np.asarray(v, float) for k, v in
                 json.loads((out / f"{stem}_zones.json").read_text(encoding="utf-8")).items()}
        truth = load_tracks(out / f"{stem}_truth.h5")
        return SynthResult(
            video_path=out / f"{stem}.mp4", truth_path=out / f"{stem}_truth.h5",
            extras_path=out / f"{stem}_extras.npz", scenario_path=out / f"{stem}_scenario.json",
            background_path=out / f"{stem}_background.png", truth=truth, zones=zones,
            px_per_cm=float(cached["px_per_cm"]), extras=extras,
        )
    result = render_scenario(scenario, out)
    stamp.write_text(json.dumps({"digest": digest, "px_per_cm": float(result.px_per_cm)}))
    return result


def context_for(result: SynthResult, n_animals: int = 1, animal_length_cm: float | None = None) -> TrackerContext:
    """Build the context a user would give for this synthetic video."""
    background = cv2.imread(str(result.background_path), cv2.IMREAD_GRAYSCALE)
    h, w = background.shape
    mask = np.zeros((h, w), np.uint8)
    for poly in result.zones.values():
        cv2.fillPoly(mask, [np.round(np.asarray(poly)).astype(np.int32)], 1)
    truth = result.truth
    body_px = float(np.nanmedian(truth.length))
    # is the animal darker or lighter than the floor? look at one frame where it is present
    centre = truth.point(BODY_CENTRE, 0)
    rows = np.flatnonzero(np.isfinite(centre[:, 0]))
    polarity = "dark"
    if len(rows):
        row = int(rows[len(rows) // 2])
        with VideoReader(result.video_path) as reader:
            frame = reader.read(int(truth.frame[row]))
        x, y = (int(round(v)) for v in centre[row])
        x, y = min(max(x, 0), w - 1), min(max(y, 0), h - 1)
        polarity = "dark" if float(frame[y, x]) < float(background[y, x]) else "light"
    px_per_cm = float(result.px_per_cm)
    return TrackerContext(
        arena_mask=mask.astype(bool), px_per_cm=px_per_cm, polarity=polarity, n_animals=n_animals,
        animal_length_cm=animal_length_cm if animal_length_cm else body_px / px_per_cm,
        zones=dict(result.zones),
    )


@dataclass
class CaseResult:
    name: str
    standard: bool
    metrics: dict[str, Any]
    frames_per_second: float
    times_real_time: float
    bars: list[dict[str, Any]]

    @property
    def failed_bars(self) -> list[dict[str, Any]]:
        return [b for b in self.bars if b["passed"] is False and b["gated"]]


def run_case(name: str, scenario: Scenario, tracker: Tracker, work_dir: Path = DEFAULT_WORK_DIR) -> CaseResult:
    result = prepare_case(scenario, work_dir)
    context = context_for(result, n_animals=len(scenario.animals))
    t0 = time.perf_counter()
    pred = tracker(result.video_path, context)
    elapsed = time.perf_counter() - t0
    pred.validate()
    truth = result.truth
    if len(scenario.animals) > 1:
        return _social_case(name, scenario, result, pred, elapsed)
    metrics = compare_tracks(
        pred, truth, visible_fraction=result.extras.get("visible_fraction"), px_per_cm=context.px_per_cm
    )
    metrics["distance_measure"] = _distance_measure(pred, truth, context.px_per_cm)
    metrics["assay"] = assay_measures(pred, truth, result.zones, context.px_per_cm)
    standard = name.startswith("standard_")
    bars = []
    for bar in BARS:
        passed, value = bar.check(metrics)
        gated = standard or not bar.standard_only
        if passed is None and gated and bar.required:
            passed = False  # not reported: that is a failure, not "does not apply"
        bars.append({"name": bar.name, "value": value, "passed": passed, "gated": gated})
    duration = float(truth.time_s[-1] - truth.time_s[0]) if truth.n_frames > 1 else 0.0
    return CaseResult(
        name=name, standard=standard, metrics=metrics,
        frames_per_second=truth.n_frames / elapsed if elapsed > 0 else float("inf"),
        times_real_time=duration / elapsed if elapsed > 0 else float("inf"),
        bars=bars,
    )


def _social_case(name: str, scenario: Scenario, result: SynthResult, pred: Tracks, elapsed: float) -> CaseResult:
    """Score a video of several animals: names kept (identity metrics), and each animal's position under
    the naming that fits the whole video best (worst animal reported)."""
    truth = result.truth
    body_px = float(np.median([a.length_cm for a in scenario.animals])) * result.px_per_cm
    ident = identity_metrics(pred, truth, body_px)
    ident.pop("naming")
    metrics: dict[str, Any] = {"identity": ident, **position_metrics(pred, truth, body_px, result.px_per_cm)}
    metrics["doubtful"] = {"share_of_frames_marked": float(np.mean(
        pred.state[pred.state > 0] == FrameState.DOUBTFUL)) if np.any(pred.state > 0) else float("nan")}
    bars = []
    for bar in SOCIAL_BARS:
        passed, value = bar.check(metrics)
        if passed is None and bar.required:
            passed = False
        bars.append({"name": bar.name, "value": value, "passed": passed, "gated": True})
    duration = float(truth.time_s[-1] - truth.time_s[0]) if truth.n_frames > 1 else 0.0
    return CaseResult(name=name, standard=False, metrics=metrics,
                      frames_per_second=truth.n_frames / elapsed if elapsed > 0 else float("inf"),
                      times_real_time=duration / elapsed if elapsed > 0 else float("inf"), bars=bars)


def _distance_measure(pred: Tracks, truth: Tracks, px_per_cm: float | None) -> dict[str, float]:
    """Does tracking error change the distance-travelled measure?

    The measure (smoothed, with a minimum distance moved) is computed on the tracker's output
    and on the true track, and the two are compared. The raw true path length is reported too:
    it is longer, because a resting animal's centre drifts a little as its head moves and the
    measure, by design, does not count that as travel.
    """
    if not px_per_cm or pred.n_frames != truth.n_frames:
        return {}
    got, want = motion(pred, px_per_cm), motion(truth, px_per_cm)
    t_xy = truth.point(BODY_CENTRE)
    t_step = np.zeros(truth.n_frames)
    t_step[1:] = np.hypot(*np.diff(t_xy, axis=0).T)
    both = np.isfinite(t_step) & np.isfinite(got.xy[:, 0]) & np.isfinite(want.xy[:, 0])
    dt = np.zeros(truth.n_frames)
    dt[1:] = np.diff(truth.time_s)
    body = float(np.nanmedian(truth.length))
    resting = both & (t_step < STILL_SPEED_BODY_LENGTHS_PER_S * body * dt)
    want_px = float(want.step_px[both].sum())
    minutes = float(dt[resting].sum() / 60.0)
    excess_cm = float((got.step_px[resting] - want.step_px[resting]).sum()) / px_per_cm
    return {
        "true_raw_path_cm": float(t_step[both].sum()) / px_per_cm,
        "measure_on_truth_cm": want_px / px_per_cm,
        "measure_on_tracker_cm": float(got.step_px[both].sum()) / px_per_cm,
        "ratio": float(got.step_px[both].sum()) / want_px if want_px > 0 else float("nan"),
        "resting_minutes": minutes,
        "excess_while_resting_cm_per_min": excess_cm / minutes if minutes > 0 else float("nan"),
    }


# ---------------------------------------------------------------------------- suites
def suite(name: str) -> dict[str, Scenario]:
    """Named groups of scenarios: ``smoke`` (three short standard arenas), ``single`` (every
    short single-animal scenario), ``assay`` (full-length plus-maze and Y-maze tests, for the zone
    measures and the order of arm entries), ``social`` (animals sharing an open field: do names hold
    through contacts), ``all``."""
    scenarios = standard_scenarios()
    if name == "smoke":
        return {k: scenarios[k] for k in SMOKE}
    if name == "single":
        return {k: v for k, v in scenarios.items() if len(v.animals) == 1}
    if name == "assay":
        return assay_scenarios()
    if name == "social":
        return social_scenarios("test")
    if name == "social-tune":
        return social_scenarios("tune")
    if name == "all":
        return scenarios | assay_scenarios() | social_scenarios("test")
    raise ValueError("suite must be 'smoke', 'single', 'assay', 'social' or 'all'")


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def run_suite(
    suite_name: str, tracker: Tracker, tracker_name: str, work_dir: Path = DEFAULT_WORK_DIR,
    record: bool = True,
) -> dict[str, Any]:
    """Run every scenario of a suite and (optionally) append the outcome to the history file."""
    cases = [run_case(name, sc, tracker, work_dir) for name, sc in suite(suite_name).items()]
    report = {
        "when": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "version": __version__,
        "revision": _git("rev-parse", "--short", "HEAD"),
        "uncommitted_changes": bool(_git("status", "--porcelain")),
        "machine": {"processor": platform.processor(), "system": platform.platform()},
        "suite": suite_name,
        "tracker": tracker_name,
        "bars_failed": sum(len(c.failed_bars) for c in cases),
        "cases": {c.name: {"standard": c.standard, "frames_per_second": round(c.frames_per_second, 1),
                           "times_real_time": round(c.times_real_time, 1),
                           "bars": c.bars, "metrics": c.metrics} for c in cases},
    }
    if record:
        HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(HISTORY_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(report, sort_keys=True) + "\n")
    return report


def format_report(report: dict[str, Any]) -> str:
    """A plain-text table of one suite run."""

    def get(m: dict, path: str) -> float:
        for key in path.split("."):
            if not isinstance(m, dict) or key not in m:
                return float("nan")
            m = m[key]
        return float(m) if m is not None else float("nan")

    cols = [
        ("found %", "found.rate_when_present", 100, "{:7.2f}"),
        ("ghost", "found.positions_when_absent", 1, "{:5.0f}"),
        ("ctr mm", "centre_error.mm.median", 1, "{:6.2f}"),
        ("p95 %bl", "centre_error.percent_body_length.p95", 1, "{:7.1f}"),
        ("gross %", "centre_error.gross_error_rate", 100, "{:7.2f}"),
        ("nose mm", "nose_error.mm.median", 1, "{:7.2f}"),
        ("head deg", "heading_error.deg.median", 1, "{:8.1f}"),
        ("flip %", "heading_error.flip_rate", 100, "{:6.2f}"),
        ("dist", "distance_measure.ratio", 1, "{:5.3f}"),
        ("rest cm/m", "distance_measure.excess_while_resting_cm_per_min", 1, "{:8.2f}"),
        ("doubt %", "doubtful.share_of_frames_marked", 100, "{:7.2f}"),
        ("zone t %", "assay.time_worst_zone_error_percent_of_test", 1, "{:7.2f}"),
        ("entries", "assay.entries_truth_total", 1, "{:5.0f}"),
        ("wrong", "assay.entries_wrong", 1, "{:5.0f}"),
        ("contacts", "identity.contacts", 1, "{:5.0f}"),
        ("listed", "identity.contacts_listed", 1, "{:5.0f}"),
        ("unlisted", "identity.unlisted_name_changes", 1, "{:5.0f}"),
        ("ident %", "identity.identity_accuracy", 100, "{:6.1f}"),
    ]
    lines = [
        f"tracker: {report['tracker']}   suite: {report['suite']}   revision: {report['revision']}"
        f"{' (uncommitted changes)' if report['uncommitted_changes'] else ''}",
        f"{'scenario':<22}" + "".join(f"{c[0]:>9}" for c in cols) + f"{'x real':>8}{'bars':>7}",
    ]
    for name, case in report["cases"].items():
        row = f"{name:<22}"
        for _, path, scale, fmt in cols:
            v = get(case["metrics"], path) * scale
            row += f"{'-' if np.isnan(v) else fmt.format(v).strip():>9}"
        gated = [b for b in case["bars"] if b["gated"] and b["passed"] is not None]
        failed = [b for b in gated if not b["passed"]]
        row += f"{case['times_real_time']:>8.1f}{f'{len(gated) - len(failed)}/{len(gated)}':>7}"
        lines.append(row)
        for b in failed:
            shown = "not reported" if b["value"] is None else f"{b['value']:.4g}"
            lines.append(f"    BAR NOT MET: {b['name']}: {shown}")
    lines.append(f"bars not met: {report['bars_failed']}")
    return "\n".join(lines)
