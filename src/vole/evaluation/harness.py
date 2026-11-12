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
import platform
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from vole import __version__
from vole.synth import Scenario, SynthResult, render_scenario, standard_scenarios
from vole.tracks import BODY_CENTRE, Tracks, load_tracks
from vole.video import VideoReader

from .metrics import compare_tracks

REPO = Path(__file__).resolve().parents[3]
DEFAULT_WORK_DIR = REPO / "eval" / "out"
HISTORY_PATH = REPO / "eval" / "results" / "history.jsonl"


@dataclass
class TrackerContext:
    """What the user tells the tracker about a video."""

    arena_mask: np.ndarray | None  # (H, W) bool: where an animal can be; None = anywhere
    px_per_cm: float | None
    polarity: str  # "dark" or "light": the animal compared with the floor
    n_animals: int = 1
    animal_length_cm: float = 9.0  # nose to tail base; a mouse by default
    zones: dict[str, np.ndarray] = field(default_factory=dict)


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
    Bar("heading error, median (degrees)", "heading_error.deg.median", "<=", 15.0),
    Bar("head/tail the wrong way round (share of frames)", "heading_error.flip_rate", "<=", 0.005),
    Bar("distance travelled, raw path (ratio to truth)", "distance.ratio", "between", (0.98, 1.02)),
    Bar("extra distance credited while resting (cm per minute)", "distance.excess_while_resting_cm_per_min", "<=", 1.0),
    Bar("large errors that were marked doubtful (share)", "doubtful.problems_marked", ">=", 0.90),
    Bar("frames marked doubtful (share)", "doubtful.share_of_frames_marked", "<=", 0.05),
)


# ---------------------------------------------------------------------------- cases
def _scenario_hash(scenario: Scenario) -> str:
    from vole.synth import save_scenario  # local import: keeps module import light

    tmp = DEFAULT_WORK_DIR / "_hash.json"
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
    margin = max(3, int(round(0.6 * body_px)))
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin + 1,) * 2))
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
    metrics = compare_tracks(
        pred, truth, visible_fraction=result.extras.get("visible_fraction"), px_per_cm=context.px_per_cm
    )
    standard = name.startswith("standard_")
    bars = []
    for bar in BARS:
        passed, value = bar.check(metrics)
        bars.append({"name": bar.name, "value": value, "passed": passed,
                     "gated": standard or not bar.standard_only})
    duration = float(truth.time_s[-1] - truth.time_s[0]) if truth.n_frames > 1 else 0.0
    return CaseResult(
        name=name, standard=standard, metrics=metrics,
        frames_per_second=truth.n_frames / elapsed if elapsed > 0 else float("inf"),
        times_real_time=duration / elapsed if elapsed > 0 else float("inf"),
        bars=bars,
    )


# ---------------------------------------------------------------------------- suites
def suite(name: str) -> dict[str, Scenario]:
    """Named groups of scenarios: ``smoke`` (three standard arenas), ``single`` (every
    single-animal scenario), ``all``."""
    scenarios = standard_scenarios()
    if name == "smoke":
        return {k: v for k, v in scenarios.items() if k.startswith("standard_")}
    if name == "single":
        return {k: v for k, v in scenarios.items() if len(v.animals) == 1}
    if name == "all":
        return scenarios
    raise ValueError("suite must be 'smoke', 'single' or 'all'")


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
        ("dist", "distance.ratio", 1, "{:5.2f}"),
        ("doubt %", "doubtful.share_of_frames_marked", 100, "{:7.2f}"),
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
            lines.append(f"    BAR NOT MET: {b['name']}: {b['value']:.4g}")
    lines.append(f"bars not met: {report['bars_failed']}")
    return "\n".join(lines)
