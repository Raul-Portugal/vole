"""Writing results as open files that Excel, Prism, R and Python read directly.

* ``*_long.csv``: one row per video per measure, with unit, definition and citation.
* ``*_wide.csv``: one row per video, one column per measure (what Prism and Excel users want).
* ``<video>_frames.csv``: one row per frame: time, zone, positions in pixels and centimetres,
  state and confidence.
* ``<video>_scored_by_hand.csv``: a hand scoring, one row per visit; ``scored_by_hand_measures.csv``:
  the measures it gives per video and zone, beside the software's over the same stretch.
* ``<video>_run.json``: the run record, everything needed to reproduce the numbers.
* the group table: one row per video with its animal, group and treatment, then the mean,
  standard deviation and number of videos of every measure for each group.

CSV files carry no comment lines, so they open cleanly everywhere. Missing values are empty
cells, never zero.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from vole.arena import Arena
from vole.measures import AssayResult
from vole.tracks import FrameState, IntervalLayer, Tracks


def _cell(v: Any) -> Any:
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return ""
    if isinstance(v, float):
        return f"{v:.6g}"
    return v


def _column_title(label: str, unit: str) -> str:
    """``label (unit)``, without repeating a unit the label already ends with, as in
    "Open-arm time (% of arm time)"."""
    if not unit or (label.endswith(")") and f"({unit}" in label):
        return label
    return f"{label} ({unit})"


def write_long_csv(path: str | Path, analyses: dict[str, AssayResult]) -> Path:
    """One row per video per measure. ``analyses`` maps a video name to its result."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["video", "assay", "measure", "label", "value", "unit", "definition", "citation"])
        for video, result in analyses.items():
            for row in result.rows():
                w.writerow([video, row["assay"], row["measure"], row["label"], _cell(row["value"]),
                            row["unit"], row["definition"], row["citation"]])
    return path


def write_wide_csv(path: str | Path, analyses: dict[str, AssayResult]) -> Path:
    """One row per video, one column per measure (header: ``label (unit)``)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        first = next(iter(analyses.values()), None)
        measures = first.definition.measures if first else []
        w.writerow(["video", "window start (s)", "window end (s)"] + [_column_title(m.label, m.unit) for m in measures])
        for video, result in analyses.items():
            w.writerow([video, _cell(result.window_s[0]), _cell(result.window_s[1])]
                       + [_cell(result.value(m.id)) for m in measures])
    return path


def write_frames_csv(path: str | Path, tracks: Tracks, arena: Arena, result: AssayResult | None = None,
                     individual: int = 0, manual: IntervalLayer | None = None) -> Path:
    """One row per frame for one animal. With a hand scoring (``manual``) two more columns: the
    software's zone as it is compared with the hand scoring (``zone_compared``: zone groups such as
    ``open``, or a Y-maze's arms) and the person's (``zone_by_hand``)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    scale = 1.0 / arena.px_per_cm if arena.px_per_cm else None
    header = ["frame", "time_s", "state", "confidence", "zone", "in_analysis_window"]
    compared = by_hand = None
    if manual is not None and result is not None:
        from vole.scoring import labels_at, zone_group_layer

        compared = labels_at(zone_group_layer(result, arena), tracks.time_s)
        by_hand = labels_at(manual, tracks.time_s)
        header += ["zone_compared", "zone_by_hand"]
    for k in tracks.keypoints:
        header += [f"{k}_x_px", f"{k}_y_px"]
    if scale:
        for k in tracks.keypoints:
            header += [f"{k}_x_cm", f"{k}_y_cm"]
    header += ["heading_deg", "body_area_px2"]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(header)
        for t in range(tracks.n_frames):
            zone = result.occupancy.zone_name(t) if result is not None else None
            in_window = ""
            if result is not None:
                in_window = int(result.window_s[0] <= tracks.time_s[t] < result.window_s[1] + 1e-9)
            row = [int(tracks.frame[t]), f"{tracks.time_s[t]:.4f}",
                   FrameState(int(tracks.state[t, individual])).name.lower(),
                   _cell(float(tracks.frame_confidence[t, individual])), zone or "", in_window]
            if compared is not None:
                row += [compared[t] or "", by_hand[t] or ""]
            pos = tracks.position[t, individual]
            for k in range(len(tracks.keypoints)):
                row += [_cell(float(pos[k, 0])), _cell(float(pos[k, 1]))]
            if scale:
                for k in range(len(tracks.keypoints)):
                    row += [_cell(float(pos[k, 0] * scale)), _cell(float(pos[k, 1] * scale))]
            row += [_cell(float(np.degrees(tracks.orientation[t, individual]))),
                    _cell(float(tracks.area[t, individual]))]
            w.writerow(row)
    return path


def write_hand_scoring_csv(path: str | Path, layer: IntervalLayer) -> Path:
    """A hand scoring as one row per visit: where the person said the animal was, from when to
    when (video time, seconds)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["start_s", "stop_s", "duration_s", "zone", "scorer"])
        scorer = layer.source.split(":", 1)[1] if ":" in layer.source else ""
        for a, b, lab in zip(layer.start_s, layer.stop_s, layer.label, strict=True):
            w.writerow([f"{a:.4f}", f"{b:.4f}", f"{b - a:.4f}", lab, scorer])
    return path


def write_hand_measures_csv(path: str | Path, rows: list[dict[str, Any]]) -> Path:
    """The measures from hand scorings (:func:`vole.scoring.hand_measures`), one row per video and
    zone, each beside the software's over the same stretch. ``rows`` carry a ``video`` key."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = ["video", "zone", "scored_from_s", "scored_to_s", "hand_s", "software_s", "hand_share_pct",
            "software_share_pct", "hand_entries", "software_entries", "hand_first_s", "software_first_s"]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([_number(r[c]) if isinstance(r[c], float) else r[c] for c in cols])
    return path


def write_trials_csv(path: str | Path, rows: list[dict[str, Any]]) -> Path:
    """Alternation over trials (a T-maze), one row per animal: its videos in order, the arms chosen,
    the runs scored, alternations and their percentage, runs without a choice."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    head = ["animal", "group", "treatment", "videos", "trials", "choices", "scored", "alternations",
            "alternation_pct", "alternation_pct_complete", "no_choice", "over_limit", "not_analysed"]
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(head)
        for row in rows:
            w.writerow([_number(row.get(h)) if h.startswith("alternation_pct") else row.get(h, "") for h in head])
    return path


def write_run_record(path: str | Path, record: dict[str, Any]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=1, sort_keys=True), encoding="utf-8")
    return path


GROUP_HEAD = ["video", "animal", "group", "treatment", "status"]


def write_group_table(path: str | Path, rows: list[dict[str, Any]], measures: list[str],
                      titles: dict[str, str] | None = None, labels: dict[str, str] | None = None,
                      head: list[str] | None = None, head_titles: dict[str, str] | None = None,
                      summary_by: str = "group", summary_title: str = "group") -> Path:
    """One table for a study. ``rows`` hold ``video``, ``animal``, ``group``, ``treatment`` and
    ``status`` ("done" or why not), and a value for each id in ``measures`` (None when missing).
    Below the videos, for every group with at least one finished video: its mean, standard
    deviation (n - 1) and number of animals with a value, per measure. Rows with the same ``subject``
    (one named animal in several videos) are averaged first, so that an animal counts once; a row
    without a ``subject`` is an animal of its own. Videos without a group are
    summarised together as "(no group)". ``titles`` gives each measure's column title. ``labels``
    (id -> column title) are text columns after the status, such as the drug-paired side of a
    place-preference test; they are left empty in the group summaries. ``head`` replaces the first
    columns (default ``GROUP_HEAD``; ``head_titles`` names them), and ``summary_by`` is the row key the
    means are taken per (default the group), named ``summary_title`` in the summary rows."""
    path = Path(path)
    titles = titles or {}
    labels = labels or {}
    head = head or GROUP_HEAD
    head_titles = head_titles or {}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow([head_titles.get(h, h) for h in head] + list(labels.values()) + [titles.get(m, m) for m in measures])
        for row in rows:
            w.writerow([row.get(h, "") for h in head] + [row.get(k, "") for k in labels]
                       + [_number(row.get(m)) for m in measures])
        done = [r for r in rows if r.get("status") == "done"]
        at = head.index(summary_by) if summary_by in head else 2
        for g in sorted({r.get(summary_by) or "" for r in done}):
            animals: dict[Any, list[dict[str, Any]]] = {}
            for k, r in enumerate(done):
                if (r.get(summary_by) or "") == g:
                    animals.setdefault(r.get("subject") or k, []).append(r)
            for stat in ("mean", "SD", "n"):
                cells = []
                for m in measures:
                    each = [[float(r[m]) for r in rs if _finite(r.get(m))] for rs in animals.values()]
                    vals = np.array([np.mean(x) for x in each if x], float)
                    if stat == "n":
                        cells.append(str(len(vals)))
                    elif stat == "mean":
                        cells.append(_number(float(vals.mean())) if len(vals) else "")
                    else:
                        cells.append(_number(float(vals.std(ddof=1))) if len(vals) > 1 else "")
                first = [""] * len(head)
                first[0] = f"{stat} of {summary_title}"
                first[at] = g or f"(no {summary_title})"
                w.writerow(first + [""] * len(labels) + cells)
    return path


def _finite(v: Any) -> bool:
    try:
        return v is not None and math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def _number(v: Any) -> str:
    if v is None:
        return ""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    return f"{f:.6g}" if math.isfinite(f) else ""


def write_immobility_frames_csv(path: str | Path, tracks: Tracks, results: list[tuple[str, AssayResult]]) -> Path:
    """Several animals in one video (tail suspension): one row per frame per animal with its
    state, area, how much of it changed since the previous frame and whether it counts as
    immobile (under the result's immobility rule)."""
    from vole.measures import immobility

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    signals = sorted(tracks.signals)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["animal", "frame", "time_s", "state", "in_analysis_window", "body_x_px", "body_y_px",
                    "body_area_px2", *signals, "movement_per_s", "immobile"])
        for i, (name, result) in enumerate(results):
            rule = result.definition.immobility_rule
            imm = immobility(tracks, rule, i) if rule is not None else None
            for t in range(tracks.n_frames):
                in_window = int(result.window_s[0] <= tracks.time_s[t] < result.window_s[1] + 1e-9)
                pos = tracks.position[t, i, 0]
                row = [name, int(tracks.frame[t]), f"{tracks.time_s[t]:.4f}",
                       FrameState(int(tracks.state[t, i])).name.lower(), in_window,
                       _cell(float(pos[0])), _cell(float(pos[1])), _cell(float(tracks.area[t, i]))]
                row += [_cell(float(tracks.signals[s][t, i])) for s in signals]
                if imm is not None:
                    row += [_cell(float(imm.rate[t])), int(imm.immobile[t]) if imm.known[t] else ""]
                else:
                    row += ["", ""]
                w.writerow(row)
    return path


def write_behaviour_csv(path: str | Path, rows: list[dict[str, Any]]) -> Path:
    """One row per video and behaviour: seconds, % of the window, bouts, mean and longest bout,
    latency, time without the animal, and how the behaviour was found (``vole.behaviour``)."""
    path = Path(path)
    cols = ["video", "animal", "towards", "behaviour", "source", "learned_from_this_video", "seconds", "percent", "bouts", "mean_bout_s", "longest_bout_s",
            "latency_s", "unknown_s", "known_share", "note"]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: _cell(r.get(k, "")) for k in cols})
    return path


def write_behaviour_bouts_csv(path: str | Path, results: dict[str, dict[str, dict]],
                              names: dict[str, str] | None = None,
                              checks: dict[str, dict[str, dict[str, bool]]] | None = None) -> Path:
    """One row per bout of every behaviour: video, behaviour, start, stop and length in seconds
    (from the first frame of the video), and the person's verdict where they looked at it
    (``checks``: video -> behaviour -> start to 3 decimals -> agreed), and "yes" where the classifier
    learned from that video (its bouts there are fitted, not found)."""
    path = Path(path)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["video", "behaviour", "start_s", "stop_s", "length_s", "checked_by_you", "learned_from_this_video"])
        for key, per in results.items():
            for behaviour, res in per.items():
                seen = ((checks or {}).get(key) or {}).get(behaviour) or {}
                learned = "yes" if res.get("trained_here") else ""
                for a, b in res.get("bouts", []):
                    verdict = seen.get(f"{float(a):.3f}")
                    w.writerow([(names or {}).get(key, key), behaviour, round(a, 3), round(b, 3), round(b - a, 3),
                                "" if verdict is None else ("agreed" if verdict else "not this behaviour"), learned])
    return path
