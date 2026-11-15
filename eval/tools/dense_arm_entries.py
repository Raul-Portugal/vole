"""Close-up check of every possible arm entry on the owner's Y-maze videos.

The one-picture-per-second blind check (``blind_arm_sequence.py``) could not see short visits,
so it could not say which entry rule matches what a person would score. This tool looks at each
place where the body centre crosses into an arm (the most permissive rule, so no entry a person
might score is missed while the animal is tracked), and shows that moment close up.

Step 1 (``make``): for every crossing of the body centre from the centre triangle into an arm,
during the 8-minute test, one strip of 8 full-resolution pictures of that arm's entrance: two
just before the crossing, six spread from the crossing until the body centre leaves the arm again
(at most 3 s). The arena's lines are drawn (the arena is the user's, not tracker output); the
entrance line of the arm in question is drawn thicker. NO tracking is drawn. Strips are numbered
and kept in time order; the key is written apart from the sheets.
Step 2: a labeller who has not seen the tracking writes ``labels_<animal>.json``:
``{"<strip>": "Y" | "N" | "?"}``: Y if, during the strip, the mouse goes from not having all four
paws in the marked arm to having all four paws past its entrance line; N if it never gets all
four paws in; ? if it cannot be told.
Step 3 (``score``): the order of arm entries that follows from the Y strips, against the
software's order under each entry rule.

    uv run python eval/tools/dense_arm_entries.py make  --tracks eval/out/ymaze --out eval/out/dense_ymaze
    uv run python eval/tools/dense_arm_entries.py score --tracks eval/out/ymaze --out eval/out/dense_ymaze

Limits: a crossing while the tracker has no position cannot be listed; "four paws" is the most
common hand-scoring rule in published protocols but not the only one.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from ymaze_real import VIDEOS, owner_y_arena  # noqa: I001

from vole.agreement import edit_distance
from vole.measures import ZoneRule, assign_zones, compute_assay, y_maze_alternation
from vole.measures.engine import count_alternations
from vole.tracks import load_tracks
from vole.video import VideoReader

TILE = 240  # full-resolution pixels around the arm entrance
INTO_ARM_PX = 45  # the tile centre lies this far into the arm from the middle of its entrance line
N_BEFORE, N_AFTER = 2, 6
MAX_STRIP_S = 3.0
STRIPS_PER_SHEET = 3
DURATION_S = 480.0
LETTER = {"arm_a": "A", "arm_b": "B", "arm_c": "C"}
RULES = {
    "body centre crosses the line": ZoneRule(entry_depth_cm=0.0),
    "body centre 1 cm in": ZoneRule(entry_depth_cm=1.0),
    "body centre 2 cm in": ZoneRule(entry_depth_cm=2.0),
    "body centre 3 cm in": ZoneRule(entry_depth_cm=3.0),
    "body centre 4 cm in": ZoneRule(entry_depth_cm=4.0),
    "85% of the body in the arm (default)": ZoneRule(point="body_share", body_share=0.85),
}


def animal(video: Path) -> str:
    return video.stem.split("_")[1]


def entrances(arena) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:  # noqa: ANN001
    """For each arm: the two ends of its entrance line and the unit direction into the arm."""
    tri = np.asarray(arena.zones["centre"], float)
    mid_tri = tri.mean(axis=0)
    out = {}
    for arm in LETTER:
        c = np.asarray(arena.zones[arm], float).mean(axis=0)
        edges = [(tri[i], tri[(i + 1) % len(tri)]) for i in range(len(tri))]
        p, q = min(edges, key=lambda e: float(np.hypot(*((e[0] + e[1]) / 2 - c))))
        d = (p + q) / 2 - mid_tri
        out[arm] = (p, q, d / np.hypot(*d))
    return out


def crossings(tracks, arena, start: float) -> list[dict]:  # noqa: ANN001
    """Every visit of the body centre to an arm (no entry depth) that begins in the test."""
    occ = assign_zones(tracks, arena, ZoneRule(entry_depth_cm=0.0))
    out = []
    for v in occ.visits:
        if v.zone in LETTER and start < v.start_s < start + DURATION_S:
            out.append({"arm": LETTER[v.zone], "zone": v.zone, "start_s": float(v.start_s),
                        "stop_s": float(v.stop_s)})
    return out


def make(tracks_dir: Path, out: Path) -> None:
    arena = owner_y_arena()
    ent = entrances(arena)
    summary = json.loads((tracks_dir / "summary.json").read_text(encoding="utf-8"))
    key: dict[str, dict] = {}
    for video in VIDEOS:
        name = animal(video)
        start = float(summary[video.name]["trial_start_s"])
        tracks = load_tracks(tracks_dir / f"{video.stem}_tracks.h5")
        events = crossings(tracks, arena, start)
        sheets = out / "sheets" / name
        sheets.mkdir(parents=True, exist_ok=True)
        for old in sheets.glob("*.jpg"):
            old.unlink()
        per_video, rows = {}, []
        with VideoReader(video) as reader:
            for number, e in enumerate(events, start=1):
                t0, t1 = e["start_s"], min(e["stop_s"], e["start_s"] + MAX_STRIP_S)
                times = [t0 - 0.4, t0 - 0.1] + list(np.linspace(t0, max(t1, t0 + 0.2), N_AFTER))
                p, q, d = ent[e["zone"]]
                cx, cy = (p + q) / 2 + INTO_ARM_PX * d
                x0, y0 = int(round(cx - TILE / 2)), int(round(cy - TILE / 2))
                tiles = []
                for t in times:
                    _, img = reader.read_at_time(float(t), "bgr")
                    for poly in arena.zones.values():
                        cv2.polylines(img, [np.round(poly).astype(np.int32)], True, (0, 220, 220), 1, cv2.LINE_AA)
                    cv2.line(img, tuple(np.round(p).astype(int)), tuple(np.round(q).astype(int)), (0, 0, 255), 3,
                             cv2.LINE_AA)
                    pad = cv2.copyMakeBorder(img, TILE, TILE, TILE, TILE, cv2.BORDER_CONSTANT, value=(40, 40, 40))
                    tile = pad[y0 + TILE:y0 + 2 * TILE, x0 + TILE:x0 + 2 * TILE].copy()
                    cv2.putText(tile, f"{t - t0:+.1f}s", (4, TILE - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                                (255, 255, 255), 1, cv2.LINE_AA)
                    tiles.append(tile)
                head = np.full((26, TILE * len(tiles), 3), 0, np.uint8)
                cv2.putText(head, f"Strip {number}: arm {e['arm']} (red line = its entrance)", (6, 19),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
                rows.append(np.vstack([head, np.hstack(tiles)]))
                per_video[str(number)] = {"arm": e["arm"], "start_s": round(t0, 3), "stop_s": round(e["stop_s"], 3)}
                if len(rows) == STRIPS_PER_SHEET or number == len(events):
                    n_sheet = (number - 1) // STRIPS_PER_SHEET + 1
                    while len(rows) < STRIPS_PER_SHEET:
                        rows.append(np.zeros_like(rows[0]))
                    cv2.imwrite(str(sheets / f"sheet_{n_sheet:02d}.jpg"), np.vstack(rows),
                                [cv2.IMWRITE_JPEG_QUALITY, 90])
                    rows = []
        key[name] = per_video
        print(f"{name}: {len(events)} strips on {len(list(sheets.glob('*.jpg')))} sheets in {sheets}")
    (out / "key").mkdir(parents=True, exist_ok=True)
    (out / "key" / "key.json").write_text(json.dumps(key, indent=1))


def without_returns(seq: list[str]) -> list[str]:
    return [z for i, z in enumerate(seq) if i == 0 or z != seq[i - 1]]


def _pct(seq: list[str]) -> float | None:
    return round(100.0 * count_alternations(seq, 3) / (len(seq) - 2), 2) if len(seq) > 2 else None


def score(tracks_dir: Path, out: Path) -> None:
    key = json.loads((out / "key" / "key.json").read_text())
    summary = json.loads((tracks_dir / "summary.json").read_text(encoding="utf-8"))
    arena = owner_y_arena()
    report: dict[str, dict] = {}
    for video in VIDEOS:
        name = animal(video)
        path = out / f"labels_{name}.json"
        if not path.exists():
            continue
        labels = {k: str(v).upper() for k, v in json.loads(path.read_text()).items()}
        numbers = sorted(key[name], key=int)
        hand = [key[name][n]["arm"] for n in numbers if labels.get(n) == "Y"]
        unclear = [n for n in numbers if labels.get(n, "?") not in ("Y", "N")]
        tracks = load_tracks(tracks_dir / f"{video.stem}_tracks.h5")
        start = float(summary[video.name]["trial_start_s"])
        rows = {}
        for label, rule in RULES.items():
            r = compute_assay(tracks, arena, replace(y_maze_alternation(), zone_rule=rule), start_s=start)
            seq = list(r.texts["arm_sequence"])
            rows[label] = {"sequence": "".join(seq), "entries": len(seq), "alternation_pct": _pct(seq),
                           "differences_from_labels": edit_distance(hand, seq),
                           "alternation_pct_without_returns": _pct(without_returns(seq)),
                           "differences_without_returns": edit_distance(without_returns(hand), without_returns(seq))}
        report[name] = {
            "strips": len(numbers), "four_paws_in": len(hand), "not_in": sum(labels.get(n) == "N" for n in numbers),
            "unclear": len(unclear), "unclear_strips": unclear,
            "labels_sequence": "".join(hand), "labels_alternation_pct": _pct(hand),
            "labels_alternation_pct_without_returns": _pct(without_returns(hand)),
            "rules": rows,
        }
    (out / "report.json").write_text(json.dumps(report, indent=1))
    for name, v in report.items():
        print(f"{name}: {v['strips']} strips, {v['four_paws_in']} four paws in, {v['not_in']} not, "
              f"{v['unclear']} unclear; labels {v['labels_sequence']} -> {v['labels_alternation_pct']}%")
        for label, r in v["rules"].items():
            print(f"   {label:32s} entries {r['entries']:3d}  alternation {r['alternation_pct']}%  "
                  f"differences {r['differences_from_labels']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["make", "score"])
    ap.add_argument("--tracks", default="eval/out/ymaze")
    ap.add_argument("--out", default="eval/out/dense_ymaze")
    a = ap.parse_args()
    (make if a.step == "make" else score)(Path(a.tracks), Path(a.out))
