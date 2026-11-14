"""Blind check of the order of arm entries on the owner's Y-maze videos.

Step 1 (``make``): one picture per second of each test, in time order, on numbered contact
sheets with the arena's outline drawn (the outline is the user's arena, not tracker output) and
NO tracking overlay; a key file is kept apart from the sheets.
Step 2: a labeller who has not seen the tracker's output writes, per video,
``labels_<animal>.json``: ``{"<number>": "A" | "B" | "C" | "M" | "?"}``: the arm that holds the
middle of the animal's body, M for the triangle between the arms, ? if it cannot be told.
Step 3 (``score``): the order of arm entries that follows from the labels against the
software's, and the zone on each labelled picture against the zone of the tracked body centre.

    uv run python eval/tools/blind_arm_sequence.py make  --tracks eval/out/ymaze --out eval/out/blind_ymaze
    uv run python eval/tools/blind_arm_sequence.py score --tracks eval/out/ymaze --out eval/out/blind_ymaze

One picture per second cannot see a visit shorter than a second, so a difference between the two
orders is a place to look at, not yet an error of either.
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

CROP = (170, 0, 1100, 720)  # x0, y0, x1, y1: the maze
SCALE = 0.34
COLS, ROWS = 5, 4
STEP_S, DURATION_S = 1.0, 480.0
LETTER = {"arm_a": "A", "arm_b": "B", "arm_c": "C", "centre": "M"}


def animal(video: Path) -> str:
    return video.stem.split("_")[1]


def make(tracks_dir: Path, out: Path) -> None:
    arena = owner_y_arena()
    summary = json.loads((tracks_dir / "summary.json").read_text(encoding="utf-8"))
    x0, y0, x1, y1 = CROP
    key: dict[str, dict] = {}
    for video in VIDEOS:
        start = float(summary[video.name]["trial_start_s"])
        sheets = out / "sheets" / animal(video)
        sheets.mkdir(parents=True, exist_ok=True)
        tiles, per_video = [], {}
        with VideoReader(video) as reader:
            times = start + np.arange(0.0, DURATION_S, STEP_S)
            for number, t in enumerate(times, start=1):
                frame, img = reader.read_at_time(float(t), "bgr")
                for poly in arena.zones.values():
                    cv2.polylines(img, [np.round(poly).astype(np.int32)], True, (0, 255, 255), 1, cv2.LINE_AA)
                tile = cv2.resize(img[y0:y1, x0:x1], None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
                cv2.rectangle(tile, (0, 0), (52, 22), (0, 0, 0), -1)
                cv2.putText(tile, str(number), (4, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
                tiles.append(tile)
                per_video[str(number)] = {"frame": int(frame), "time_s": round(float(t), 3)}
                if len(tiles) == COLS * ROWS or number == len(times):
                    while len(tiles) < COLS * ROWS:
                        tiles.append(np.zeros_like(tiles[0]))
                    rows = [np.hstack(tiles[r * COLS:(r + 1) * COLS]) for r in range(ROWS)]
                    n_sheet = (number - 1) // (COLS * ROWS) + 1
                    cv2.imwrite(str(sheets / f"sheet_{n_sheet:02d}.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 92])
                    tiles = []
        key[animal(video)] = per_video
        print(f"{animal(video)}: {len(per_video)} pictures on {len(list(sheets.glob('*.jpg')))} sheets in {sheets}")
    (out / "key").mkdir(exist_ok=True)
    (out / "key" / "key.json").write_text(json.dumps(key, indent=1))


def sequence_from_labels(labels: list[str]) -> list[str]:
    """Arm entries from one label per second: an arm label that follows a different label is an
    entry; "?" is skipped; the first label is where the animal was, not an entry."""
    out: list[str] = []
    previous = None
    for lab in labels:
        if lab == "?":
            continue
        if previous is not None and lab != previous and lab in "ABC":
            out.append(lab)
        previous = lab
    return out


def without_returns(seq: list[str]) -> list[str]:
    """The order of entries with returns into the arm just left taken out."""
    return [z for i, z in enumerate(seq) if i == 0 or z != seq[i - 1]]


def _pct(seq: list[str]) -> float | None:
    return round(100.0 * count_alternations(seq, 3) / (len(seq) - 2), 2) if len(seq) > 2 else None


def score(tracks_dir: Path, out: Path) -> None:
    key = json.loads((out / "key" / "key.json").read_text())
    arena = owner_y_arena()
    report: dict[str, dict] = {}
    for video in VIDEOS:
        name = animal(video)
        path = out / f"labels_{name}.json"
        if not path.exists():
            continue
        labels = json.loads(path.read_text())
        tracks = load_tracks(tracks_dir / f"{video.stem}_tracks.h5")
        numbers = sorted(key[name], key=int)
        hand = [str(labels.get(n, "?")).upper() for n in numbers]
        hand_seq = sequence_from_labels(hand)
        rows: dict[str, dict] = {}
        for label, rule in (("default rule (2 cm depth)", ZoneRule()), ("no depth", ZoneRule(entry_depth_cm=0.0))):
            r = compute_assay(tracks, arena, replace(y_maze_alternation(), zone_rule=rule))
            seq = list(r.texts["arm_sequence"])
            # the software's zones read once a second, as the labeller saw them
            occ = r.occupancy
            at = [LETTER.get(occ.zone_name(key[name][n]["frame"]) or "", "?") for n in numbers]
            sampled = sequence_from_labels(at)
            rows[label] = {
                "software_sequence": "".join(seq), "software_alternation_pct": _pct(seq),
                "differences_from_labels": edit_distance(hand_seq, seq),
                "differences_with_same_arm_returns_left_out": edit_distance(without_returns(hand_seq),
                                                                            without_returns(seq)),
                "software_alternation_pct_without_returns": _pct(without_returns(seq)),
                "software_read_once_a_second": "".join(sampled),
                "differences_from_labels_once_a_second": edit_distance(hand_seq, sampled),
            }
        occ0 = assign_zones(tracks, arena, ZoneRule(entry_depth_cm=0.0))
        xy = tracks.point("body_centre")
        clear = agree = lost = 0
        disagreements = []
        for n, lab in zip(numbers, hand, strict=True):
            i = key[name][n]["frame"]
            if lab == "?":
                continue
            if not np.isfinite(xy[i, 0]):
                lost += 1
                continue
            got = LETTER.get(occ0.zone_name(i) or "", "?")
            clear += 1
            if got == lab:
                agree += 1
            else:
                border = min(abs(float(arena.signed_distance(z, xy[i][None])[0])) for z in arena.zone_names)
                disagreements.append({"n": n, "label": lab, "tracker": got, "px_to_border": round(border, 1)})
        report[name] = {
            "pictures": len(numbers), "labelled_unclear": hand.count("?"), "tracker_had_no_position": lost,
            "labels_sequence": "".join(hand_seq), "labels_entries": len(hand_seq),
            "labels_alternation_pct": _pct(hand_seq),
            "labels_sequence_without_returns": "".join(without_returns(hand_seq)),
            "labels_alternation_pct_without_returns": _pct(without_returns(hand_seq)),
            **rows,
            "same_zone_on_clear_pictures": f"{agree} of {clear}",
            "zone_agreement": round(agree / clear, 4) if clear else None,
            "disagreements_px_to_border": sorted(d["px_to_border"] for d in disagreements),
            "disagreements": disagreements,
        }
    (out / "report.json").write_text(json.dumps(report, indent=1))
    brief = {k: {kk: vv for kk, vv in v.items() if kk != "disagreements"} for k, v in report.items()}
    print(json.dumps(brief, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["make", "score"])
    ap.add_argument("--tracks", default="eval/out/ymaze")
    ap.add_argument("--out", default="eval/out/blind_ymaze")
    a = ap.parse_args()
    (make if a.step == "make" else score)(Path(a.tracks), Path(a.out))
