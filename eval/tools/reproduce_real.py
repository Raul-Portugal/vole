"""Run a stored run record again on a real video and check that nothing differs.

    uv run python eval/tools/reproduce_real.py [--dir eval/out/epm] [--video NAME.mp4]

Needs the output of ``eval/tools/epm_real.py`` in ``--dir`` (the run record and the track file of
the video). Tracks the video again from the record alone, then compares every position, every
frame state and every measure with the stored run. Writes ``reproduce_check.json`` into
``--dir`` and exits with an error if anything differs.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from vole.arena import Arena
from vole.measures import AssayDefinition
from vole.pipeline import measure, reproduce
from vole.tracks import load_tracks


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="eval/out/epm")
    ap.add_argument("--video", default=None, help="file name in 20261012/epm (default: the first)")
    args = ap.parse_args()
    out = Path(args.dir)
    videos = sorted(Path("20261012/epm").glob("*.mp4"))
    video = next((v for v in videos if v.name == args.video), videos[0]) if videos else None
    if video is None:
        print("no sample videos in 20261012/epm")
        return 2
    record = json.loads((out / f"{video.stem}_run.json").read_text(encoding="utf-8"))
    stored = load_tracks(out / f"{video.stem}_tracks.h5")
    first = measure(video, stored, Arena.from_dict(record["arena"]), AssayDefinition.from_dict(record["assay"]),
                    start_s=record["analysis"]["start_s"], duration_s=record["analysis"]["duration_s"])
    t0 = time.perf_counter()
    again = reproduce(video, record)
    elapsed = time.perf_counter() - t0
    same_position = bool(np.array_equal(again.tracks.position, stored.position, equal_nan=True))
    same_state = bool(np.array_equal(again.tracks.state, stored.state))
    different = {}
    for key, value in first.result.values.items():
        other = again.result.values[key]
        if not ((math.isnan(value) and math.isnan(other)) or value == other):
            different[key] = [value, other]
    report = {
        "video": video.name, "frames": int(stored.n_frames), "seconds_to_run_again": round(elapsed, 1),
        "positions_identical": same_position, "states_identical": same_state,
        "measures_compared": len(first.result.values), "measures_different": different,
        "record_revision": record.get("code_revision"), "revision_now": again.record.get("code_revision"),
    }
    (out / "reproduce_check.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))
    return 0 if same_position and same_state and not different else 1


if __name__ == "__main__":
    sys.exit(main())
