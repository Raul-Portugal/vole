"""D4: movement inside the animal's own picture (``vole.behaviour.picture``) on Sturman's labelled videos.

    uv run python eval/tools/picture_signals_sturman.py [--jobs 3]

Reads the tracks with the general pose model's points (``eval/out/sturman_<test>_pose``), adds the ``motion_<region>``
signals from the video and writes ``eval/out/sturman_<test>_pic``; then
``behaviour_classify_sturman.py --parts lovo --source pic`` compares the classifiers with and without them.
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def one(args: tuple[str, str]) -> str:
    test, vid = args
    from vole.behaviour.picture import with_picture_signals
    from vole.tracks import load_tracks, save_tracks

    out = Path(f"eval/out/sturman_{test}_pic") / f"{vid}.vole-tracks.nc"
    if out.exists():
        return f"{vid} exists"
    t0 = time.monotonic()
    tr = load_tracks(Path(f"eval/out/sturman_{test}_pose") / f"{vid}.vole-tracks.nc")
    save_tracks(with_picture_signals(tr, Path("eval/data/sturman") / f"{vid}.mp4"), out)
    return f"{vid} {time.monotonic() - t0:.0f} s"


def main() -> int:
    from behaviour_sturman import load_labels

    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args()
    todo = []
    for test in ("oft", "epm"):
        Path(f"eval/out/sturman_{test}_pic").mkdir(parents=True, exist_ok=True)
        todo += [(test, v) for v in sorted(load_labels(test))]
    with ProcessPoolExecutor(a.jobs) as pool:
        for line in pool.map(one, todo):
            print(line, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
