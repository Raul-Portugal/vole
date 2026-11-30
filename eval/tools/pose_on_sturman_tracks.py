"""Run Vole's general pose model over Sturman's labelled videos, starting from stored fast-tracker tracks.

    uv run python eval/tools/pose_on_sturman_tracks.py --test oft|epm [--jobs 2] [--model M.onnx --out DIR]

Reads eval/out/sturman_<test>_b1/<video>.vole-tracks.nc, writes eval/out/sturman_<test>_pose/. Only the
videos with rater labels (20 open field, 5 plus maze). For the behaviour classifiers' pose tier.
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def one(args: tuple[str, str, str | None, str | None]) -> str:
    test, vid, model_path, out_dir = args
    from vole.pose.general import general_model_path
    from vole.pose.run import PoseModel, run_pose
    from vole.tracks import load_tracks, save_tracks

    out = Path(out_dir or f"eval/out/sturman_{test}_pose") / f"{vid}.vole-tracks.nc"
    if out.exists():
        return f"{vid} exists"
    started = time.monotonic()
    model = PoseModel.load(model_path or general_model_path(), threads=4)
    tracks = load_tracks(Path(f"eval/out/sturman_{test}_b1") / f"{vid}.vole-tracks.nc")
    posed = run_pose(model, Path("eval/data/sturman") / f"{vid}.mp4", tracks)
    save_tracks(posed, out)
    return f"{vid} {time.monotonic() - started:.0f} s"


def main() -> int:
    from behaviour_sturman import load_labels

    ap = argparse.ArgumentParser()
    ap.add_argument("--test", choices=("oft", "epm"), required=True)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--model", default=None, help="a pose model (default: the installed general model)")
    ap.add_argument("--out", default=None, help="output folder (default eval/out/sturman_<test>_pose)")
    args = ap.parse_args()
    Path(args.out or f"eval/out/sturman_{args.test}_pose").mkdir(parents=True, exist_ok=True)
    vids = sorted(load_labels(args.test))
    with ProcessPoolExecutor(args.jobs) as pool:
        for line in pool.map(one, [(args.test, v, args.model, args.out) for v in vids]):
            print(line, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
