"""P-bar 4: processor speed of the shipped general pose model, bare crops and a whole real video.

    uv run python eval/tools/parity/speed_pose.py   (idle machine; needs 20261012/ and eval/out/epm/ from epm_real.py)

The model runs on the processor only (ONNX Runtime, default threads), as on a computer without a graphics card.
Writes eval/results/parity/speed_general.json.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))

VIDEO = "EPM_MIR369_2025-11-20_14-03-12"


def main() -> int:
    from vole.pose.run import PoseModel, run_pose
    from vole.tracks.io import load_tracks

    m = PoseModel.load(REPO / "src/vole/pose/models/general_mouse_topview.onnx", gpu=False)
    crops = np.random.default_rng(0).integers(0, 255, (16, m.crop_size, m.crop_size), dtype=np.uint8)
    m.predict_crops(crops)
    t, n = time.perf_counter(), 0
    while time.perf_counter() - t < 20:
        m.predict_crops(crops)
        n += len(crops)
    crops_s = n / (time.perf_counter() - t)
    tracks = load_tracks(REPO / "eval/out/epm" / f"{VIDEO}_tracks.h5")
    t = time.perf_counter()
    run_pose(m, REPO / "20261012/epm" / f"{VIDEO}.mp4", tracks)
    dt = time.perf_counter() - t
    found = int(np.isfinite(tracks.position[:, 0, 0, 0]).sum())
    out = {"model": "general_mouse_topview", "points": len(m.skeleton.points), "device": "cpu",
           "crops_per_s_batch16": round(crops_s), "video": VIDEO, "video_frames": tracks.n_frames,
           "frames_with_animal": found, "video_s": round(dt, 1), "video_frames_per_s": round(tracks.n_frames / dt)}
    print(json.dumps(out, indent=1))
    (REPO / "eval/results/parity/speed_general.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
