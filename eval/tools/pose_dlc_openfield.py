"""Train Vole's pose model on the DeepLabCut open-field labels (CC-BY 4.0, Zenodo 4008504) with the
milestone 0 split (mice m4 and m8 held out) and record the held-out error.

    uv run --extra train python eval/tools/pose_dlc_openfield.py [--steps 2000] [--out eval/out/pose_of]

Compare with DeepLabCut's published 3.09 px (Mathis et al. 2018, random frame split; ours holds out
whole mice) and with the feasibility spike's 3.0-3.7 px. The result is copied to eval/results/pose/.
"""

from __future__ import annotations

import argparse
import glob
import json
import shutil
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from vole.pose.labels import from_dlc_labels  # noqa: E402
from vole.pose.train import TrainSettings, train_model  # noqa: E402

P = REPO / "eval" / "data" / "dlc-openfield" / "openfield-Pranav-2018-08-20"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--out", default=str(REPO / "eval" / "out" / "pose_of"))
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    store = from_dlc_labels(sorted(glob.glob(str(P / "labeled-data" / "*" / "CollectedData_*.csv"))), P)
    t0 = time.time()
    r = train_model(store, a.out, "dlc_openfield",
                    TrainSettings(steps=a.steps, device=a.device, held_out_groups=["m4s1", "m8s1"]),
                    progress=lambda s, n, loss: print(f"step {s}/{n} loss {loss:.3f}", flush=True)
                    if s % 200 == 1 else None)
    print(json.dumps(r.card["held_out_error"], indent=1))
    print(f"total {time.time() - t0:.0f} s")
    dst = REPO / "eval" / "results" / "pose"
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy(r.card_path, dst / f"dlc_openfield_{a.steps}steps_card.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
