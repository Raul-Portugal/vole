"""Train a general top-view mouse pose model on the benchmark's sources (docs/PARITY.md, P0 and P2).

    uv run --extra train python eval/tools/parity/train_general.py --name NAME [--exclude dlc_openfield,trimouse]
        [--add labouesse,parenting] [--size s|m] [--steps 30000] [--batch 64]

Sources: TopViewMouse-5K (all 13 of its sources unless excluded) plus any of our DeepLabCut projects named in
``--add``. No frames are held out here: models are judged on the test sets of ``testsets.py`` with ``score.py``.
Writes ``eval/out/parity/models/<name>.onnx`` and its card.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from corpus import SKELETON, dlc_frames, mars_frames, pseudo_frames, tvm_frames  # noqa: E402

from vole.pose.labels import LabelStore  # noqa: E402
from vole.pose.train import TrainSettings, train_model  # noqa: E402

SIZES = {"s": (0.5, 0.33), "m": (0.75, 0.67), "l": (1.0, 1.0)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--exclude", default="", help="TopViewMouse-5K sources to leave out (ours or its names)")
    ap.add_argument("--no-tvm", action="store_true")
    ap.add_argument("--add", default="", help="our DeepLabCut projects to add: labouesse, parenting, chan, ...")
    ap.add_argument("--pseudo", default="", help="pseudo-labelled sets: bohacek_11235068, ...")
    ap.add_argument("--mars", type=int, default=0, help="this many MARS pictures (two mice each)")
    ap.add_argument("--size", default="s", choices=sorted(SIZES))
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--body-lengths", type=float, default=2.0, help="crop side in animal lengths (3 keeps the tail end)")
    ap.add_argument("--crop-size", type=int, default=256, help="crop side in pixels (384 with 3 lengths keeps 128 per length)")
    ap.add_argument("--condition", action="store_true",
                    help="the network also sees this animal's and the others' bodies as ellipses (P5)")
    ap.add_argument("--init-from", default=None, help="start from this trained model's .pt")
    a = ap.parse_args()
    frames = [] if a.no_tvm else tvm_frames(exclude=tuple(x for x in a.exclude.split(",") if x))
    for src in (x for x in a.add.split(",") if x):
        frames += dlc_frames(src)
    for name in (x for x in a.pseudo.split(",") if x):
        frames += pseudo_frames(name)
    if a.mars:
        frames += mars_frames(a.mars)
    store = LabelStore(SKELETON, frames)
    by = Counter(f.group.split(":")[0] if not f.group.startswith("tvm:") else f.group for f in frames)
    # one recording in pseudo sets, one source otherwise: medians of length per group stay meaningful
    print(f"{len(frames)} animals: {dict(by)}", flush=True)
    widen, deepen = SIZES[a.size]
    st = TrainSettings(steps=a.steps, batch=a.batch, learning_rate=a.lr, seed=a.seed, held_out_groups=[],
                       widen=widen, deepen=deepen, length_from="frame", threads=a.threads,
                       warmup=min(1000, a.steps // 20), body_lengths=a.body_lengths,
                       crop_size=a.crop_size, condition=a.condition, init_from=a.init_from)
    out = REPO / "eval" / "out" / "parity" / "models"
    r = train_model(store, out, a.name, st, progress=lambda s, n, loss: print(f"step {s}/{n} loss {loss:.3f}",
                                                                             flush=True) if s % 500 == 1 else None)
    r.card["sources"] = dict(by)
    r.card["excluded"] = a.exclude
    r.card["data_licence"] = ("trained partly on TopViewMouse-5K (academic, non-commercial); "
                              "non-commercial use only") if not a.no_tvm else "see sources"
    r.card_path.write_text(json.dumps(r.card, indent=1), encoding="utf-8")
    print(json.dumps(r.card["trained"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
