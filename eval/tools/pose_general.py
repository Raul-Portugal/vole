"""A pose model trained on several labs' hand-labelled frames, tested on held-out mice of each and on
another lab's set-up.

    uv run --extra train python eval/tools/pose_general.py [--steps 2000]
    uv run python eval/tools/pose_transfer_sturman.py eval/out/pose_general/general_2lab.onnx

Sources (both CC BY 4.0): the DeepLabCut open-field labels (Mathis et al. 2018, Zenodo 4008504; mice m4
and m8 held out) and Labouesse et al. 2022 (Zenodo 6448595, extracted to
eval/data/labouesse_dlc/extracted; every 6th labelled video held out) and the Chan lab's open-field labels
(Zenodo 4556331, CC BY 4.0, tethered mice, extracted to eval/data/chan_dlc; every 6th video held out). Skeleton: nose, ears, body centre,
tail base (the open-field set has no body centre: those labels are simply absent). Writes the model card
with the held-out error per source to eval/results/pose/.
"""

from __future__ import annotations

import argparse
import glob
import json
import shutil
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from vole.pose.labels import PRESETS, from_dlc_labels, merge, relabel  # noqa: E402
from vole.pose.train import TrainSettings, evaluate_held_out, group_lengths, train_model  # noqa: E402

OF = REPO / "eval" / "data" / "dlc-openfield" / "openfield-Pranav-2018-08-20"
LAB = REPO / "eval" / "data" / "labouesse_dlc" / "extracted"
CHAN = REPO / "eval" / "data" / "chan_dlc"


def chan_recording(group: str) -> str:
    """The recording a Chan-lab folder comes from: several folders are clips of one trial (``trial_319`` and
    ``trial_319_22-23``) or the same trial spelt with spaces, so they must be held out together."""
    import re

    g = group.removeprefix("chan_").replace(" ", "_")
    g = re.sub(r"_\d+-\d+b?$", "", g)
    m = re.search(r"trial_(\d+)", g, re.IGNORECASE)
    return f"trial_{m.group(1)}" if m else g


def chan_held_out(chan) -> list[str]:  # noqa: ANN001
    """All folders of every 6th of the Chan lab's recordings (prefixed ``chan_``)."""
    groups = sorted({f.group for f in chan.frames})
    held = set(sorted({chan_recording(g) for g in groups})[::6])
    return [g for g in groups if chan_recording(g) in held]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--out", default=str(REPO / "eval" / "out" / "pose_general"))
    ap.add_argument("--install", action="store_true", help="install the model as Vole's general model")
    ap.add_argument("--labs", default="dlc,lab,chan", help="label sources: dlc, lab (Labouesse), chan (Chan lab)")
    ap.add_argument("--name", default=None)
    ap.add_argument("--chan-points", default="nose,tail_base",
                    help="the Chan lab's points to train on: its ears sit near the shoulders (head caps) and its "
                         "centre elsewhere than the other labs', so by default only nose and tail base")
    a = ap.parse_args()
    labs = a.labs.split(",")
    name = a.name or f"general_{len(labs)}lab"
    sk = PRESETS["mouse_5"]
    of = relabel(from_dlc_labels(sorted(glob.glob(str(OF / "labeled-data" / "*" / "CollectedData_*.csv"))), OF), sk)
    lab_csvs = sorted(glob.glob(str(LAB / "labeled-data" / "*" / "CollectedData_*.csv")))
    lab = relabel(from_dlc_labels(lab_csvs, LAB), sk)
    for f in of.frames:
        f.group = "dlc_" + f.group
    for f in lab.frames:
        f.group = "lab_" + f.group
    lab_groups = sorted({f.group for f in lab.frames})
    held = ["dlc_m4s1", "dlc_m8s1"] + lab_groups[::6]
    stores = {"dlc": of, "lab": lab}
    if "chan" in labs:
        chan = relabel(from_dlc_labels(sorted(glob.glob(str(CHAN / "labeled-data" / "*" / "CollectedData_*.csv"))),
                                       CHAN), sk)
        keep = set(a.chan_points.split(","))
        for f in chan.frames:
            f.group = "chan_" + f.group
            for k, p in enumerate(sk.points):
                if p not in keep:
                    f.xy[k] = np.nan
        held += chan_held_out(chan)
        stores["chan"] = chan
    store = merge([stores[k] for k in labs])
    print({k: len(v.frames) for k, v in stores.items() if k in labs}, f"frames; held out {held}", flush=True)
    r = train_model(store, a.out, name, TrainSettings(steps=a.steps, held_out_groups=held),
                    progress=lambda s, n, loss: print(f"step {s}/{n} loss {loss:.3f}", flush=True)
                    if s % 200 == 1 else None)
    lengths = group_lengths(store)
    by_source = {}
    for src in [k + "_" for k in labs]:
        idx = [i for i, f in enumerate(store.frames) if f.group in held and f.group.startswith(src)
               and sum(1 for p in f.xy if p[0] == p[0]) >= 2]
        by_source[src.rstrip("_")] = evaluate_held_out(r.model, store, idx, lengths, 0)
    r.card["held_out_by_source"] = by_source
    r.card_path.write_text(json.dumps(r.card, indent=1), encoding="utf-8")
    print(json.dumps({k: v["all"] for k, v in by_source.items()}, indent=1))
    dst = REPO / "eval" / "results" / "pose"
    shutil.copy(r.card_path, dst / f"{name}_{a.steps}steps_card.json")
    if a.install:
        from vole.pose.general import install

        print("installed as", install(r.onnx_path, r.card))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
