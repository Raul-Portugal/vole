"""P0, zero-shot: Vole's general models against SuperAnimal-TopViewMouse on labelled sets (docs/PARITY.md).

    uv run --extra train python eval/tools/parity/bench_zero_shot.py --vole NAME=MODEL.onnx[,NAME2=...]
        [--sets labouesse,parenting_adult,dlc_openfield,trimouse] [--superanimal] [--reuse]

For every test set (``testsets.py``): each Vole model is run with crops placed from the labels; SuperAnimal (run in
the DeepLabCut evaluation environment, ``eval/envs/dlc``, ``sa_images.py``) is run twice, with its own detector (how
users run it) and on the same boxes Vole gets. Scores go to ``eval/out/parity/zero_shot/`` and a table to
``eval/results/parity/zero_shot.json``.

Which numbers are zero-shot: SuperAnimal's released weights were trained on TopViewMouse-5K, which contains the DLC
open field and TriMouse, so on those two sets its *released* weights are not zero-shot; the SuperAnimal paper's
own held-out figures are quoted beside (DLC open field 4.88 px, 95.2 mAP; TriMouse 9.01 px, 76.1 mAP; HRNet-w32).
Labouesse and Parenting are outside TopViewMouse-5K: zero-shot for SuperAnimal; for a Vole model only if it was not
trained with ``--add`` of them (the model card's ``sources`` says).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from score import score  # noqa: E402

TS = REPO / "eval" / "out" / "parity" / "testsets"
OUT = REPO / "eval" / "out" / "parity" / "zero_shot"
DLC_PY = REPO / "eval" / "envs" / "dlc" / "Scripts" / "python.exe"
PUBLISHED = {"dlc_openfield": {"mean_px": 4.88, "mAP": 95.2}, "trimouse": {"mean_px": 9.01, "mAP": 76.1}}


def run(cmd: list[str]) -> None:
    print(" ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vole", default="", help="NAME=MODEL.onnx,...")
    ap.add_argument("--sets", default="labouesse,parenting_adult,dlc_openfield,trimouse")
    ap.add_argument("--superanimal", action="store_true")
    ap.add_argument("--sa-model", default="hrnet_w32")
    ap.add_argument("--reuse", action="store_true", help="keep predictions already made")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    models = dict(kv.split("=", 1) for kv in a.vole.split(",") if kv)
    table_path = REPO / "eval" / "results" / "parity" / "zero_shot.json"
    table = json.loads(table_path.read_text(encoding="utf-8")) if table_path.exists() else {}
    for s in a.sets.split(","):
        ts_path = TS / f"{s}.json"
        ts = json.loads(ts_path.read_text(encoding="utf-8"))
        row = table.setdefault(s, {"pictures": len(ts["images"]), "animals": sum(len(i["animals"]) for i in ts["images"]),
                                   "points": ts["points"]})
        boxes = OUT / f"{s}_boxes.json"
        for name, onnx in models.items():
            pred = OUT / f"{s}__{name}.json"
            if not (a.reuse and pred.exists()):
                run([sys.executable, HERE / "vole_images.py", onnx, ts_path, pred, "--boxes", boxes])
            r = score(ts, json.loads(pred.read_text(encoding="utf-8")))
            (OUT / f"{s}__{name}_score.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
            row[f"vole:{name}"] = {"all": r["all"], "points": {k: v.get("mean_px") for k, v in r["points"].items()},
                                   "missed": r["missed_animals"]}
        if a.superanimal:
            if not boxes.exists() and models:
                raise SystemExit("run a Vole model first: it writes the boxes SuperAnimal is given")
            for mode, extra in (("own_detector", []), ("same_boxes", ["--boxes", boxes])):
                pred = OUT / f"{s}__superanimal_{a.sa_model}_{mode}.json"
                if not (a.reuse and pred.exists()):
                    run([DLC_PY, HERE / "sa_images.py", "--images", TS / f"{s}_images.txt", "--out", pred,
                         "--model", a.sa_model, *extra])
                r = score(ts, json.loads(pred.read_text(encoding="utf-8")))
                (OUT / f"{s}__superanimal_{a.sa_model}_{mode}_score.json").write_text(json.dumps(r, indent=1),
                                                                                       encoding="utf-8")
                row[f"superanimal_{a.sa_model}:{mode}"] = {
                    "all": r["all"], "points": {k: v.get("mean_px") for k, v in r["points"].items()},
                    "missed": r["missed_animals"]}
        if s in PUBLISHED:
            row["superanimal_paper_held_out"] = PUBLISHED[s]
    table_path.parent.mkdir(parents=True, exist_ok=True)
    table_path.write_text(json.dumps(table, indent=1), encoding="utf-8")
    for s in a.sets.split(","):
        print(s)
        for k, v in table[s].items():
            if isinstance(v, dict) and "all" in v:
                al = v["all"]
                print(f"  {k:45s} mean {al.get('mean_px')} px  median {al.get('median_px')}  "
                      f"pck10 {al.get('pck10')}  missed {v['missed']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
