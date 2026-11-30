"""Install a general model trained by ``train_general.py`` as Vole's shipped general model (docs/PARITY.md, P2).

    uv run --extra train python eval/tools/parity/ship_general.py eval/out/parity/models/c_all_s.pt [--check-only]

The training skeleton has TopViewMouse-5K's 27 points, but most sources label only some of them. The shipped
model keeps the 11 points labelled in at least 7 sources (Sturman's 11 body points, in TopViewMouse names);
its last layer is cut to those points, so the network is the same apart from the dropped heatmaps. The tail
end is left out on purpose: a crop two body lengths wide cuts it off (measured: 44-72 px error).

Writes the ONNX file and its card into ``src/vole/pose/models/`` (``vole.pose.general.install``) after checking
that the cut model gives the full model's heatmaps for the kept points.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))

UNSEEN = ["labouesse", "parenting_adult"]  # labs model B (same recipe, fewer sources) never saw
KEEP = ["nose", "head_midpoint", "neck", "left_ear", "right_ear", "mouse_center", "left_midside", "right_midside",
        "left_hip", "right_hip", "tail_base"]


def measured_error(reference: str) -> dict:
    """Error of ``reference`` (a model trained the same way without these labs) on labs it never saw, on the
    kept points only (``bench_zero_shot.py``'s predictions)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from score import score

    out = {"basis": f"model {reference}, trained the same way without these labs, on labs it never saw "
                    "(docs/PARITY.md section 10)", "labs": {}}
    for lab in UNSEEN:
        ts = json.loads((REPO / "eval/out/parity/testsets" / f"{lab}.json").read_text(encoding="utf-8"))
        pred = json.loads((REPO / "eval/out/parity/zero_shot" / f"{lab}__{reference}.json").read_text(encoding="utf-8"))
        drop = {n: f"_dropped_{n}" for n in pred["keypoints"] if n not in KEEP}
        r = score(ts, pred, drop)
        out["labs"][lab] = {"points": r["points_compared"], **r["all"], "nose": r["points"]["nose"]}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("pt")
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--reference", default="b_tvm_pseudo_mars_s", help="model whose unseen-lab error is reported")
    a = ap.parse_args()
    import onnxruntime as ort
    import torch

    from vole.pose.general import install
    from vole.pose.labels import Skeleton
    from vole.pose.network import PoseNet
    from vole.pose.train import export_onnx

    pt = Path(a.pt)
    card = json.loads(pt.with_suffix(".json").read_text(encoding="utf-8"))
    saved = torch.load(pt, map_location="cpu", weights_only=True)
    arch, points = dict(saved["architecture"]), list(saved["points"])
    idx = [points.index(p) for p in KEEP]
    full = PoseNet(k=len(points), **arch).eval()
    full.load_state_dict(saved["state_dict"])
    cut = PoseNet(k=len(KEEP), **arch).eval()
    sd = dict(saved["state_dict"])
    sd["out.weight"], sd["out.bias"] = sd["out.weight"][idx], sd["out.bias"][idx]
    cut.load_state_dict(sd)
    size = int(card.get("crop", {}).get("size", 256))
    x = torch.from_numpy((np.random.default_rng(0).random((4, 1, size, size)) * 255).astype(np.float32))
    with torch.no_grad():
        diff = float((full(x)[:, idx] - cut(x)).abs().max())
    print(f"cut model against full model, kept points: largest difference {diff:.2e}")
    assert diff < 1e-5

    sk = Skeleton.from_json(card["skeleton"])
    new_sk = Skeleton(f"mouse_topview_{len(KEEP)}", list(KEEP),
                      [p for p in sk.pairs if p[0] in KEEP and p[1] in KEEP], sk.length,
                      {k: v for k, v in sk.standard.items() if v in KEEP})
    trained = dict(card["trained"])
    trained.pop("recordings", None)
    new_card = {**card, "skeleton": new_sk.to_json(), "trained": trained,
                "points_kept_from": {"model": pt.stem, "points": len(points),
                                     "rule": "points labelled in at least 7 of the training sources"},
                "measured_error": measured_error(a.reference)}
    print(json.dumps(new_card["measured_error"])[:600])
    with tempfile.TemporaryDirectory() as tmp:
        onnx_path = Path(tmp) / "general.onnx"
        export_onnx(cut, onnx_path, size)
        s = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        got = s.run(None, {"crop": x.numpy()})[0]
        with torch.no_grad():
            ref = cut(x).numpy()
        d = float(np.abs(got - ref).max())
        print(f"ONNX against PyTorch: largest difference {d:.2e}")
        assert d < 1e-3 * max(float(np.abs(ref).max()), 1e-6)
        if a.check_only:
            return 0
        dst = install(onnx_path, new_card)
    # its weights beside it, cut the same way: "adapt to these videos" trains further from them (only where
    # the training add-on is installed; the packaged build does not carry them)
    torch.save({"state_dict": cut.state_dict(), "points": list(KEEP), "architecture": arch}, dst.with_suffix(".pt"))
    print("installed", dst, "and", dst.with_suffix(".pt").name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
