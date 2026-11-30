"""SuperAnimal-TopViewMouse zero-shot on a list of images (evaluation only).

Run with the DeepLabCut environment, not Vole's:

    eval/envs/dlc/Scripts/python.exe eval/tools/parity/sa_images.py \
        --images LIST.txt --out OUT.json [--model hrnet_w32|resnet_50] \
        [--detector fasterrcnn_resnet50_fpn_v2|fasterrcnn_mobilenet_v3_large_fpn]

LIST.txt holds one absolute image path per line. OUT.json:
    {"model", "detector", "keypoints": [27 names],
     "images": {path: [{"score": detection score, "points": [[x, y, conf], ...]}, ...]}}
animals best detection first, coordinates in original image pixels.

SuperAnimal models are used here for academic, non-commercial comparison only.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

SUPER_ANIMAL = "superanimal_topviewmouse"


def run_superanimal(
    image_paths: list[str],
    model: str = "hrnet_w32",
    detector: str = "fasterrcnn_resnet50_fpn_v2",
    max_individuals: int = 3,
    bbox_threshold: float = 0.1,
    device: str = "cuda",
    batch_size: int = 16,
    detector_batch_size: int = 4,
    snapshot_path: str | None = None,
    detector_path: str | None = None,
    model_config=None,
    given_boxes: dict[str, list[list[float]]] | None = None,
    timing: dict | None = None,
) -> tuple[list[str], dict[str, list[dict]]]:
    """Detector then pose model over the images; returns (keypoint names, per image animals).

    With ``given_boxes`` ({path: [[x1, y1, x2, y2], ...]}) the detector is skipped and the
    top-down pose model runs on exactly those boxes; one animal per box, in order, score 1.0.
    """
    import deeplabcut.pose_estimation_pytorch.modelzoo as modelzoo
    import numpy as np
    from deeplabcut.pose_estimation_pytorch.apis.utils import (
        get_detector_inference_runner,
        get_pose_inference_runner,
    )
    from deeplabcut.pose_estimation_pytorch.config.pose import PoseConfig

    if model_config is None:
        cfg = PoseConfig.build_for_superanimal_inference(
            SUPER_ANIMAL, model_name=model, detector_name=detector,
            max_individuals=max_individuals, device=device,
        )
    else:
        cfg = PoseConfig.from_any(model_config)
    cfg["metadata"]["individuals"] = [f"animal{i}" for i in range(max_individuals)]
    if cfg.get("detector") is not None:
        cfg["detector"]["model"]["box_score_thresh"] = bbox_threshold
    if snapshot_path is None:
        snapshot_path = modelzoo.get_super_animal_snapshot_path(dataset=SUPER_ANIMAL, model_name=model)
    if detector_path is None:
        detector_path = modelzoo.get_super_animal_snapshot_path(dataset=SUPER_ANIMAL, model_name=detector)

    t_load = time.perf_counter()
    det = None
    if given_boxes is None:
        det = get_detector_inference_runner(
            model_config=cfg, snapshot_path=detector_path, device=device,
            max_individuals=max_individuals, batch_size=detector_batch_size,
        )
    else:
        max_individuals = max([len(v) for v in given_boxes.values()] + [1])
    pose = get_pose_inference_runner(
        model_config=cfg, snapshot_path=snapshot_path, device=device,
        max_individuals=max_individuals, batch_size=batch_size,
    )
    names = list(cfg["metadata"]["bodyparts"])
    t_run = time.perf_counter()
    if given_boxes is not None:
        boxes = []
        for p in image_paths:
            b = np.asarray(given_boxes.get(p, []), dtype=np.float32).reshape(-1, 4)
            xywh = np.stack([b[:, 0], b[:, 1], b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]], axis=1)
            boxes.append({"bboxes": xywh, "bbox_scores": np.ones(len(b), dtype=np.float32)})
        preds = pose.inference(list(zip(image_paths, boxes, strict=True)))
        out = {}
        for p, b, pr in zip(image_paths, boxes, preds, strict=True):
            kp = pr.get("bodyparts")
            n = len(b["bboxes"])
            out[p] = [{"score": 1.0, "points": [[_num(x), _num(y), _num(c)] for x, y, c in kp[i][:, :3]]}
                      for i in range(min(n, 0 if kp is None else len(kp)))]
        if timing is not None:
            timing.update(load_s=t_run - t_load, infer_s=time.perf_counter() - t_run)
        return names, out
    # The detector stacks whole images into a batch, so batch only images of one size.
    from PIL import Image

    by_size: dict[tuple[int, int], list[int]] = {}
    for i, p in enumerate(image_paths):
        with Image.open(p) as im:
            by_size.setdefault(im.size, []).append(i)
    boxes: list = [None] * len(image_paths)
    for idx in by_size.values():
        for i, b in zip(idx, det.inference(images=[image_paths[i] for i in idx]), strict=True):
            boxes[i] = b
    preds = pose.inference(list(zip(image_paths, boxes, strict=True)))

    out: dict[str, list[dict]] = {}
    for path, p in zip(image_paths, preds, strict=True):
        kp = p.get("bodyparts")
        scores = p.get("bbox_scores")
        animals = []
        if kp is not None:
            for i in range(len(kp)):
                s = float(scores[i]) if scores is not None and i < len(scores) else float("nan")
                pts = [[_num(x), _num(y), _num(c)] for x, y, c in kp[i][:, :3]]
                # DeepLabCut pads to max_individuals with -1 points and score -1 (or NaN): no animal found
                if all(q[0] is None or q[0] < 0 for q in pts) and (math.isnan(s) or s < 0):
                    continue
                animals.append({"score": None if math.isnan(s) else s, "points": pts})
        animals.sort(key=lambda a: -(a["score"] if a["score"] is not None else -1.0))
        out[path] = animals
    if timing is not None:
        timing.update(load_s=t_run - t_load, infer_s=time.perf_counter() - t_run)
    return names, out


def _num(v) -> float | None:
    v = float(v)
    return None if not math.isfinite(v) else round(v, 3)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--images", required=True, help="text file, one absolute image path per line")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="hrnet_w32", help="hrnet_w32 or resnet_50")
    ap.add_argument("--detector", default="fasterrcnn_resnet50_fpn_v2",
                    help="fasterrcnn_resnet50_fpn_v2 or fasterrcnn_mobilenet_v3_large_fpn")
    ap.add_argument("--max-individuals", type=int, default=3)
    ap.add_argument("--bbox-threshold", type=float, default=0.1)
    ap.add_argument("--batch-size", type=int, default=16, help="pose model crops per batch")
    ap.add_argument("--detector-batch-size", type=int, default=4,
                    help="whole images per detector batch (16 overflowed 8 GB and ran 30x slower)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--boxes", help="JSON {abs_image_path: [[x1,y1,x2,y2], ...]}: skip the detector")
    a = ap.parse_args()
    given = None
    if a.boxes:
        raw = json.loads(Path(a.boxes).read_text(encoding="utf-8"))
        given = {}
        for k, v in raw.items():
            given[k] = v
            given[str(Path(k))] = v

    paths = [ln.strip() for ln in Path(a.images).read_text(encoding="utf-8").splitlines() if ln.strip()]
    t0 = time.perf_counter()
    timing: dict = {}
    names, res = run_superanimal(
        paths, a.model, a.detector, a.max_individuals, a.bbox_threshold, a.device, a.batch_size,
        given_boxes=given, timing=timing, detector_batch_size=a.detector_batch_size,
    )
    dt = time.perf_counter() - t0
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({
        "model": a.model, "detector": "given boxes" if given else a.detector, "super_animal": SUPER_ANIMAL,
        "keypoints": names, "seconds": round(dt, 2), "inference_seconds": round(timing.get("infer_s", dt), 2), "images": res,
    }), encoding="utf-8")
    inf = timing.get("infer_s", dt)
    print(f"{len(paths)} images: {dt:.1f} s in all, inference {inf:.1f} s ({len(paths) / max(inf, 1e-9):.1f} images/s)")


if __name__ == "__main__":
    main()
