"""Export a trained model to ONNX, check it matches PyTorch, time ONNX Runtime on the CPU.

  python -I export_bench.py --ckpt ckpt/pretrained_0_gpu.pt
Batch 1, 1x1x256x256 float input (grey pixel values 0-255). Median of >= 300 runs after
50 warm-up runs, with 1 intra-op thread and with ONNX Runtime's default thread count.
"""

import argparse
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

sys.path.insert(0, str(Path(__file__).parent))
import common as C  # noqa: E402


def bench(sess, x, runs=300, warm=50):
    name = sess.get_inputs()[0].name
    for _ in range(warm):
        sess.run(None, {name: x})
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        sess.run(None, {name: x})
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts) * 1000, float(np.percentile(ts, 95) * 1000)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    a = ap.parse_args()
    model = C.PoseNet()
    model.load_state_dict(torch.load(a.ckpt, map_location="cpu", weights_only=True))
    model.eval()
    onnx_path = C.SCRATCH / "pose_256.onnx"
    dummy = torch.zeros(1, 1, C.CROP, C.CROP)
    torch.onnx.export(model, dummy, str(onnx_path), input_names=["crop"], output_names=["heatmaps"],
                      opset_version=17, dynamo=False)

    # numerical parity on the real test crops
    frames = C.load_labels()
    _, test = C.split(frames)
    regs = C.load_regions(test, C.video_scales(frames))
    crops, Ms = C.make_test_set(regs)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        hp = model(torch.from_numpy(crops[:, None]).float()).numpy()
    ho = np.concatenate([sess.run(None, {"crop": crops[i:i + 1, None].astype(np.float32)})[0]
                         for i in range(len(crops))])
    cp, _ = C.decode(hp)
    co, _ = C.decode(ho)
    ep = C.summarise(C.errors(C.to_original(cp, Ms, regs), test), test)["all"]
    eo = C.summarise(C.errors(C.to_original(co, Ms, regs), test), test)["all"]

    x = crops[:1, None].astype(np.float32)
    res = {"ckpt": a.ckpt, "onnx_bytes": os.path.getsize(onnx_path), "params": C.n_params(model),
           "max_abs_heatmap_diff": float(np.abs(hp - ho).max()),
           "max_coord_diff_crop_px": float(np.abs(cp - co).max()),
           "test_mean_px_torch": ep["mean"], "test_mean_px_onnx": eo["mean"],
           "ort": ort.__version__, "cpu": platform.processor(), "logical_cpus": os.cpu_count()}
    for label, threads in (("1_thread", 1), ("default_threads", 0)):
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        s = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
        med, p95 = bench(s, x)
        res[label] = {"median_ms": round(med, 2), "p95_ms": round(p95, 2), "fps": round(1000 / med, 1)}
    # decoding cost (numpy, outside the graph), per frame
    t0 = time.perf_counter()
    for i in range(200):
        C.decode(ho[i % len(ho)][None])
    res["decode_ms_per_frame"] = round((time.perf_counter() - t0) / 200 * 1000, 3)
    print(json.dumps(res, indent=1))
    (C.SCRATCH / "results" / "bench.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
