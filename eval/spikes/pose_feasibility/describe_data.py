"""Describe the DeepLabCut open-field labels: videos, frames, image size, animal size, split.

Also checks that the encode/crop/decode chain is lossless (ground truth pushed
through targets -> decode -> back to original pixels).
"""

import json
import sys
from collections import defaultdict

import cv2
import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import common as C  # noqa: E402


def main():
    frames = C.load_labels()
    by = defaultdict(list)
    for f in frames:
        by[f.video].append(f)
    rows = []
    for v, fs in by.items():
        img = cv2.imread(str(fs[0].path), cv2.IMREAD_GRAYSCALE)
        kp = np.stack([f.kp for f in fs])
        body = np.linalg.norm(kp[:, 0] - kp[:, 3], axis=-1)  # snout - tail base
        ears = np.linalg.norm(kp[:, 1] - kp[:, 2], axis=-1)
        span = np.nanmax(np.linalg.norm(kp - np.nanmean(kp, 1, keepdims=True), axis=-1), axis=1)
        rows.append({
            "video": v, "frames": len(fs), "size_wh": [img.shape[1], img.shape[0]],
            "missing_points": int(np.isnan(kp[..., 0]).sum()),
            "snout_tail_px_median": float(np.nanmedian(body)),
            "snout_tail_px_p5_p95": [float(np.nanpercentile(body, 5)), float(np.nanpercentile(body, 95))],
            "ear_ear_px_median": float(np.nanmedian(ears)),
            "max_point_to_centre_px": float(np.nanmax(span)),
            "split": "test" if v in C.TEST_VIDEOS else "train",
        })
    for r in rows:
        print(json.dumps(r))
    tr, te = C.split(frames)
    print("total frames", len(frames), "train", len(tr), "test", len(te))

    # round-trip check of the label encoding on the test crops
    regs = C.load_regions(te, C.video_scales(frames))
    crops, Ms = C.make_test_set(regs)
    hms = []
    for r, M in zip(regs, Ms):
        hms.append(C.gaussian_targets(C.apply_affine(M, r.kp))[0])
    pc, _ = C.decode(np.stack(hms))
    err = C.errors(C.to_original(pc, Ms, regs), te)
    print("encode->decode round-trip error px (mean, max):", float(np.nanmean(err)), float(np.nanmax(err)))
    out = C.SCRATCH / "results"
    out.mkdir(parents=True, exist_ok=True)
    (out / "dataset.json").write_text(json.dumps({"videos": rows, "n_train": len(tr), "n_test": len(te)}, indent=1))


if __name__ == "__main__":
    main()
