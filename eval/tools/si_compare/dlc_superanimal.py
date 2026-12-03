"""DeepLabCut's prebuilt model on the owner's social videos: SuperAnimal-TopViewMouse (HRNet-w32 with the Faster R-CNN
ResNet-50 detector), zero-shot, two animals at most, as DeepLabCut's ``video_inference_superanimal`` gives it.

    eval/envs/dlc/Scripts/python.exe eval/tools/si_compare/dlc_superanimal.py FOLDER OUT_DIR

Writes DeepLabCut's .h5 per video in OUT_DIR and ``timing.json``. SuperAnimal models are used for an academic,
non-commercial comparison only.
"""

import json
import sys
import time
from pathlib import Path


def main() -> int:
    folder, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    import deeplabcut

    timing = {}
    for v in sorted(folder.glob("SI_Test_*.mp4")):
        if list(out.glob(f"{v.stem}*.h5")):
            print("done already", v.name)
            continue
        t0 = time.time()
        deeplabcut.video_inference_superanimal(
            [str(v)], "superanimal_topviewmouse", model_name="hrnet_w32",
            detector_name="fasterrcnn_resnet50_fpn_v2", dest_folder=str(out), max_individuals=2,
            batch_size=16, detector_batch_size=8, device="cuda", create_labeled_video=False,
            plot_trajectories=False, plot_bboxes=False,
        )
        timing[v.name] = time.time() - t0
        print(v.name, round(timing[v.name]), "s", flush=True)
        tf = out / "timing.json"
        old = json.loads(tf.read_text()) if tf.exists() else {}
        tf.write_text(json.dumps({**old, **timing}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
