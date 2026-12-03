"""A check that an installed copy can analyse a video, without opening a window.

    Vole.exe --self-check VIDEO ARENA_FIT.json OUT_DIR [ANIMALS]

It runs the same worker-process path the Run step uses (with the general pose model when this copy
carries one; the test that suits the saved fit: an
elevated plus maze for a plus-maze fit, a Y-maze for a Y-maze fit; with ANIMALS 2 to 4 on an open-field fit the social
test with that many animals sharing the floor; default settings) and writes ``self_check.json`` into ``OUT_DIR``. Used to test a packaged build; no Qt here.
"""

from __future__ import annotations

import json
import multiprocessing
import queue as queue_module
import sys
import time
from pathlib import Path


def _extras() -> dict:
    """Whether PyTorch works in this copy (one training step of the learned-identity network on the processor) and
    whether the splitter of touching animals and the learned finder load and run on drawn mice."""
    out: dict = {}
    try:
        from vole.identity.learn import _network, available

        if available():
            import torch

            net = _network("light")
            x = torch.randn(8, 1, 40, 40)
            loss = net(x).pow(2).mean()
            loss.backward()
            out["pytorch"] = {"version": torch.__version__, "training_step": "ok"}
        else:
            out["pytorch"] = None
    except Exception as exc:  # noqa: BLE001 - reported, not raised
        out["pytorch"] = {"error": repr(exc)}
    try:
        import cv2
        import numpy as np

        from vole.tracking.split import LearnedSplitter, splitter_path

        p = splitter_path()
        if p is None:
            out["splitter"] = None
        else:
            g = np.full((240, 320), 200, np.uint8)
            cv2.ellipse(g, (140, 120), (40, 14), 0, 0, 360, 40, -1)
            cv2.ellipse(g, (200, 128), (40, 14), 20, 0, 360, 40, -1)
            m = g < 100
            ys, xs = np.nonzero(m)
            box = (int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))
            lab = LearnedSplitter(p).split(g, m, box, 2, 80.0)
            out["splitter"] = {"file": p.name, "split_pair": lab is not None}
    except Exception as exc:  # noqa: BLE001
        out["splitter"] = {"error": repr(exc)}
    try:
        import cv2
        import numpy as np

        from vole.tracking.finder import Finder, FinderBox, default_model_path

        p = default_model_path()
        if p is None:
            out["finder"] = None
        else:
            g = np.full((200, 260), 190, np.uint8)
            cv2.ellipse(g, (130, 100), (20, 9), 30, 0, 360, 60, -1)  # a dark mouse-sized blob
            m = Finder(p).animal_map(g, FinderBox(0, 0, 260, 200))
            out["finder"] = {"file": p.name, "map": list(m.shape), "body_at_blob": round(float(m[100, 130]), 3)}
    except Exception as exc:  # noqa: BLE001
        out["finder"] = {"error": repr(exc)}
    try:  # where the general pose model runs here, and what the Run step says about it
        from vole.pose.general import general_model_path
        from vole.pose.gpu import directml_available, gpu_words
        from vole.pose.run import PoseModel

        p = general_model_path()
        out["pose_device"] = {"words": gpu_words(), "directml": directml_available(),
                              "device": PoseModel.load(p).device if p is not None else None}
    except Exception as exc:  # noqa: BLE001
        out["pose_device"] = {"error": repr(exc)}
    return out


def self_check(video: str, fit_json: str, out_dir: str, animals: int = 1) -> int:
    from vole import __version__
    from vole.measures import BUILT_IN
    from vole.pipeline import code_revision

    from .arena_fit import load_fit
    from .assays import ASSAYS
    from .jobs import Job, run_job

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fit = load_fit(fit_json)
    if animals > 1:  # several animals sharing an open-field floor: the social test
        assay = ASSAYS["social_interaction"]
    else:
        assay = next(a for a in ASSAYS.values() if a.kind == fit.kind)
    job = Job(key="check", video=str(video), arena=fit.to_arena().to_dict(),
              definition=BUILT_IN[assay.id]().to_dict(), polarity="dark", animal_length_cm=9.0,
              out_dir=str(out), n_animals=animals)
    from vole.pose.general import general_model_path

    general = general_model_path()
    if general is not None and fit.kind not in ("compartments",):  # the pose model's run is checked too
        job.points = {"pose_model": {"path": str(general), "sha256": ""}}
    ctx = multiprocessing.get_context("spawn")
    messages, cancel = ctx.Queue(), ctx.Event()
    started = time.perf_counter()
    worker = ctx.Process(target=run_job, args=(job, messages, cancel))
    worker.start()
    outcome, payload = None, None
    while outcome is None:
        try:
            kind, _, data = messages.get(timeout=1.0)
        except queue_module.Empty:
            if not worker.is_alive():
                outcome, payload = "error", "the worker process stopped without reporting"
            continue
        if kind in ("done", "error", "cancelled"):
            outcome, payload = kind, data
    worker.join(10)
    report = {"version": __version__, "code_revision": code_revision(),
              "packaged": bool(getattr(sys, "frozen", False)), "video": Path(video).name, "test": assay.id,
              "animals": animals,
              "outcome": outcome, "seconds": round(time.perf_counter() - started, 1),
              "pose_model": general.name if general is not None else None, **_extras(),
              "files" if outcome == "done" else "message": payload}
    (out / "self_check.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    finder = report.get("finder")
    finder_ok = finder is None or (isinstance(finder, dict) and (finder.get("body_at_blob") or 0) > 0.5)
    return 0 if outcome == "done" and finder_ok else 1
