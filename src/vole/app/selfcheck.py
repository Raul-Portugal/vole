"""A check that an installed copy can analyse a video, without opening a window.

    Vole.exe --self-check VIDEO ARENA_FIT.json OUT_DIR

It runs the same worker-process path the Run step uses (with the general pose model when this copy
carries one; the test that suits the saved fit: an
elevated plus maze for a plus-maze fit, a Y-maze for a Y-maze fit; default settings) and writes ``self_check.json`` into ``OUT_DIR``. Used to test a packaged build; no Qt here.
"""

from __future__ import annotations

import json
import multiprocessing
import queue as queue_module
import sys
import time
from pathlib import Path


def self_check(video: str, fit_json: str, out_dir: str) -> int:
    from vole import __version__
    from vole.measures import BUILT_IN
    from vole.pipeline import code_revision

    from .arena_fit import load_fit
    from .assays import ASSAYS
    from .jobs import Job, run_job

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fit = load_fit(fit_json)
    assay = next(a for a in ASSAYS.values() if a.kind == fit.kind)
    job = Job(key="check", video=str(video), arena=fit.to_arena().to_dict(),
              definition=BUILT_IN[assay.id]().to_dict(), polarity="dark", animal_length_cm=9.0,
              out_dir=str(out))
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
              "packaged": bool(getattr(sys, "frozen", False)), "video": Path(video).name,
              "outcome": outcome, "seconds": round(time.perf_counter() - started, 1),
              "pose_model": general.name if general is not None else None,
              "files" if outcome == "done" else "message": payload}
    (out / "self_check.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return 0 if outcome == "done" else 1
