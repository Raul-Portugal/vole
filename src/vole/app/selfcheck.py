"""A check that an installed copy can analyse a video, without opening a window.

    Vole.exe --self-check VIDEO ARENA_FIT.json OUT_DIR

It runs the same worker-process path the Run step uses (elevated plus maze, default settings)
and writes ``self_check.json`` into ``OUT_DIR``. Used to test a packaged build; no Qt here.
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
    from vole.measures import elevated_plus_maze
    from vole.pipeline import code_revision

    from .arena_fit import PlusMazeFit
    from .jobs import Job, run_job

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    job = Job(key="check", video=str(video), arena=PlusMazeFit.load(fit_json).to_arena().to_dict(),
              definition=elevated_plus_maze().to_dict(), polarity="dark", animal_length_cm=9.0,
              out_dir=str(out))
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
              "files" if outcome == "done" else "message": payload}
    (out / "self_check.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return 0 if outcome == "done" else 1
