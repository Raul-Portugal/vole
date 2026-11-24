"""Running DeepLabCut from Vole, in the user's own DeepLabCut installation (no Qt).

Vole does not include DeepLabCut or its models. A lab that has DeepLabCut installed (a conda environment, say)
points Vole once to that environment's Python. Vole then runs DeepLabCut there as a separate program, on each
video, with either

* the lab's own trained project (its ``config.yaml``; DeepLabCut uses the snapshot the project's config names), or
* DeepLabCut's pretrained SuperAnimal-TopViewMouse model, which DeepLabCut downloads onto the computer under its own
  licence (academic, non-commercial use; it may not be redistributed, so Vole never ships it),

and reads the points back as results files (``vole.pose.importers``), one per video, into a folder of the
results. DeepLabCut is LGPL and is called unmodified, as a program (``docs/notes/licence-boundaries.md``).

DeepLabCut's own ``.h5`` files store their column names as Python pickles, which Vole never opens from other
programs; the helper script converts them to ``.csv`` inside DeepLabCut's own environment, where they were made.

The helper script works with DeepLabCut 2.3 (TensorFlow) and 3.x (PyTorch): where their functions differ it tries
the 3.x form and falls back to the 2.3 form. Not run against a real DeepLabCut installation on this machine (none
is installed); the subprocess protocol is tested with a stand-in.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

SUPERANIMAL = "superanimal_topviewmouse"
SUPERANIMAL_WORDS = ("SuperAnimal-TopViewMouse is DeepLabCut's own pretrained model of mice seen from above. "
                     "DeepLabCut downloads it onto this computer the first time; its licence allows academic, "
                     "non-commercial use only, and Vole does not include it.")
CHECK_TIMEOUT_S = 180.0  # importing DeepLabCut (and TensorFlow or PyTorch) can take a minute on a cold start

# The helper script DeepLabCut's Python runs. Written by Vole, kept small, no Vole imports (it runs in the user's
# environment). Protocol on stdout, one line each: VOLE_VERSION <json>, VOLE_START <i> <n> <video>,
# VOLE_DONE <i> <json list of csv paths>, VOLE_FAILED <i> <message>.
HELPER = r'''
import glob, json, os, sys, time, traceback

def say(*parts):
    print(" ".join(str(p) for p in parts), flush=True)

args = json.load(open(sys.argv[1], encoding="utf-8"))
sys.path[:0] = args.get("sys_path", [])  # only Vole's tests put a stand-in DeepLabCut here
import deeplabcut
gpu = None
try:
    import torch
    gpu = bool(torch.cuda.is_available())
except Exception:
    try:
        import tensorflow as tf
        gpu = bool(tf.config.list_physical_devices("GPU"))
    except Exception:
        pass
say("VOLE_VERSION", json.dumps({"version": getattr(deeplabcut, "__version__", "?"), "gpu": gpu}))
if args.get("check_only"):
    sys.exit(0)
dest = args["dest"]
os.makedirs(dest, exist_ok=True)

def mine(name, stem):
    rest = name[len(stem):] if name.startswith(stem) else None
    return rest is not None and (rest[:1] in ("_", ".", "-", " ") or rest.startswith("DLC"))

def results_for(video, since):
    stem = os.path.splitext(os.path.basename(video))[0]
    found = []
    for folder in {dest, os.path.dirname(os.path.abspath(video))}:
        for path in glob.glob(os.path.join(folder, stem + "*.h5")):
            if (os.path.getmtime(path) >= since - 1 and not path.endswith("_full.h5")
                    and mine(os.path.basename(path), stem)):
                found.append(path)
    out = []
    for h5 in sorted(found, key=os.path.getmtime):
        csv = h5[:-3] + ".csv"
        if not os.path.exists(csv) or os.path.getmtime(csv) < os.path.getmtime(h5):
            import pandas as pd
            pd.read_hdf(h5).to_csv(csv)
        out.append(csv)
    return out

videos = args["videos"]
for i, video in enumerate(videos):
    say("VOLE_START", i, len(videos), video)
    since = time.time()
    try:
        if args.get("superanimal"):
            import inspect
            params = inspect.signature(deeplabcut.video_inference_superanimal).parameters
            if "model_name" in params:  # DeepLabCut 3
                deeplabcut.video_inference_superanimal([video], args["superanimal"], model_name=args.get("model", "hrnet_w32"),
                                                       detector_name=args.get("detector", "fasterrcnn_resnet50_fpn_v2"),
                                                       dest_folder=dest, video_adapt=False)
            else:  # DeepLabCut 2.3
                deeplabcut.video_inference_superanimal([video], args["superanimal"], scale_list=[],
                                                       videotype=os.path.splitext(video)[1], video_adapt=False)
        else:
            kw = dict(shuffle=int(args.get("shuffle", 1)), save_as_csv=True, destfolder=dest)
            deeplabcut.analyze_videos(args["config"], [video], **kw)
        say("VOLE_DONE", i, json.dumps(results_for(video, since)))
    except Exception as exc:
        traceback.print_exc()
        say("VOLE_FAILED", i, (type(exc).__name__ + ": " + str(exc)).replace("\n", " ")[:500])
'''

_PERCENT = re.compile(r"(\d{1,3})%\|")


@dataclass
class DlcEnvironment:
    python: str
    ok: bool
    version: str = ""
    gpu: bool | None = None
    words: str = ""


@dataclass
class DlcRun:
    """What one run of DeepLabCut over some videos gave: per video its results files, or why it failed."""

    results: dict[str, list[str]] = field(default_factory=dict)  # video path -> csv files written
    failed: dict[str, str] = field(default_factory=dict)  # video path -> what went wrong
    version: str = ""
    stopped: bool = False
    log: str = ""  # the end of what DeepLabCut printed, for when something went wrong


def _helper_file(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "vole_run_deeplabcut.py"
    path.write_text(HELPER, encoding="utf-8")
    return path


def _command(python: str, helper: Path, args_file: Path) -> list[str]:
    # -I: the helper runs isolated from the folder it is in and from the user's PYTHONPATH
    return [python, "-I", str(helper), str(args_file)]


def _env() -> dict[str, str]:
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)  # Vole's own packages must not leak into DeepLabCut's Python
    env.pop("PYTHONHOME", None)
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def check_environment(python: str | os.PathLike, work: str | os.PathLike, _sys_path: list[str] | None = None
                      ) -> DlcEnvironment:
    """Whether ``python`` can import DeepLabCut, which version, and whether it sees a graphics card."""
    python = str(python)
    if not Path(python).is_file():
        return DlcEnvironment(python, False, words=f"There is no program at {python}. Choose the python.exe inside "
                                                    "your DeepLabCut environment (for example ...\\envs\\DEEPLABCUT\\"
                                                    "python.exe).")
    folder = Path(work)
    helper = _helper_file(folder)
    args_file = folder / "vole_check.json"
    args_file.write_text(json.dumps({"check_only": True, "sys_path": _sys_path or []}), encoding="utf-8")
    try:
        done = subprocess.run(_command(python, helper, args_file), capture_output=True, text=True, timeout=CHECK_TIMEOUT_S,
                              env=_env(), encoding="utf-8", errors="replace",
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.TimeoutExpired) as exc:
        return DlcEnvironment(python, False, words=f"That Python could not be started ({exc}).")
    for line in done.stdout.splitlines():
        if line.startswith("VOLE_VERSION "):
            info = json.loads(line.split(" ", 1)[1])
            gpu = info.get("gpu")
            where = {True: "it will use the graphics card", False: "it will run on the processor (slow: about "
                     "real time or slower)", None: "whether it sees a graphics card could not be told"}[gpu]
            return DlcEnvironment(python, True, str(info.get("version", "?")), gpu,
                                  f"DeepLabCut {info.get('version', '?')} found; {where}.")
    tail = (done.stderr or done.stdout).strip().splitlines()[-3:]
    return DlcEnvironment(python, False, words="DeepLabCut could not be imported with that Python: "
                                               + (" ".join(tail) or "no message") + ".")


def run_deeplabcut(python: str | os.PathLike, videos: list[str | os.PathLike], dest: str | os.PathLike, *,
                   config: str | os.PathLike | None = None, superanimal: str | None = None, shuffle: int = 1,
                   progress: Callable[[float, str], None] | None = None,
                   should_stop: Callable[[], bool] | None = None, _sys_path: list[str] | None = None) -> DlcRun:
    """Run DeepLabCut over ``videos`` (one after another, in one program) and return the results files per video.

    Give either ``config`` (the lab's project) or ``superanimal`` (``SUPERANIMAL``). ``progress(fraction, words)``
    is called as DeepLabCut reports (its own progress bar is read); ``should_stop()`` stops it (the videos already
    done keep their results). Blocking: call it from a thread or a worker."""
    if (config is None) == (superanimal is None):
        raise ValueError("give either the project's config.yaml or the SuperAnimal model, not both")
    if config is not None and not Path(config).is_file():
        raise ValueError(f"there is no config.yaml at {config}")
    stems = [Path(v).stem for v in videos]
    twice = sorted({s for s in stems if stems.count(s) > 1})
    if twice:
        raise ValueError(f"two videos are called {twice[0]}: DeepLabCut names its results after the video, so run them "
                         "separately or rename one")
    dest = Path(dest)
    helper = _helper_file(dest)
    vids = [str(Path(v).resolve()) for v in videos]
    args = {"videos": vids, "dest": str(dest.resolve()), "shuffle": int(shuffle), "sys_path": _sys_path or []}
    if config is not None:
        args["config"] = str(Path(config).resolve())
    else:
        args["superanimal"] = superanimal
    args_file = dest / "vole_run.json"
    args_file.write_text(json.dumps(args), encoding="utf-8")
    run = DlcRun()
    proc = subprocess.Popen(_command(str(python), helper, args_file), stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, env=_env(),
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    n = max(len(vids), 1)
    state = {"i": 0, "name": ""}
    log: list[str] = []

    def handle(line: str) -> None:
        if line.startswith("VOLE_VERSION "):
            run.version = str(json.loads(line.split(" ", 1)[1]).get("version", ""))
        elif line.startswith("VOLE_START "):
            _, i, _, video = line.split(" ", 3)
            state["i"], state["name"] = int(i), Path(video).name
            if progress:
                progress(int(i) / n, f"DeepLabCut on {state['name']} ({int(i) + 1} of {n})")
        elif line.startswith("VOLE_DONE "):
            _, i, files = line.split(" ", 2)
            run.results[vids[int(i)]] = json.loads(files)
            if progress:
                progress((int(i) + 1) / n, f"DeepLabCut finished {state['name']}")
        elif line.startswith("VOLE_FAILED "):
            _, i, words = line.split(" ", 2)
            run.failed[vids[int(i)]] = words
        else:
            m = _PERCENT.search(line)
            if m and progress:
                progress((state["i"] + min(int(m.group(1)), 100) / 100) / n,
                         f"DeepLabCut on {state['name']} ({state['i'] + 1} of {n}): {m.group(1)}%")
            if line.strip():
                log.append(line.strip())
                del log[:-40]

    def read() -> None:
        assert proc.stdout is not None
        buf = b""
        while True:
            chunk = proc.stdout.read1(4096) if hasattr(proc.stdout, "read1") else proc.stdout.read(1)
            if not chunk:
                break
            buf += chunk
            parts = re.split(rb"[\r\n]", buf)
            buf = parts.pop()
            for part in parts:
                handle(part.decode("utf-8", errors="replace"))
        if buf:
            handle(buf.decode("utf-8", errors="replace"))

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    while proc.poll() is None:
        if should_stop is not None and should_stop():
            proc.terminate()
            run.stopped = True
            break
        reader.join(0.5)
    proc.wait()
    reader.join(5.0)
    run.log = "\n".join(log)
    for v in vids:
        if v not in run.results and v not in run.failed and not run.stopped:
            run.failed[v] = "DeepLabCut stopped before this video" + (f" (exit code {proc.returncode})"
                                                                      if proc.returncode else "")
    return run


def belongs(file_name: str, stem: str) -> bool:
    """Whether a results file is named after the video ``stem``: the name goes on with DeepLabCut's "DLC" or a
    separator, so ``mouse1`` does not take ``mouse10DLC_....csv``."""
    if not file_name.startswith(stem):
        return False
    rest = file_name[len(stem):]
    return rest[:1] in ("_", ".", "-", " ") or rest.startswith("DLC")


def results_for_videos(folder: str | os.PathLike, videos: list[str | os.PathLike]) -> dict[str, Path]:
    """For each video, the DeepLabCut or SLEAP results file in ``folder`` whose name starts with the video's name
    (the longest such name wins, so ``mouse1`` does not take ``mouse10``'s file; among several for one video the
    newest). DeepLabCut's ``.csv`` is preferred to its ``.h5`` (which Vole does not open)."""
    folder = Path(folder)
    files = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in (".csv", ".h5", ".hdf5")
             and not p.name.startswith("vole_")]
    names = [Path(v).stem for v in videos]
    unique = {s for s in names if names.count(s) == 1}  # two videos of one name cannot be told apart by file name
    videos = [v for v in videos if Path(v).stem in unique]
    stems = sorted({Path(v).stem for v in videos}, key=len, reverse=True)
    best: dict[str, Path] = {}
    for p in sorted(files, key=lambda p: (p.suffix.lower() != ".csv", -p.stat().st_mtime)):
        owner = next((s for s in stems if belongs(p.name, s)), None)
        if owner is None:
            continue
        if p.suffix.lower() != ".csv" and not p.name.endswith(".analysis.h5"):
            continue  # DeepLabCut's h5: its csv is used instead (SLEAP's analysis.h5 is read directly)
        best.setdefault(owner, p)
    return {str(v): best[Path(v).stem] for v in videos if Path(v).stem in best}


def python_candidates() -> list[str]:
    """Pythons of conda environments whose name says DeepLabCut, to offer first (may be empty)."""
    roots = [Path.home() / n for n in ("miniconda3", "anaconda3", "miniforge3", "mambaforge")]
    if os.environ.get("CONDA_PREFIX"):
        roots.append(Path(os.environ["CONDA_PREFIX"]).parent.parent)
    out = []
    for root in roots:
        envs = root / "envs"
        if not envs.is_dir():
            continue
        for env in sorted(envs.iterdir()):
            if "dlc" in env.name.lower() or "deeplabcut" in env.name.lower():
                exe = env / ("python.exe" if sys.platform == "win32" else "bin/python")
                if exe.is_file():
                    out.append(str(exe))
    return out
