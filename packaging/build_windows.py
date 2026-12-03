"""Build the self-contained Windows application folder and a zip of it.

    uv run python packaging/build_windows.py                  # without PyTorch
    build/pkgenv/Scripts/python.exe packaging/build_windows.py --with-torch

``--with-torch`` keeps PyTorch in the build, so the installed program learns what each animal looks like (several
animals sharing an arena), trains pose models and adapts them, on the processor. Run it with an environment holding
PyTorch's processor-only build (the CUDA build is about 4 GB): see docs/notes/the-installed-program-carries-pytorch.md.
On Windows that environment also needs ONNX Runtime's DirectML build (``onnxruntime-directml`` in place of
``onnxruntime``), so pose models run on any DirectX 12 graphics card; Microsoft's ``DirectML.dll`` from the wheel is
left out and Windows' own copy (Windows 10 1903 and later) is used: see
docs/notes/pose-models-on-any-graphics-card-through-directml.md.

Output: ``dist/Vole/Vole.exe`` (double-click to start; needs no Python), ``dist/Vole-<version>-windows.zip``
and the setup program ``dist/Vole-<version>-setup.exe`` (installs for the current user; packaging/setup_vole.py).
Prints the sizes. The folder bundles the stock PyAV FFmpeg build, which contains GPL encoders we
never call: see docs/notes/licence-boundaries.md before distributing it.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Development-only or unused packages that must not be pulled into the application.
EXCLUDE = ["pytest", "ruff", "xarray", "pandas", "matplotlib", "tkinter", "IPython", "PyInstaller",
           "torch", "vole.synth", "vole.evaluation"]  # running a pose model needs onnxruntime; torch only with --with-torch


def folder_size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def copy_licences(dest: Path) -> int:
    """Put Vole's licence, the third-party notices and every bundled package's licence files in ``dest``.

    The LGPL (Qt) and GPL (the FFmpeg build inside PyAV, the PyInstaller bootloader) ask for their texts to travel
    with the program; PyInstaller does not copy them. Returns the number of files written.
    """
    import importlib.metadata as md

    dest.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / "LICENSE", dest / "Vole-LICENSE.txt")
    shutil.copyfile(ROOT / "THIRD_PARTY_NOTICES.md", dest / "THIRD_PARTY_NOTICES.md")
    for text in sorted((ROOT / "packaging" / "licenses").glob("*.txt")):  # LGPL-3.0 (Qt), GPL-3.0 (FFmpeg build)
        shutil.copyfile(text, dest / text.name)
    n = 2 + len(list((ROOT / "packaging" / "licenses").glob("*.txt")))
    python_licence = Path(sys.base_prefix) / "LICENSE.txt"
    if python_licence.is_file():
        shutil.copyfile(python_licence, dest / "Python-LICENSE.txt")
        n += 1
    skip = {"vole", "pytest", "ruff", "iniconfig", "pluggy", "pygments", "pefile", "altgraph"}
    for d in md.distributions():
        name = d.metadata["Name"]
        if name.lower() in skip:
            continue
        for f in d.files or []:
            low = str(f).lower().replace("\\", "/")
            base = low.rsplit("/", 1)[-1]
            if ".dist-info/" in low and (base.startswith(("license", "licence", "copying", "notice", "authors"))
                                          or "/licenses/" in low):
                src = Path(d.locate_file(f))
                if src.is_file():
                    inner = str(f).replace("\\", "/").split(".dist-info/", 1)[1].replace("/", "_")
                    shutil.copyfile(src, dest / f"{name}-{inner}")
                    n += 1
    return n


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--with-torch", action="store_true", help="keep PyTorch (processor build) in the application")
    args = ap.parse_args()
    exclude = [m for m in EXCLUDE if not (args.with_torch and m == "torch")]
    if args.with_torch:
        import torch

        if torch.version.cuda:
            raise SystemExit("this environment has PyTorch built for CUDA (about 4 GB): use the processor build")
        if sys.platform == "win32":
            import onnxruntime

            if "DmlExecutionProvider" not in onnxruntime.get_available_providers():
                raise SystemExit("this environment's ONNX Runtime has no DirectML: uninstall onnxruntime, then install "
                                 "onnxruntime-directml (pose models then run on the graphics card when installed)")
    from vole import __version__
    from vole.pipeline import code_revision

    dist, work = ROOT / "dist", ROOT / "build" / "pyinstaller"
    work.mkdir(parents=True, exist_ok=True)
    revision = work / "vole_revision.txt"  # so every run record of a packaged copy names its code
    revision.write_text(code_revision(), encoding="utf-8")
    cmd = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--windowed", "--onedir",
           "--name", "Vole", "--distpath", str(dist), "--workpath", str(work), "--specpath", str(work),
           "--paths", str(ROOT / "src"), "--add-data", f"{revision}{';' if sys.platform == 'win32' else ':'}."]
    for name in exclude:
        cmd += ["--exclude-module", name]
    from vole.pose.general import general_model_path

    general = general_model_path()
    if general is not None:  # the general mouse model, if it was built (eval/tools/pose_general.py --install)
        sep = ";" if sys.platform == "win32" else ":"
        extra = [general.with_suffix(".pt")] if args.with_torch and general.with_suffix(".pt").is_file() else []
        for f in (general, general.with_suffix(".json"), *extra):  # the .pt: adapting the model needs it
            cmd += ["--add-data", f"{f}{sep}vole_models"]
    else:
        print("note: no general pose model in src/vole/pose/models; the build will not carry one")
    from vole.tracking.split import splitter_path

    splitter = splitter_path()
    if splitter is not None:  # the network that splits touching animals (eval/tools/split_damm.py)
        sep = ";" if sys.platform == "win32" else ":"
        for f in (splitter, splitter.with_suffix(".json")):
            cmd += ["--add-data", f"{f}{sep}vole_models"]
    else:
        print("note: no splitter of touching animals in src/vole/pose/models; the build will not carry one")
    from vole.tracking.finder import default_model_path as finder_path

    finder = finder_path()
    if finder is not None:  # the learned finder (eval/tools/finder_damm.py)
        sep = ";" if sys.platform == "win32" else ":"
        for f in (finder, finder.with_suffix(".json")):
            cmd += ["--add-data", f"{f}{sep}vole_models"]
    else:  # without it white mice on white bedding are not found, which the release notes promise
        raise SystemExit("no learned finder in src/vole/pose/models (eval/tools/finder_damm.py train --all, then "
                         "copy it there as mouse_finder.onnx and .json); the build needs it")
    cmd.append(str(ROOT / "packaging" / "vole_app.py"))
    subprocess.run(cmd, check=True, cwd=ROOT)
    app = dist / "Vole"
    (app / "vole_version.json").write_text(json.dumps({"version": __version__, "revision": code_revision()}),
                                           encoding="utf-8")
    # Microsoft's DirectML redistributable (proprietary terms) is not shipped: Windows' own System32 copy is used
    for dml in app.glob("_internal/onnxruntime/capi/DirectML*.dll"):
        dml.unlink()
        print("left out", dml.name, "(Windows' own copy is used)")
    copy_licences(app / "licenses")
    archive = shutil.make_archive(str(dist / f"Vole-{__version__}-windows"), "zip", root_dir=dist, base_dir="Vole")
    if sys.platform == "win32":  # the setup program: one file carrying the zip (packaging/setup_vole.py)
        setup_work = ROOT / "build" / "setup"
        setup_work.mkdir(parents=True, exist_ok=True)
        payload = setup_work / "Vole.zip"
        shutil.copyfile(archive, payload)
        subprocess.run([sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--windowed", "--onefile",
                        "--name", f"Vole-{__version__}-setup", "--distpath", str(dist), "--workpath",
                        str(setup_work), "--specpath", str(setup_work), "--add-data", f"{payload};.",
                        str(ROOT / "packaging" / "setup_vole.py")], check=True, cwd=ROOT)
        payload.unlink()
        setup = dist / f"Vole-{__version__}-setup.exe"
        print(f"setup program:      {setup.stat().st_size / (1024 * 1024):.0f} MB  ({setup})")
    mb = 1024 * 1024
    print(f"application folder: {folder_size(app) / mb:.0f} MB in {sum(1 for _ in app.rglob('*'))} files")
    print(f"zip to download:    {Path(archive).stat().st_size / mb:.0f} MB  ({archive})")
    biggest = sorted(((folder_size(p) if p.is_dir() else p.stat().st_size, p.name)
                      for p in (app / "_internal").iterdir()), reverse=True)[:8]
    print("largest parts:", ", ".join(f"{name} {size / mb:.0f} MB" for size, name in biggest))


if __name__ == "__main__":
    main()
