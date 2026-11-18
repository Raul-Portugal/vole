"""Build the self-contained Windows application folder and a zip of it.

    uv run python packaging/build_windows.py

Output: ``dist/Vole/Vole.exe`` (double-click to start; needs no Python) and ``dist/Vole-<version>-windows.zip``.
Prints the sizes. The folder bundles the stock PyAV FFmpeg build, which contains GPL encoders we
never call: see docs/notes/licence-boundaries.md before distributing it.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Development-only or unused packages that must not be pulled into the application.
EXCLUDE = ["pytest", "ruff", "xarray", "pandas", "matplotlib", "tkinter", "IPython", "PyInstaller",
           "torch", "vole.synth", "vole.evaluation"]  # running a pose model needs onnxruntime; training (torch) is an add-on


def folder_size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def main() -> None:
    from vole import __version__
    from vole.pipeline import code_revision

    dist, work = ROOT / "dist", ROOT / "build" / "pyinstaller"
    work.mkdir(parents=True, exist_ok=True)
    revision = work / "vole_revision.txt"  # so every run record of a packaged copy names its code
    revision.write_text(code_revision(), encoding="utf-8")
    cmd = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--windowed", "--onedir",
           "--name", "Vole", "--distpath", str(dist), "--workpath", str(work), "--specpath", str(work),
           "--paths", str(ROOT / "src"), "--add-data", f"{revision}{';' if sys.platform == 'win32' else ':'}."]
    for name in EXCLUDE:
        cmd += ["--exclude-module", name]
    from vole.pose.general import general_model_path

    general = general_model_path()
    if general is not None:  # the general mouse model, if it was built (eval/tools/pose_general.py --install)
        sep = ";" if sys.platform == "win32" else ":"
        for f in (general, general.with_suffix(".json")):
            cmd += ["--add-data", f"{f}{sep}vole_models"]
    else:
        print("note: no general pose model in src/vole/pose/models; the build will not carry one")
    cmd.append(str(ROOT / "packaging" / "vole_app.py"))
    subprocess.run(cmd, check=True, cwd=ROOT)
    app = dist / "Vole"
    archive = shutil.make_archive(str(dist / f"Vole-{__version__}-windows"), "zip", root_dir=dist, base_dir="Vole")
    mb = 1024 * 1024
    print(f"application folder: {folder_size(app) / mb:.0f} MB in {sum(1 for _ in app.rglob('*'))} files")
    print(f"zip to download:    {Path(archive).stat().st_size / mb:.0f} MB  ({archive})")
    biggest = sorted(((folder_size(p) if p.is_dir() else p.stat().st_size, p.name)
                      for p in (app / "_internal").iterdir()), reverse=True)[:8]
    print("largest parts:", ", ".join(f"{name} {size / mb:.0f} MB" for size, name in biggest))


if __name__ == "__main__":
    main()
