"""Vole's setup program for Windows (built into ``Vole-<version>-setup.exe`` by build_windows.py).

Installs for the current user only, so it needs no administrator rights: the application goes to
``%LOCALAPPDATA%\\Programs\\Vole``, a shortcut to the Start menu (and, if asked, the desktop), and an entry
in Windows' list of installed apps, whose Uninstall runs ``Vole.exe --uninstall`` (``vole.app.uninstall``).
Installing over an earlier version replaces the application and keeps the user's work and settings, which
live elsewhere (the results folders, ``%APPDATA%\\Vole``).

Standard library only (tkinter for the window). For scripted tests:
    Vole-setup.exe --quiet [--dir PATH] [--no-shortcuts] [--no-register] [--payload ZIP]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

APP = "Vole"
UNINSTALL_KEY = r"Software\Microsoft\Windows\CurrentVersion\Uninstall\Vole"
INSTALL_FILE = "vole_install.json"  # beside Vole.exe: what was installed where (the uninstaller reads it)


def payload_path() -> Path:
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    return base / "Vole.zip"


def payload_version(zip_path: Path) -> str:
    with zipfile.ZipFile(zip_path) as z:
        try:
            return json.loads(z.read("Vole/vole_version.json")).get("version", "")
        except KeyError:
            return ""


def default_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    return Path(base) / "Programs" / APP


def start_menu_dir() -> Path:
    return Path(os.environ.get("APPDATA", str(Path.home()))) / "Microsoft" / "Windows" / "Start Menu" / "Programs"


def desktop_dir() -> Path:
    return Path(os.environ.get("USERPROFILE", str(Path.home()))) / "Desktop"


def make_shortcut(link: Path, target: Path, description: str) -> None:
    """A .lnk file, made by Windows' own scripting host (no extra package)."""
    q = lambda p: str(p).replace("'", "''")  # noqa: E731 - PowerShell single-quoted string
    script = (f"$s=(New-Object -ComObject WScript.Shell).CreateShortcut('{q(link)}');"
              f"$s.TargetPath='{q(target)}';$s.WorkingDirectory='{q(target.parent)}';"
              f"$s.Description='{q(description)}';$s.IconLocation='{q(target)},0';$s.Save()")
    subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script], check=True,
                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), capture_output=True)


def folder_kb(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) // 1024


def register(target: Path, version: str) -> None:
    import winreg

    exe = target / f"{APP}.exe"
    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, UNINSTALL_KEY) as k:
        for name, value in (("DisplayName", APP), ("DisplayVersion", version), ("Publisher", "Vole project"),
                            ("InstallLocation", str(target)), ("DisplayIcon", f"{exe},0"),
                            ("UninstallString", f'"{exe}" --uninstall'),
                            ("QuietUninstallString", f'"{exe}" --uninstall --quiet')):
            winreg.SetValueEx(k, name, 0, winreg.REG_SZ, value)
        for name, value in (("NoModify", 1), ("NoRepair", 1), ("EstimatedSize", folder_kb(target))):
            winreg.SetValueEx(k, name, 0, winreg.REG_DWORD, value)


def is_running(target: Path) -> bool:
    """Vole.exe in ``target`` is open (its files cannot be replaced then)."""
    exe = target / f"{APP}.exe"
    if not exe.exists():
        return False
    try:
        os.rename(exe, exe)  # Windows refuses to rename a running program
    except OSError:
        return True
    return False


def install(zip_path: Path, target: Path, shortcuts: bool = True, desktop: bool = False,
            registered: bool = True, progress=None) -> dict:  # noqa: ANN001
    """Unpack the application into ``target`` (replacing an earlier copy there) and make it findable."""
    target = Path(target)
    if is_running(target):
        raise RuntimeError("Vole is open. Close it, then install again.")
    version = payload_version(zip_path)
    staging = target.with_name(target.name + ".new")
    shutil.rmtree(staging, ignore_errors=True)
    with zipfile.ZipFile(zip_path) as z:
        members = [m for m in z.infolist() if m.filename.startswith("Vole/")]
        total = sum(m.file_size for m in members) or 1
        done = 0
        for m in members:
            rel = m.filename[len("Vole/"):]
            if not rel:
                continue
            dest = staging / rel
            if m.is_dir():
                dest.mkdir(parents=True, exist_ok=True)
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            with z.open(m) as src, open(dest, "wb") as out:
                shutil.copyfileobj(src, out, 1 << 20)
            done += m.file_size
            if progress is not None:
                progress(done / total)
    if target.exists():  # the earlier version goes only once the new one is complete
        old = target.with_name(target.name + ".old")
        shutil.rmtree(old, ignore_errors=True)
        target.rename(old)
        shutil.rmtree(old, ignore_errors=True)
    staging.rename(target)
    links: list[str] = []
    exe = target / f"{APP}.exe"
    if shortcuts:
        for folder, wanted in ((start_menu_dir(), True), (desktop_dir(), desktop)):
            if wanted:
                link = folder / f"{APP}.lnk"
                make_shortcut(link, exe, "Rodent behaviour analysis")
                links.append(str(link))
    record = {"version": version, "dir": str(target), "shortcuts": links, "registered": registered}
    (target / INSTALL_FILE).write_text(json.dumps(record, indent=1), encoding="utf-8")
    if registered:
        register(target, version)
    return record


# ---------------------------------------------------------------------------- the window
def run_window(zip_path: Path) -> int:
    import tkinter as tk
    from tkinter import filedialog, ttk

    version = payload_version(zip_path)
    root = tk.Tk()
    root.title(f"Install {APP} {version}")
    root.resizable(False, False)
    frame = ttk.Frame(root, padding=20)
    frame.grid()
    ttk.Label(frame, text=f"{APP} {version}: rodent behaviour analysis", font=("Segoe UI", 13, "bold")).grid(
        row=0, column=0, columnspan=3, sticky="w")
    ttk.Label(frame, wraplength=460, justify="left", text=(
        "Vole will be installed for you only (no administrator rights needed). Your results and settings are "
        "kept when Vole is updated or removed.")).grid(row=1, column=0, columnspan=3, sticky="w", pady=(6, 12))
    ttk.Label(frame, text="Install to:").grid(row=2, column=0, sticky="w")
    where = tk.StringVar(value=str(default_dir()))
    ttk.Entry(frame, textvariable=where, width=52).grid(row=2, column=1, sticky="we", padx=6)

    def browse() -> None:
        chosen = filedialog.askdirectory(initialdir=str(Path(where.get()).parent))
        if chosen:
            where.set(str(Path(chosen) / APP))

    ttk.Button(frame, text="Change…", command=browse).grid(row=2, column=2)
    desktop = tk.BooleanVar(value=True)
    ttk.Checkbutton(frame, text="Put a shortcut on the desktop", variable=desktop).grid(
        row=3, column=0, columnspan=3, sticky="w", pady=(10, 0))
    bar = ttk.Progressbar(frame, length=460, maximum=1.0)
    bar.grid(row=4, column=0, columnspan=3, sticky="we", pady=(14, 4))
    words = ttk.Label(frame, text="", wraplength=460, justify="left")
    words.grid(row=5, column=0, columnspan=3, sticky="w")
    buttons = ttk.Frame(frame)
    buttons.grid(row=6, column=0, columnspan=3, sticky="e", pady=(12, 0))
    state = {"exe": None}

    def progress(share: float) -> None:
        bar["value"] = share
        root.update()

    def do_install() -> None:
        install_button.state(["disabled"])
        words["text"] = "Installing…"
        root.update()
        try:
            record = install(zip_path, Path(where.get()), desktop=desktop.get(), progress=progress)
        except Exception as exc:  # noqa: BLE001 - say what went wrong, in the window
            words["text"] = f"Vole could not be installed: {exc}"
            install_button.state(["!disabled"])
            return
        state["exe"] = Path(record["dir"]) / f"{APP}.exe"
        words["text"] = ("Vole is installed. Open it from the Start menu"
                         + (" or the desktop" if desktop.get() else "") + ". The first time, it offers an example "
                         "video and a guide through each step.")
        install_button.grid_remove()
        open_button.grid(row=0, column=1, padx=(6, 0))
        close_button["text"] = "Close"

    def open_vole() -> None:
        if state["exe"] is not None:
            subprocess.Popen([str(state["exe"])], cwd=str(state["exe"].parent))  # noqa: S603
        root.destroy()

    close_button = ttk.Button(buttons, text="Cancel", command=root.destroy)
    close_button.grid(row=0, column=0)
    install_button = ttk.Button(buttons, text="Install", command=do_install)
    install_button.grid(row=0, column=1, padx=(6, 0))
    open_button = ttk.Button(buttons, text="Open Vole", command=open_vole)
    root.mainloop()
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Install Vole for this user.")
    ap.add_argument("--quiet", action="store_true", help="no window: install with the defaults")
    ap.add_argument("--dir", default=None)
    ap.add_argument("--no-shortcuts", action="store_true")
    ap.add_argument("--no-register", action="store_true")
    ap.add_argument("--payload", default=None, help="the application zip (default: the one inside this program)")
    args = ap.parse_args(argv)
    zip_path = Path(args.payload) if args.payload else payload_path()
    if not args.quiet:
        return run_window(zip_path)
    record = install(zip_path, Path(args.dir) if args.dir else default_dir(), shortcuts=not args.no_shortcuts,
                     registered=not args.no_register)
    print(json.dumps(record))
    return 0


if __name__ == "__main__":
    sys.exit(main())
