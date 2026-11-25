"""Remove an installed copy of Vole: ``Vole.exe --uninstall [--quiet]`` (Windows' "Uninstall" runs this).

Only a copy made by the setup program can be removed (it has ``vole_install.json`` beside ``Vole.exe``).
Removed: the shortcuts the setup program made, the entry in Windows' list of apps, the application folder.
Kept: the user's results folders, saved work and settings (``%APPDATA%\\Vole``), and the example video
copied to Documents. No Qt here: a Windows message box asks first.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

INSTALL_FILE = "vole_install.json"
UNINSTALL_KEY = r"Software\Microsoft\Windows\CurrentVersion\Uninstall\Vole"


def _ask(text: str, title: str = "Remove Vole") -> bool:
    import ctypes

    yes = 6
    return ctypes.windll.user32.MessageBoxW(None, text, title, 0x4 | 0x20) == yes  # MB_YESNO | MB_ICONQUESTION


def _tell(text: str, title: str = "Remove Vole") -> None:
    import ctypes

    ctypes.windll.user32.MessageBoxW(None, text, title, 0x40)  # MB_ICONINFORMATION


def uninstall(app_dir: Path, quiet: bool = False, remove_folder_later: bool = True) -> int:
    record_file = Path(app_dir) / INSTALL_FILE
    if not record_file.is_file():
        if not quiet:
            _tell("This copy of Vole was not installed by its setup program, so there is nothing to uninstall: "
                  "delete its folder to remove it.")
        return 2
    record = json.loads(record_file.read_text(encoding="utf-8"))
    folder = Path(app_dir).resolve()
    if not (folder / "Vole.exe").is_file() or len(folder.parts) < 3 or folder == Path.home().resolve():
        return 3  # never delete a folder that is not plainly the application's own
    if not quiet and not _ask("Remove Vole from this computer?\n\nYour results, saved work and settings are kept."):
        return 1
    for link in record.get("shortcuts", []):
        Path(link).unlink(missing_ok=True)
    if record.get("registered") and sys.platform == "win32":
        import winreg

        try:
            winreg.DeleteKey(winreg.HKEY_CURRENT_USER, UNINSTALL_KEY)
        except OSError:
            pass
    if remove_folder_later:
        # the folder holds the running program: a separate process deletes it once this one has ended
        folder = str(folder)
        subprocess.Popen(  # noqa: S603 - a string goes to CreateProcess as it is, so cmd sees these quotes
            f'cmd /c "ping -n 4 127.0.0.1 >nul & rmdir /s /q "{folder}""',
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            cwd=str(Path(folder).parent), close_fds=True)
    if not quiet:
        _tell("Vole has been removed. Your results and settings were kept.")
    return 0


def main(args: list[str]) -> int:
    app_dir = Path(sys.executable).resolve().parent
    return uninstall(app_dir, quiet="--quiet" in args)
