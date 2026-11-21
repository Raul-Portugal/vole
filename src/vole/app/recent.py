"""The results folders worked in lately, so the Videos step can offer to open them again.

Kept as a small JSON file in the user's settings folder (``VOLE_CONFIG_DIR`` overrides it, for
tests). A folder whose saved work has gone is left out when listing, not an error.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

SAVED_NAME = "vole_session.json"
KEEP = 8


def config_dir() -> Path:
    override = os.environ.get("VOLE_CONFIG_DIR")
    if override:
        return Path(override)
    base = os.environ.get("APPDATA") or os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "Vole"


def _file() -> Path:
    return config_dir() / "recent.json"


def _read() -> list[str]:
    try:
        data = json.loads(_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [str(p) for p in data if isinstance(p, str)] if isinstance(data, list) else []


def remember(folder: str | Path) -> None:
    """Put a results folder first in the list (a full or read-only disk is not an error)."""
    folder = str(Path(folder).resolve())
    items = [folder] + [p for p in _read() if os.path.normcase(p) != os.path.normcase(folder)]
    try:
        _file().parent.mkdir(parents=True, exist_ok=True)
        _file().write_text(json.dumps(items[:KEEP], indent=1), encoding="utf-8")
    except OSError:
        pass


def recent(limit: int = 5) -> list[Path]:
    """Results folders, most recent first, that still hold saved work."""
    out = []
    for p in _read():
        if (Path(p) / SAVED_NAME).is_file():
            out.append(Path(p))
        if len(out) >= limit:
            break
    return out


def saved_work_in(folder: str | Path | None) -> Path | None:
    """The saved work file in a results folder, if there is one."""
    if folder is None:
        return None
    path = Path(folder) / SAVED_NAME
    return path if path.is_file() else None
