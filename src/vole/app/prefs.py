"""The application's own preferences: a small JSON file beside the recent-work list.

``first_run()`` is true until the window has been opened once; the guide is on by default the first time
and then as the user left it. A missing, unreadable or read-only file is never an error.
"""

from __future__ import annotations

import json

from .recent import config_dir


def _file():  # noqa: ANN202
    return config_dir() / "settings.json"


def read() -> dict:
    try:
        data = json.loads(_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def write(**values) -> None:  # noqa: ANN003
    data = {**read(), **values}
    try:
        _file().parent.mkdir(parents=True, exist_ok=True)
        _file().write_text(json.dumps(data, indent=1), encoding="utf-8")
    except OSError:
        pass


def first_run() -> bool:
    return not read().get("opened_before", False)


def guide_on() -> bool:
    return bool(read().get("guide", True))
