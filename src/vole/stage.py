"""What an analysis is doing now, in words, for the progress the user sees ("learning the empty arena",
"telling the animals apart", "saving").

One analysis runs per worker process, so the stage is kept for the whole process. The pipeline sets it
at each stage boundary; the batch worker stores it beside the progress, and the window shows it. A
change of stage also counts as progress, so a long stage that reports no fraction of its own (loading
a model, saving) is not taken for a stalled worker as long as the stages keep moving.
"""

from __future__ import annotations

from collections.abc import Callable

_stage: str | None = None
_listener: Callable[[str], None] | None = None


def set_stage(words: str) -> None:
    """Say what the analysis does from now on (plain words, lower case, no full stop)."""
    global _stage
    _stage = words
    if _listener is not None:
        try:
            _listener(words)
        except Exception:  # noqa: BLE001 - reporting never stops an analysis
            pass


def current() -> str | None:
    return _stage


def listen(callback: Callable[[str], None] | None) -> None:
    """Call ``callback`` with each new stage (the batch worker stores it at once); None to stop."""
    global _listener, _stage
    _listener = callback
    _stage = None


# The words used, in one place so the window and the tests agree.
INDEX = "reading the list of frames"
BACKGROUND = "learning the empty arena"
TRACKING = "following the animal"
TRACKING_SEVERAL = "following the animals"
CONTACTS = "checking where the animals touched"
IDENTITY = "learning what each animal looks like"
POSE_LOAD = "loading the pose model"
POSE = "finding the pose points"
MEASURING = "measuring"
SAVING = "saving the results"
