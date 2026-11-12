"""Errors raised by the project store.

Every message is written for a biologist: it says what happened and what to do next.
"""

from __future__ import annotations


class ProjectError(Exception):
    """Base class for every problem the project store reports."""


class NotAProject(ProjectError):
    """The folder does not contain a vole project."""


class ProjectExists(ProjectError):
    """The folder already contains a vole project."""


class SchemaTooNew(ProjectError):
    """The project was saved by a newer version of the software."""


class NotFound(ProjectError):
    """A subject, video, arena, run or similar item does not exist."""


class AlreadyExists(ProjectError):
    """An item with the same unique name already exists."""


class VideoNotFound(ProjectError):
    """The video file is not where the project expects it."""


class FingerprintMismatch(ProjectError):
    """A replacement video is not the same recording as the original."""


class RunStateError(ProjectError):
    """An analysis run was asked to change state in a way that is not allowed."""
