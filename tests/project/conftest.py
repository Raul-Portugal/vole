from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from vole.project import Project


def video_kwargs(**over: Any) -> dict[str, Any]:
    kw: dict[str, Any] = {
        "n_frames": 100,
        "duration_s": 4.0,
        "width": 640,
        "height": 480,
        "nominal_fps": 25.0,
        "size_bytes": 123,
    }
    kw.update(over)
    return kw


@pytest.fixture
def project(tmp_path: Path) -> Iterator[Project]:
    with Project.create(tmp_path / "Study.vole", "Study") as p:
        yield p


@pytest.fixture
def video_id(project: Project, tmp_path: Path) -> int:
    f = tmp_path / "videos" / "a.mp4"
    f.parent.mkdir()
    f.write_bytes(b"x")
    return project.add_video(f, "fp-a", **video_kwargs())
