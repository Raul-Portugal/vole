"""Helper run in separate processes by the concurrency test (must be importable)."""

from __future__ import annotations

from typing import Any

from vole.project import Project


def claim_all(project_path: str, worker_id: str, out_queue: Any) -> None:
    """Claim runs until none are left, then report the claimed ids."""
    claimed: list[int] = []
    with Project.open(project_path) as project:
        while (run := project.claim_next_run(worker_id)) is not None:
            claimed.append(run.id)
            project.finish_run(run.id, f"tracks/{run.id}.h5")
    out_queue.put((worker_id, claimed))
