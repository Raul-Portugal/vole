"""Workers that misbehave, for the tests of the batch runner (importable by a spawned process)."""

import os
import time


def crash(project_dir, worker_id, stop):  # noqa: ANN001, ARG001
    from vole.project import Project

    Project.open(project_dir).claim_next_run(worker_id)
    os._exit(3)


def hang(project_dir, worker_id, stop):  # noqa: ANN001, ARG001
    from vole.project import Project

    project = Project.open(project_dir)
    run = project.claim_next_run(worker_id)
    project.set_progress(run.id, 0.1, worker_id)
    time.sleep(600)
