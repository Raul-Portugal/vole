"""Session interface for points from DeepLabCut/SLEAP and for a pose model (Run step). No screens."""

from __future__ import annotations

import queue
import threading
from pathlib import Path

import numpy as np
import pytest

from vole.app.arena_fit import OpenFieldFit
from vole.app.session import Session
from vole.pose.importers import ImportProblem

REPO = Path(__file__).resolve().parents[2]
VIDEO = REPO / "eval" / "data" / "sturman" / "OFT_11.mp4"
CSV = REPO / "eval" / "data" / "sturman_dlc" / "OFT" / "OFT_11.csv"
need_sturman = pytest.mark.skipif(not (VIDEO.exists() and CSV.exists()), reason="no Sturman files")


def _session(video: Path, out: Path) -> tuple[Session, str]:
    from vole.video import build_index

    s = Session()
    s.out_dir = out
    s.add_video(video)
    s.set_index(str(video), build_index(video))
    s.set_assay_choice("open_field")
    return s, str(video)


def _write_csv(path: Path, n: int, centre_name: str = "bodycentre") -> None:
    lines = ["scorer,s,s,s,s,s,s", f"bodyparts,nose,nose,nose,{centre_name},{centre_name},{centre_name}",
             "coords,x,y,likelihood,x,y,likelihood"]
    lines += [f"{i},{50 + i},60,0.99,{40 + i},60,0.99" for i in range(n)]
    path.write_text("\n".join(lines) + "\n")


def test_points_file_choices_and_job(qapp, numbered_video, tmp_path) -> None:  # noqa: ANN001
    s, key = _session(numbered_video[0], tmp_path)
    csv = tmp_path / "v.csv"
    _write_csv(csv, 50, centre_name="centre")
    assert s.read_points_file(csv).points == ["nose", "centre"]
    with pytest.raises(ImportProblem, match="body centre"):
        s.set_points_file(key, csv)
    seen = []
    s.changed.connect(seen.append)
    notes = s.set_points_file(key, csv, {"mapping": {"body_centre": "centre"}, "frame_offset": 0})
    assert "tracking" in seen and isinstance(notes, list)
    p = s.job_points(key)
    assert p["import"]["options"]["mapping"] == {"body_centre": "centre"} and len(p["import"]["sha256"]) == 64
    s.set_points_file(key, None)
    assert s.job_points(key) is None


def test_pose_model_choice(qapp, numbered_video, tmp_path) -> None:  # noqa: ANN001
    s, key = _session(numbered_video[0], tmp_path)
    bad = tmp_path / "x.onnx"
    bad.write_bytes(b"not a model")
    with pytest.raises(ValueError, match="cannot be used as a pose model"):
        s.set_pose_model(bad)
    assert s.pose_model == "" and s.job_points(key) is None


def test_saved_session_keeps_points_and_model(qapp, numbered_video, tmp_path) -> None:  # noqa: ANN001
    from vole.app.saved_session import open_session, save_session

    s, key = _session(numbered_video[0], tmp_path)
    csv = tmp_path / "v.csv"
    _write_csv(csv, 50)
    s.set_points_file(key, csv, {"frame_offset": 2})
    s.pose_model, s.pose_model_sha256 = str(tmp_path / "m.onnx"), "ab" * 32
    path = save_session(s)
    t = Session()
    open_session(t, path)
    e = t.video(key)
    assert e.points_file == str(csv.resolve()) and e.points_options == {"frame_offset": 2}
    assert t.pose_model == s.pose_model and t.job_points(key)["import"]["sha256"] == e.points_sha256


@pytest.mark.slow
@need_sturman
def test_worker_runs_an_import_job_on_a_real_video(qapp, tmp_path) -> None:  # noqa: ANN001
    from vole.app.jobs import Job, run_job
    from vole.pose.importers import read_dlc_results

    s, key = _session(VIDEO, tmp_path)
    t = read_dlc_results(CSV)
    corners = [tuple(float(v) for v in np.nanmedian(t.xy[:, 0, t.points.index(p)], axis=0))
               for p in ("tl", "tr", "br", "bl")]
    s.fit = OpenFieldFit(corners=corners, side_cm=42.0)
    s.set_points_file(key, CSV, {"frame_offset": 1})
    job = Job(key=key, video=str(VIDEO), arena=s.arena(key).to_dict(), definition=s.definition().to_dict(),
              polarity=s.polarity, animal_length_cm=s.animal_length_cm, out_dir=str(tmp_path / "out"),
              points=s.job_points(key))
    q: queue.Queue = queue.Queue()
    run_job(job, q, threading.Event())
    msgs = []
    while not q.empty():
        msgs.append(q.get())
    done = [m for m in msgs if m[0] == "done"]
    assert done, msgs[-3:]
    import json

    rec = json.loads(Path(done[0][2]["run_record"]).read_text())
    assert rec["tracker"]["import"]["file"] == "OFT_11.csv" and rec["tracker"]["import"]["frame_offset"] == 1


def test_batch_request_with_points_is_its_own_analysis(tmp_path, numbered_video) -> None:  # noqa: ANN001
    from vole.arena import open_field
    from vole.batch import open_project, request, tracking_key
    from vole.measures.definitions import open_field as of_def

    project = open_project(tmp_path / "p")
    arena = open_field([[0, 0], [100, 0], [100, 100], [0, 100]], side_cm=40)
    a = request(project, numbered_video[0], arena, of_def())
    b = request(project, numbered_video[0], arena, of_def(), points={"pose_model": {"path": "m.onnx", "sha256": "x"}})
    assert a != b
    assert tracking_key(project.get_run(b).record)["points"] == {"pose_model": {"path": "m.onnx", "sha256": "x"}}
