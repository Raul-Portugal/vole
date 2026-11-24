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


def test_a_folder_of_results_gives_each_video_its_own_file(qapp, numbered_video, tmp_path) -> None:  # noqa: ANN001
    """Second review (2026-11-24): a whole folder of DeepLabCut results at once, matched by file name, one set of
    choices for all; a video without a file keeps Vole's tracking."""
    import shutil

    from vole.app.page_run import RunPage
    from vole.video import build_index

    s = Session()
    s.out_dir = tmp_path / "out"
    names = ["mouse1", "mouse10", "mouse2"]
    for n in names:
        v = tmp_path / f"{n}.mp4"
        shutil.copy(numbered_video[0], v)
        s.add_video(v)
        s.set_index(str(v), build_index(v))
    s.set_assay_choice("open_field")
    results = tmp_path / "dlc"
    results.mkdir()
    for n in ("mouse1", "mouse10"):  # DeepLabCut names its files after the video
        _write_csv(results / f"{n}DLC_resnet50_testshuffle1_1000.csv", 50)
    (results / "mouse1DLC_resnet50_testshuffle1_1000.h5").write_bytes(b"")  # its .h5 is left alone
    files = s.points_files_in(results)
    keys = {Path(k).stem: k for k in files}
    assert set(keys) == {"mouse1", "mouse10"}
    assert files[keys["mouse1"]].name.startswith("mouse1DLC") and files[keys["mouse1"]].suffix == ".csv"
    page = RunPage(s)
    dialog = page.use_points_files(files)
    assert dialog is not None and any("1 more video" in w.text() for w in dialog.findChildren(type(dialog.status)))
    assert "No results file for mouse2.mp4" in dialog.notes_label.text()
    assert dialog.apply()
    assert all(s.job_points(k) is not None for k in keys.values())
    third = next(v.key for v in s.good_videos if v.path.stem == "mouse2")
    assert s.job_points(third) is None  # no file: tracked by Vole
    dialog.close()


def test_the_deeplabcut_window_hands_its_files_on_and_says_what_failed(qapp, numbered_video, tmp_path,
                                                                     monkeypatch) -> None:  # noqa: ANN001
    import shutil

    from vole.app.deeplabcut_dialog import DeepLabCutDialog
    from vole.pose.deeplabcut_run import DlcRun
    from vole.video import build_index

    monkeypatch.setenv("VOLE_CONFIG_DIR", str(tmp_path / "config"))
    s = Session()
    s.out_dir = tmp_path / "out"
    for n in ("a", "b"):
        v = tmp_path / f"{n}.mp4"
        shutil.copy(numbered_video[0], v)
        s.add_video(v)
        s.set_index(str(v), build_index(v))
    dialog = DeepLabCutDialog(s)
    assert not dialog.run_button.isEnabled()  # DeepLabCut not checked yet
    assert "Check your DeepLabCut first" in dialog.run_words.text()
    dest = dialog._dest()
    dest.mkdir(parents=True)
    _write_csv(dest / "aDLC_resnet50_xshuffle1_100.csv", 50)
    got = []
    dialog.files_ready.connect(got.append)
    run = DlcRun(results={str((tmp_path / "a.mp4").resolve()): [str(dest / "aDLC_resnet50_xshuffle1_100.csv")]},
                 failed={str((tmp_path / "b.mp4").resolve()): "RuntimeError: out of memory"}, version="3.0.0")
    dialog._finished(run)
    assert "DeepLabCut 3.0.0 gave points for 1 video" in dialog.run_words.text()
    assert "b.mp4: RuntimeError: out of memory" in dialog.problem.text()
    assert len(got) == 1 and len(got[0]) == 1
    dialog.close()
