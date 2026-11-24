"""Running DeepLabCut from Vole in the user's own installation: the protocol with a stand-in DeepLabCut (none is
installed here), matching results files to videos, and the refusals in words."""

from __future__ import annotations

import sys
import textwrap

import pytest

from vole.pose.deeplabcut_run import (
    SUPERANIMAL,
    check_environment,
    results_for_videos,
    run_deeplabcut,
)

# a stand-in for DeepLabCut: writes a results .csv the way DeepLabCut's analyze_videos does (save_as_csv) and an .h5
# for SuperAnimal, whose csv the helper makes; "bad" in a video's name fails, as a real error would
STAND_IN = textwrap.dedent('''
    __version__ = "9.9.9-test"
    import os

    def _write(video, dest, scorer):
        stem = os.path.splitext(os.path.basename(video))[0]
        if "bad" in stem:
            raise RuntimeError("could not read this video")
        print(" 50%|#####     | 5/10 [00:01<00:01]", flush=True)
        path = os.path.join(dest, stem + scorer + ".csv")
        with open(path, "w") as f:
            f.write("scorer," + ",".join([scorer] * 3) + "\\n")
            f.write("bodyparts,nose,nose,nose\\n")
            f.write("coords,x,y,likelihood\\n")
            for i in range(5):
                f.write(f"{i},{10 + i},{20 + i},0.99\\n")
        return path

    def analyze_videos(config, videos, shuffle=1, save_as_csv=True, destfolder=None):
        for v in videos:
            _write(v, destfolder, "DLC_resnet50_testshuffle1_1000")

    def video_inference_superanimal(videos, name, model_name=None, detector_name=None, dest_folder=None,
                                    video_adapt=False):
        for v in videos:
            csv = _write(v, dest_folder, "_superanimal_topviewmouse_hrnetw32")
            os.rename(csv, csv[:-4] + ".h5.csvtmp")  # the helper must make the csv from the h5
            import shutil
            shutil.move(csv[:-4] + ".h5.csvtmp", csv[:-4] + ".h5")
''')


@pytest.fixture
def stand_in(tmp_path):
    folder = tmp_path / "standin"
    folder.mkdir()
    (folder / "deeplabcut.py").write_text(STAND_IN, encoding="utf-8")
    # pandas.read_hdf on the stand-in's ".h5" (really a csv): a stand-in pandas that reads it back as a csv
    (folder / "pandas.py").write_text(textwrap.dedent('''
        class _Frame:
            def __init__(self, text):
                self.text = text
            def to_csv(self, path):
                open(path, "w").write(self.text)
        def read_hdf(path):
            return _Frame(open(path).read())
    '''), encoding="utf-8")
    return [str(folder)]


def test_the_environment_is_checked_in_words(tmp_path, stand_in):
    env = check_environment(sys.executable, tmp_path / "work", _sys_path=stand_in)
    assert env.ok and env.version == "9.9.9-test" and "DeepLabCut 9.9.9-test found" in env.words
    missing = check_environment(tmp_path / "nothing.exe", tmp_path / "work")
    assert not missing.ok and "no program" in missing.words
    without = check_environment(sys.executable, tmp_path / "work2")  # this Python has no DeepLabCut
    assert not without.ok and "could not be imported" in without.words


def test_a_project_runs_over_the_videos_and_their_files_come_back(tmp_path, stand_in):
    videos = [tmp_path / "mouse1.mp4", tmp_path / "mouse10.mp4", tmp_path / "bad_mouse.mp4"]
    for v in videos:
        v.write_bytes(b"")
    config = tmp_path / "config.yaml"
    config.write_text("Task: test\n", encoding="utf-8")
    seen = []
    run = run_deeplabcut(sys.executable, videos, tmp_path / "dlc", config=config, _sys_path=stand_in,
                         progress=lambda f, w: seen.append((round(f, 3), w)))
    assert run.version == "9.9.9-test" and not run.stopped
    assert set(run.results) == {str(videos[0].resolve()), str(videos[1].resolve())}
    assert "could not read this video" in run.failed[str(videos[2].resolve())]
    assert any("50%" in w for _, w in seen) and seen[-1][0] <= 1.0
    found = results_for_videos(tmp_path / "dlc", videos)
    assert found[str(videos[0])].name.startswith("mouse1DLC") and found[str(videos[1])].name.startswith("mouse10DLC")
    assert str(videos[2]) not in found


def test_superanimal_results_are_turned_into_csv(tmp_path, stand_in):
    video = tmp_path / "pair.mp4"
    video.write_bytes(b"")
    run = run_deeplabcut(sys.executable, [video], tmp_path / "dlc", superanimal=SUPERANIMAL, _sys_path=stand_in)
    files = run.results[str(video.resolve())]
    assert len(files) == 1 and files[0].endswith(".csv")


def test_one_model_at_a_time_is_asked_for(tmp_path):
    with pytest.raises(ValueError, match="either"):
        run_deeplabcut(sys.executable, [], tmp_path, config=None, superanimal=None)
    with pytest.raises(ValueError, match="no config.yaml"):
        run_deeplabcut(sys.executable, [], tmp_path, config=tmp_path / "missing.yaml")


def test_a_file_named_after_another_video_is_not_taken(tmp_path):
    """Review of 2026-11-24: mouse1 alone in the list must not take mouse10's newer file."""
    import time

    folder = tmp_path / "dlc"
    folder.mkdir()
    (folder / "mouse1DLC_resnet50_x.csv").write_text("x")
    time.sleep(0.05)
    (folder / "mouse10DLC_resnet50_x.csv").write_text("x")
    found = results_for_videos(folder, [tmp_path / "mouse1.mp4"])
    assert found[str(tmp_path / "mouse1.mp4")].name == "mouse1DLC_resnet50_x.csv"
    assert results_for_videos(folder, [tmp_path / "a" / "mouse1.mp4", tmp_path / "b" / "mouse1.mp4"]) == {}


def test_two_videos_of_one_name_are_refused(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text("x")
    with pytest.raises(ValueError, match="two videos are called"):
        run_deeplabcut(sys.executable, [tmp_path / "a" / "m.mp4", tmp_path / "b" / "m.mp4"], tmp_path, config=config)
