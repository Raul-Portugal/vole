"""Adapting a pose model to the user's videos: the core rules, the session's request and the Run step."""

from __future__ import annotations

import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from vole.app.page_run import RunPage
from vole.app.pose_dialogs import model_words
from vole.pose.adapt import cannot_adapt, frames_to_guess, weights_path
from vole.pose.general import general_model_path
from vole.tracks import FrameState, Tracks, save_tracks

from .test_pose_screens import _session

GENERAL = general_model_path()
needs_general = pytest.mark.skipif(GENERAL is None or weights_path(GENERAL) is None,
                                   reason="no general pose model with its weights here")


def test_frames_spread_over_each_animal() -> None:
    tr = Tracks.empty(np.arange(100) / 10.0, individuals=["a", "b"])
    tr.state[:] = FrameState.GOOD
    tr.position[:, :, 0] = [50, 50]
    tr.state[:50, 1] = FrameState.NOT_FOUND
    tr.position[:50, 1] = np.nan
    picks = frames_to_guess(tr, 10)
    a = [r for r, i in picks if i == 0]
    b = [r for r, i in picks if i == 1]
    assert len(a) == 5 and a[0] == 0 and a[-1] == 99
    assert len(b) == 5 and min(b) >= 50
    assert picks == sorted(picks)


def test_cannot_adapt_says_why(tmp_path) -> None:  # noqa: ANN001
    onnx = tmp_path / "m.onnx"
    onnx.write_bytes(b"x")
    assert "training weights" in cannot_adapt(onnx, "cuda")
    onnx.with_suffix(".pt").write_bytes(b"x")
    assert cannot_adapt(onnx, "cuda") == ""
    assert "graphics card" in cannot_adapt(onnx, "")
    assert "training weights" in cannot_adapt(None, "cuda")


def test_an_adapted_model_is_described_as_one() -> None:
    card = {"skeleton": {"points": ["nose", "tail_base"]}, "trained": {"frames": 300},
            "adapted": {"videos": ["a.mp4", "b.mp4"], "frames_kept": 300}}
    words = model_words(card)
    assert words.startswith("2 points, the general model adapted to these 2 videos on 300 frames")
    assert "ten hand-labelled frames" in words and "error was not measured" not in words
    card["adapted"]["videos"] = ["a.mp4"]
    assert "adapted to this video" in model_words(card)


def _done_result(s, key: str, tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    tracks = tmp_path / "v_tracks.nc"
    save_tracks(Tracks.empty(np.arange(5) / 10.0), tracks)
    r = SimpleNamespace(paths={"tracks": str(tracks)})
    monkeypatch.setattr(s, "done_results", lambda: [(s.video(key), r)])


@needs_general
def test_the_request_names_the_model_and_the_videos(qapp, numbered_video, tmp_path, monkeypatch) -> None:  # noqa: ANN001
    s, key = _session(numbered_video[0], tmp_path)
    with pytest.raises(ValueError, match="choose a pose model"):
        s.adaptation_request(device="cuda")
    bare = tmp_path / "bare"
    bare.mkdir()
    for suffix in (".onnx", ".json"):
        shutil.copy(GENERAL.with_suffix(suffix), bare / f"m{suffix}")
    s.set_pose_model(bare / "m.onnx")
    with pytest.raises(ValueError, match="training weights"):
        s.adaptation_request(device="cuda")
    s.set_pose_model(GENERAL)
    with pytest.raises(ValueError, match="graphics card"):
        s.adaptation_request(device="")
    with pytest.raises(ValueError, match="analyse the videos with the pose model first"):
        s.adaptation_request(device="cuda")
    _done_result(s, key, tmp_path, monkeypatch)
    req = s.adaptation_request("x", device="cuda")
    assert req["model"] == s.pose_model and req["name"] == "x"
    assert req["videos"] == [(str(numbered_video[0]), str(tmp_path / "v_tracks.nc"))]
    assert Path(req["out_dir"]) == tmp_path / "pose_models"


@needs_general
def test_run_step_offers_adapting_only_when_it_can(qapp, numbered_video, tmp_path, monkeypatch) -> None:  # noqa: ANN001
    s, key = _session(numbered_video[0], tmp_path)
    page = RunPage(s)
    page.refresh()
    page._gpu_device = "cuda"
    page._update()
    assert not page.adapt_button.isVisibleTo(page) and not page.adapt_words.isVisibleTo(page)  # outline only
    page.set_model(GENERAL)
    assert page.adapt_button.isVisibleTo(page) and not page.adapt_button.isEnabled()
    assert page.adapt_words.text().startswith("Once the videos are analysed with this model")
    page._gpu_device = ""
    page._update()
    assert not page.adapt_button.isEnabled() and "training add-on" in page.adapt_words.text()
    page._gpu_device = "cuda"
    _done_result(s, key, tmp_path, monkeypatch)
    page._update()
    assert page.adapt_button.isEnabled() and "guesses on this video, no labelling" in page.adapt_words.text()
    # progress, then the adapted model becomes the one in use (here: the general model's file stands in)
    page._adapt_started = 0.0
    page._adapt_progress(300, 3000, 0.1)
    assert page.adapt_words.text().startswith("Adapting the model: step 300 of 3000.")
    page._adapt_done(str(GENERAL), {"trained": {"steps": 3000, "steps_planned": 3000}})
    assert "it is now the model in use. Press Start" in page.adapt_words.text()
    page._adapt_failed("Not adapted: too few frames.")
    assert page.adapt_words.text() == "Not adapted: too few frames."
    page.set_model(None)
    assert not page.adapt_words.isVisibleTo(page)
    page.shutdown()
