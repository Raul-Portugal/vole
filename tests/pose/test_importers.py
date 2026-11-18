"""Importing DeepLabCut and SLEAP results and labels."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest

from vole.pose.importers import (
    ImportProblem,
    guess_standard_points,
    read_dlc_labels,
    read_dlc_results,
    read_pose_file,
    read_sleap_analysis,
    suggest_frame_offset,
    table_to_tracks,
)
from vole.tracks.model import BODY_CENTRE, NOSE, TAIL_BASE, FrameState

REPO = Path(__file__).resolve().parents[2]
STURMAN = REPO / "eval" / "data" / "sturman"
STURMAN_DLC = REPO / "eval" / "data" / "sturman_dlc"
DLC_OF = REPO / "eval" / "data" / "dlc-openfield" / "openfield-Pranav-2018-08-20"


def _write_single(path: Path, n: int = 5) -> None:
    parts = ["nose", "bodycentre", "tailbase"]
    lines = ["scorer," + ",".join(["DLC_x"] * 9),
             "bodyparts," + ",".join(p for p in parts for _ in range(3)),
             "coords," + ",".join(["x", "y", "likelihood"] * 3)]
    for r in range(n):
        vals = []
        for k, _ in enumerate(parts):
            vals += [10 + r + 20 * k, 50.0, 0.99 if r != 2 else 0.1]
        lines.append(f"{r}," + ",".join(str(v) for v in vals))
    path.write_text("\n".join(lines) + "\n")


def test_single_animal_results(tmp_path: Path) -> None:
    p = tmp_path / "videoDLC_resnet50.csv"
    _write_single(p)
    t = read_dlc_results(p)
    assert t.points == ["nose", "bodycentre", "tailbase"] and t.individuals == ["animal_1"]
    assert t.xy.shape == (5, 1, 3, 2) and t.score[0, 0, 0] == pytest.approx(0.99)
    tr = table_to_tracks(t, np.arange(6) / 25.0)
    assert tr.keypoints[:3] == [BODY_CENTRE, NOSE, TAIL_BASE]
    assert tr.point(BODY_CENTRE)[1].tolist() == [31.0, 50.0]
    # a low score is missing, never a guessed position
    assert np.isnan(tr.point(BODY_CENTRE)[2]).all() and tr.state[2, 0] == FrameState.NOT_FOUND
    # the video's sixth frame has no row
    assert tr.state[5, 0] == FrameState.NOT_FOUND
    assert any("5 frames, the video 6" in n for n in tr.attrs["import_notes"])
    # heading tail base -> nose points left (nose has the smaller x)
    assert tr.orientation[0, 0] == pytest.approx(np.pi)


def test_frame_offset(tmp_path: Path) -> None:
    p = tmp_path / "a.csv"
    _write_single(p)
    tr = table_to_tracks(read_dlc_results(p), np.arange(5) / 25.0, frame_offset=1)
    assert np.isnan(tr.point(NOSE)[0]).all() and tr.point(NOSE)[1, 0] == 10.0
    assert tr.attrs["import_frame_offset"] == 1


def test_body_centre_must_be_named(tmp_path: Path) -> None:
    p = tmp_path / "a.csv"
    p.write_text("scorer,s,s,s\nbodyparts,centre,centre,centre\ncoords,x,y,likelihood\n0,1,2,0.9\n")
    with pytest.raises(ImportProblem, match="body centre"):
        table_to_tracks(read_dlc_results(p), np.array([0.0]))
    tr = table_to_tracks(read_dlc_results(p), np.array([0.0]), mapping={BODY_CENTRE: "centre"})
    assert tr.point(BODY_CENTRE)[0].tolist() == [1.0, 2.0]


def test_ambiguous_centre_is_not_guessed() -> None:
    assert guess_standard_points(["centre", "snout", "Tail_Base"]) == {
        NOSE: "snout", TAIL_BASE: "Tail_Base"}


def test_multi_animal_results(tmp_path: Path) -> None:
    p = tmp_path / "ma.csv"
    p.write_text(
        "scorer,s,s,s,s,s,s,s,s,s\n"
        "individuals,m1,m1,m1,m2,m2,m2,single,single,single\n"
        "bodyparts,spine2,spine2,spine2,spine2,spine2,spine2,cup,cup,cup\n"
        "coords,x,y,likelihood,x,y,likelihood,x,y,likelihood\n"
        "0,1,1,0.9,5,5,0.9,9,9,1\n1,2,2,0.9,6,6,0.9,9,9,1\n"
    )
    t = read_dlc_results(p)
    assert t.individuals == ["m1", "m2"] and t.points == ["spine2"]
    tr = table_to_tracks(t, np.arange(2) / 30.0)
    assert tr.individuals == ["m1", "m2"]
    assert tr.point(BODY_CENTRE, 1)[1].tolist() == [6.0, 6.0]


def test_dlc_h5_refused_in_words(tmp_path: Path) -> None:
    with pytest.raises(ImportProblem, match="csv"):
        read_dlc_results(tmp_path / "x.h5")


def test_labels_three_column_index(tmp_path: Path) -> None:
    p = tmp_path / "CollectedData_me.csv"
    p.write_text(
        "scorer,,,me,me,me,me\nbodyparts,,,nose,nose,tail,tail\ncoords,,,x,y,x,y\n"
        "labeled-data,v1,img001.png,3,4,,\n"
    )
    s = read_dlc_labels(p)
    assert s.points == ["nose", "tail"] and s.frames[0].image == "labeled-data/v1/img001.png"
    assert s.frames[0].xy[0, 0].tolist() == [3.0, 4.0] and np.isnan(s.frames[0].xy[0, 1]).all()


def _write_sleap(path: Path, frames: int = 4) -> None:
    tracks = np.full((2, 2, 3, frames), np.nan, np.float32)  # animals, xy, nodes, frames
    tracks[0, 0, :, :] = 10.0
    tracks[0, 1, :, :] = 20.0
    tracks[1, :, 1, 1] = 99.0
    with h5py.File(path, "w") as f:
        f["tracks"] = tracks
        f["node_names"] = np.array([b"nose", b"thorax", b"tail_base"])
        f["track_names"] = np.array([b"left", b"right"])
        f["point_scores"] = np.full((2, 3, frames), 0.8, np.float32)


def test_sleap_analysis_file(tmp_path: Path) -> None:
    p = tmp_path / "v.analysis.h5"
    _write_sleap(p)
    t = read_pose_file(p)
    assert t.source == "SLEAP" and t.individuals == ["left", "right"]
    assert t.xy.shape == (4, 2, 3, 2)
    tr = table_to_tracks(t, np.arange(4) / 30.0)
    assert tr.point(BODY_CENTRE, 0)[0].tolist() == [10.0, 20.0]  # thorax taken as the body centre
    assert tr.point(BODY_CENTRE, 1)[1].tolist() == [99.0, 99.0]
    assert tr.state[0, 1] == FrameState.NOT_FOUND


def test_sleap_project_file_needs_export(tmp_path: Path) -> None:
    with pytest.raises(ImportProblem, match="Export Analysis"):
        read_pose_file(tmp_path / "labels.slp")
    p = tmp_path / "x.h5"
    with h5py.File(p, "w") as f:
        f["foo"] = np.zeros(3)
    with pytest.raises(ImportProblem):
        read_sleap_analysis(p)


# ------------------------------------------------------------------ real files (skipped if absent)
@pytest.mark.skipif(not (DLC_OF / "labeled-data" / "m1s1").exists(), reason="no DLC open-field set")
def test_real_dlc_labels() -> None:
    s = read_dlc_labels(DLC_OF / "labeled-data" / "m1s1" / "CollectedData_Pranav.csv")
    assert s.points == ["snout", "leftear", "rightear", "tailbase"]
    assert len(s.frames) == 116
    assert s.frames[0].image == "labeled-data/m1s1/img0000.png"
    assert s.frames[0].xy[0, 0].tolist() == pytest.approx([19.333, 388.333])


@pytest.mark.slow
@pytest.mark.skipif(not (STURMAN_DLC / "OFT" / "OFT_11.csv").exists()
                    or not (STURMAN / "OFT_11.mp4").exists(), reason="no Sturman files")
def test_real_dlc_results_on_sturman_video() -> None:
    from vole.pose.importers import import_pose_results

    tr = import_pose_results(STURMAN_DLC / "OFT" / "OFT_11.csv", STURMAN / "OFT_11.mp4")
    assert tr.keypoints[:3] == [BODY_CENTRE, NOSE, TAIL_BASE]
    assert "centre" in tr.keypoints and "tl" in tr.keypoints  # arena points kept, not mistaken
    assert tr.found().mean() > 0.9
    assert np.all(np.diff(tr.time_s) > 0)


@pytest.mark.slow
@pytest.mark.skipif(not (STURMAN_DLC / "OFT" / "OFT_11.csv").exists(), reason="no Sturman files")
def test_offset_suggestion_finds_a_known_shift() -> None:
    t = read_dlc_results(STURMAN_DLC / "OFT" / "OFT_11.csv")
    n = min(t.n_rows, 3000)
    ref = table_to_tracks(t, np.arange(n + 2) / 25.0, frame_offset=2)  # stands in for a tracker
    best, _ = suggest_frame_offset(t, ref, point="bodycentre")
    assert best == 2


@pytest.mark.slow
@pytest.mark.skipif(not (STURMAN_DLC / "OFT" / "OFT_11.csv").exists()
                    or not (STURMAN / "OFT_11.mp4").exists(), reason="no Sturman files")
def test_imported_points_through_the_pipeline_and_reproduced() -> None:
    from vole.arena import open_field
    from vole.measures.definitions import open_field as of_def
    from vole.pipeline import analyse_video, reproduce

    csv_file, video = STURMAN_DLC / "OFT" / "OFT_11.csv", STURMAN / "OFT_11.mp4"
    t = read_dlc_results(csv_file)
    corners = [np.nanmedian(t.xy[:, 0, t.points.index(p)], axis=0) for p in ("tl", "tr", "br", "bl")]
    arena = open_field(corners, side_cm=42.0)
    opts = {"frame_offset": 1, "keep_points": ["earl", "earr"]}
    a = analyse_video(video, arena, of_def(), import_file=csv_file, import_options=opts)
    imp = a.record["tracker"]["import"]
    assert imp["file"] == "OFT_11.csv" and imp["frame_offset"] == 1 and len(imp["sha256"]) == 64
    assert a.tracks.keypoints == ["body_centre", "nose", "tail_base", "earl", "earr"]
    assert a.result.values["distance_total"] > 100
    b = reproduce(video, a.record)
    assert b.result.values == a.result.values


MOVEMENT = REPO / "eval" / "data" / "movement_sleap"


@pytest.mark.slow
@pytest.mark.skipif(not (MOVEMENT / "SLEAP_single-mouse_EPM.analysis.h5").exists(), reason="no movement sample data")
def test_real_sleap_analysis_file() -> None:
    """movement's test data (CC BY 4.0, N. Sirmpilatze, Sainsbury Wellcome Centre): a mouse on a plus maze."""
    from vole.pose.importers import import_pose_results

    t = read_pose_file(MOVEMENT / "SLEAP_single-mouse_EPM.analysis.h5")
    assert t.source == "SLEAP" and t.points == ["snout", "left_ear", "right_ear", "centre", "tail_base", "tail_end"]
    with pytest.raises(ImportProblem, match="body centre"):
        table_to_tracks(t, np.arange(t.n_rows) / 30.0)
    tr = import_pose_results(MOVEMENT / "SLEAP_single-mouse_EPM.analysis.h5", MOVEMENT / "single-mouse_EPM_video.mp4",
                             mapping={BODY_CENTRE: "centre"})
    assert tr.n_frames == t.n_rows == 18485 and tr.found().mean() > 0.95
    assert tr.keypoints[:3] == [BODY_CENTRE, NOSE, TAIL_BASE]
    assert not any("frames, the video" in n for n in tr.attrs["import_notes"])
