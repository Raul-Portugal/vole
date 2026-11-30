import numpy as np

from vole.pose.doubt import MISSING, TOGETHER, UNSURE, doubtful_moments, frame_doubt, has_pose_doubt
from vole.tracks import FrameState, Tracks

FPS = 10.0


def _tracks(n: int = 100, pose: bool = True) -> Tracks:
    tr = Tracks.empty(np.arange(n) / FPS, keypoints=["body_centre", "nose", "tail_base", "left_ear"],
                      attrs={"pose_model": "test"} if pose else {})
    tr.state[:] = FrameState.GOOD
    tr.position[:, 0, 0] = [100, 100]
    tr.position[:, 0, 1] = [120, 100]
    tr.position[:, 0, 2] = [80, 100]
    tr.position[:, 0, 3] = [115, 95]
    tr.confidence[:, 0, :] = 0.9
    tr.confidence[:, 0, 3] = 0.1  # the ears never count
    return tr


def test_only_pose_runs() -> None:
    assert has_pose_doubt(_tracks())
    assert not has_pose_doubt(_tracks(pose=False))
    assert doubtful_moments(_tracks(pose=False)) == ([], 0)


def test_sure_run_lists_nothing() -> None:
    assert doubtful_moments(_tracks()) == ([], 0)


def test_moments_ranked_worst_first() -> None:
    tr = _tracks()
    tr.confidence[10:13, 0, 1] = 0.4  # unsure nose, 0.3 s
    tr.confidence[40:42, 0, 2] = 0.25  # less sure tail base
    tr.confidence[42, 0, 2] = 0.45  # same moment
    tr.position[70:75, 0, 1] = np.nan  # nose left out
    tr.position[90:92, 0, 1] = [82, 100]  # nose on the tail base
    moments, total = doubtful_moments(tr)
    assert total == 4
    assert [m.reason for m in moments] == [MISSING, TOGETHER, UNSURE, UNSURE]
    assert (moments[0].start_frame, moments[0].stop_frame) == (70, 74)
    assert (moments[2].start_frame, moments[2].stop_frame) == (40, 42)
    assert abs(moments[2].doubt - 0.75) < 1e-6
    assert moments[2].worst_frame == 40 and moments[1].worst_frame == 90
    assert moments[3].start_s == 1.0
    assert doubtful_moments(tr, n=2)[1] == 4 and len(doubtful_moments(tr, n=2)[0]) == 2


def test_close_runs_join_and_window_limits() -> None:
    tr = _tracks()
    tr.confidence[[10, 13], 0, 1] = 0.3  # 0.3 s apart: one moment
    tr.confidence[60, 0, 1] = 0.3
    moments, total = doubtful_moments(tr)
    assert total == 2 and (moments[0].start_frame, moments[0].stop_frame) == (10, 13)
    assert doubtful_moments(tr, window_s=(5.0, 10.0))[1] == 1


def test_not_found_is_not_doubtful() -> None:
    tr = _tracks()
    tr.state[20:30] = FrameState.NOT_FOUND
    tr.position[20:30] = np.nan
    doubt, _ = frame_doubt(tr)
    assert np.isnan(doubt[20:30]).all()
    assert doubtful_moments(tr) == ([], 0)
