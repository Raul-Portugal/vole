import numpy as np
import pytest

from vole.tracks import (
    BODY_CENTRE,
    NOSE,
    FrameState,
    IntervalLayer,
    Outlines,
    Tracks,
    load_tracks,
    save_tracks,
)


def make_tracks(n_t: int = 50, n_i: int = 2, seed: int = 0) -> Tracks:
    rng = np.random.default_rng(seed)
    # uneven timestamps, as in a video with dropped frames
    dt = np.full(n_t, 1 / 30)
    dt[rng.integers(1, n_t, 5)] = 2 / 30
    time_s = np.cumsum(dt) - dt[0]
    tr = Tracks.empty(time_s, individuals=[f"m{i}" for i in range(n_i)])
    tr.position[:] = rng.uniform(0, 640, tr.position.shape).astype(np.float32)
    tr.confidence[:] = rng.uniform(0, 1, tr.confidence.shape).astype(np.float32)
    tr.state[:] = FrameState.GOOD
    tr.frame_confidence[:] = 0.9
    tr.area[:] = 400.0
    tr.orientation[:] = rng.uniform(-np.pi, np.pi, tr.orientation.shape)
    tr.length[:] = 40.0
    tr.width[:] = 15.0
    # some frames where animal 0 is not found: no position allowed there
    lost = [3, 4, 20]
    tr.state[lost, 0] = FrameState.NOT_FOUND
    tr.position[lost, 0] = np.nan
    tr.confidence[lost, 0] = np.nan
    polys = [[None for _ in range(n_i)] for _ in range(n_t)]
    polys[0][0] = np.array([[1, 2], [3, 4], [5, 6]], np.float32)
    polys[7][1] = np.array([[10, 20], [30, 40], [50, 60], [70, 80]], np.float32)
    tr.outlines = Outlines.from_polygons(polys)
    tr.layers["manual"] = IntervalLayer(
        name="manual", source="manual:tester", start_s=[0.5, 1.0], stop_s=[0.8, 1.4],
        label=["immobile", "immobile"], individual=["m0", "m1"],
    )
    tr.layers["empty"] = IntervalLayer("empty", "auto:none", [], [], [], [])
    tr.attrs = {"video": {"width": 640, "height": 480}, "px_per_cm": 12.5}
    return tr


def assert_same(a: Tracks, b: Tracks) -> None:
    assert a.individuals == b.individuals and a.keypoints == b.keypoints
    for name in ("time_s", "frame", "position", "confidence", "state", "frame_confidence",
                 "area", "orientation", "length", "width"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name), err_msg=name)
        assert getattr(a, name).dtype == getattr(b, name).dtype, name
    np.testing.assert_array_equal(a.outlines.points, b.outlines.points)
    np.testing.assert_array_equal(a.outlines.offsets, b.outlines.offsets)
    assert a.layers.keys() == b.layers.keys()
    for k in a.layers:
        la, lb = a.layers[k], b.layers[k]
        assert (la.name, la.source, la.label, la.individual) == (lb.name, lb.source, lb.label, lb.individual)
        np.testing.assert_array_equal(la.start_s, lb.start_s)
        np.testing.assert_array_equal(la.stop_s, lb.stop_s)
    assert a.attrs == b.attrs


def test_round_trip_is_exact(tmp_path):
    tr = make_tracks()
    path = save_tracks(tr, tmp_path / "sub" / "run.nc")
    assert_same(tr, load_tracks(path))
    assert not (tmp_path / "sub" / "run.nc.partial").exists()


def test_round_trip_with_no_outlines_and_no_layers(tmp_path):
    tr = Tracks.empty(np.arange(10) / 30)
    assert_same(tr, load_tracks(save_tracks(tr, tmp_path / "e.nc")))


def test_outline_lookup():
    tr = make_tracks()
    np.testing.assert_array_equal(tr.outlines.get(0, 0), [[1, 2], [3, 4], [5, 6]])
    assert len(tr.outlines.get(0, 1)) == 0
    assert len(tr.outlines.get(7, 1)) == 4


def test_not_found_frame_may_not_carry_a_position(tmp_path):
    tr = make_tracks()
    tr.position[3, 0, 0] = [10.0, 10.0]  # frame 3 is NOT_FOUND for animal 0
    with pytest.raises(ValueError, match="NOT_FOUND"):
        save_tracks(tr, tmp_path / "bad.nc")


def test_time_must_increase():
    tr = make_tracks()
    tr.time_s[5] = tr.time_s[4]
    with pytest.raises(ValueError, match="increase"):
        tr.validate()


def test_point_and_found_helpers():
    tr = make_tracks()
    assert tr.point(NOSE, 1).shape == (tr.n_frames, 2)
    assert not tr.found(0)[3] and tr.found(0)[5]
    with pytest.raises(KeyError):
        tr.point("left_ear")
    assert tr.has_keypoint(BODY_CENTRE)


def test_opens_in_xarray_with_movement_layout(tmp_path):
    xr = pytest.importorskip("xarray")
    tr = make_tracks()
    path = save_tracks(tr, tmp_path / "x.nc")
    with xr.open_dataset(path, engine="h5netcdf") as ds:
        assert ds["position"].dims == ("time", "space", "keypoint", "individual")
        assert ds["confidence"].dims == ("time", "keypoint", "individual")
        assert list(ds["space"].values) == ["x", "y"]
        assert list(ds["keypoint"].values) == tr.keypoints
        assert list(ds["individual"].values) == tr.individuals
        np.testing.assert_allclose(ds["time"].values, tr.time_s)
        x = ds["position"].sel(space="x", keypoint=NOSE, individual="m1").values
        np.testing.assert_array_equal(x, tr.point(NOSE, 1)[:, 0])
        assert ds.attrs["ds_type"] == "poses"


def test_file_passes_the_movement_package_own_check(tmp_path):
    """Runs only where `movement` is installed (it is not a dependency; checked by hand with
    movement 0.18.0 on 2026-11-13)."""
    pytest.importorskip("movement")
    xr = pytest.importorskip("xarray")
    from movement.validators.datasets import ValidPosesInputs

    path = save_tracks(make_tracks(), tmp_path / "m.nc")
    with xr.open_dataset(path, engine="h5netcdf") as ds:
        ValidPosesInputs.validate(ds)
