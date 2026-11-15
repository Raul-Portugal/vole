"""Reading and writing track files.

One file per video per run: HDF5 in the netCDF-4 layout, with dimensions and variable names
following the ``movement`` package's pose datasets (``position`` over
``time, space, keypoints, individuals``; ``confidence`` over ``time, keypoints, individuals``),
so the file opens directly with ``xarray.open_dataset`` and with ``movement``.
Our extra variables (state, outline, shape measures) sit beside those and are ignored by tools
that do not know them. Behaviour layers live in the ``layers`` group.

Writes are atomic: the file is written under a temporary name and renamed into place, so an
interrupted write can never leave a half-written track file.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import h5netcdf
import h5py
import numpy as np

from .model import IntervalLayer, Outlines, Tracks

FORMAT_NAME = "vole-tracks"
FORMAT_VERSION = 2  # 2: dimensions named 'keypoint' and 'individual', as movement >= 0.17 expects

_PER_ANIMAL = ("frame_confidence", "area", "orientation", "length", "width")
_UNITS = {
    "position": "pixels",
    "confidence": "0-1",
    "frame_confidence": "0-1",
    "area": "pixels^2",
    "orientation": "radians, atan2(dy, dx) from tail base to nose, image coordinates (y down)",
    "length": "pixels",
    "width": "pixels",
}


def _write_strings(group, name: str, dim: str, values: list[str]) -> None:
    var = group.create_variable(name, (dim,), dtype=h5py.string_dtype("utf-8"))
    if len(values):
        var[:] = np.array(values, dtype=object)


def _read_strings(var) -> list[str]:
    out = []
    for v in var[:]:
        out.append(v.decode("utf-8") if isinstance(v, bytes) else str(v))
    return out


def save_tracks(tracks: Tracks, path: str | os.PathLike) -> Path:
    """Write ``tracks`` to ``path`` atomically and return the path."""
    tracks.validate()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")

    n_t, n_i, n_k = tracks.n_frames, tracks.n_individuals, len(tracks.keypoints)
    comp = {"compression": "gzip", "compression_opts": 4, "shuffle": True}

    with h5netcdf.File(tmp, "w") as f:
        f.attrs["format"] = FORMAT_NAME
        f.attrs["format_version"] = FORMAT_VERSION
        f.attrs["ds_type"] = "poses"  # read by the `movement` package
        f.attrs["source_software"] = "vole"
        f.attrs["time_unit"] = "seconds"
        f.attrs["attrs_json"] = json.dumps(tracks.attrs, sort_keys=True)

        f.dimensions["time"] = n_t
        f.dimensions["space"] = 2
        f.dimensions["keypoint"] = n_k
        f.dimensions["individual"] = n_i
        f.dimensions["outline_point"] = None  # variable length
        f.dimensions["outline_offset"] = len(tracks.outlines.offsets)

        t = f.create_variable("time", ("time",), np.float64)
        t[:] = tracks.time_s
        t.attrs["units"] = "seconds"
        t.attrs["long_name"] = "seconds since the first video frame, from frame timestamps"
        _write_strings(f, "space", "space", ["x", "y"])
        _write_strings(f, "keypoint", "keypoint", tracks.keypoints)
        _write_strings(f, "individual", "individual", tracks.individuals)

        v = f.create_variable("frame", ("time",), np.int64)
        v[:] = tracks.frame
        v.attrs["long_name"] = "index of the video frame in presentation order"

        # movement layout: (time, space, keypoint, individual); ours in memory: (T, I, K, 2)
        v = f.create_variable(
            "position", ("time", "space", "keypoint", "individual"), np.float32, **comp
        )
        v[...] = np.transpose(tracks.position, (0, 3, 2, 1))
        v.attrs["units"] = _UNITS["position"]

        v = f.create_variable("confidence", ("time", "keypoint", "individual"), np.float32, **comp)
        v[...] = np.transpose(tracks.confidence, (0, 2, 1))
        v.attrs["units"] = _UNITS["confidence"]

        v = f.create_variable("state", ("time", "individual"), np.uint8, **comp)
        v[...] = tracks.state
        v.attrs["flag_values"] = np.arange(6, dtype=np.uint8)
        v.attrs["flag_meanings"] = "not_analysed good doubtful not_found interpolated corrected"

        for name in _PER_ANIMAL:
            v = f.create_variable(name, ("time", "individual"), np.float32, **comp)
            v[...] = getattr(tracks, name)
            v.attrs["units"] = _UNITS[name]

        n_pts = len(tracks.outlines.points)
        f.resize_dimension("outline_point", n_pts)
        v = f.create_variable("outline_points", ("outline_point", "space"), np.float32, **comp)
        if n_pts:
            v[...] = tracks.outlines.points
        v.attrs["long_name"] = "body outline vertices, all frames one after another"
        v = f.create_variable("outline_offsets", ("outline_offset",), np.int64, **comp)
        v[...] = tracks.outlines.offsets
        v.attrs["long_name"] = (
            "outline for frame t, animal i is outline_points[o[t*n_individuals+i] : o[t*n_individuals+i+1]]"
        )

        signals = f.create_group("signals")
        for name, values in tracks.signals.items():
            v = signals.create_variable(name, ("time", "individual"), np.float32, **comp)
            v[...] = values
        layers = f.create_group("layers")
        for key, layer in tracks.layers.items():
            g = layers.create_group(key)
            g.attrs["name"] = layer.name
            g.attrs["source"] = layer.source
            g.dimensions["interval"] = None
            g.resize_dimension("interval", len(layer.start_s))
            for vname, data in (("start_s", layer.start_s), ("stop_s", layer.stop_s)):
                var = g.create_variable(vname, ("interval",), np.float64)
                if len(data):
                    var[:] = data
                var.attrs["units"] = "seconds"
            _write_strings(g, "label", "interval", layer.label)
            _write_strings(g, "individual", "interval", layer.individual)

    os.replace(tmp, path)
    return path


def load_tracks(path: str | os.PathLike) -> Tracks:
    """Read a track file written by :func:`save_tracks`."""
    with h5netcdf.File(path, "r") as f:
        if f.attrs.get("format") != FORMAT_NAME:
            raise ValueError(f"{path} is not a Vole track file")
        version = int(f.attrs["format_version"])
        if version > FORMAT_VERSION:
            raise ValueError(
                f"{path} was written by a newer version of the software (format {version}); "
                f"this version reads up to format {FORMAT_VERSION}"
            )
        # format 1 used the plural names of older movement versions
        plural = "s" if version < 2 else ""
        individuals = _read_strings(f.variables["individual" + plural])
        keypoints = _read_strings(f.variables["keypoint" + plural])
        layers = {}
        if "layers" in f.groups:
            for key, g in f.groups["layers"].groups.items():
                layers[key] = IntervalLayer(
                    name=str(g.attrs["name"]),
                    source=str(g.attrs["source"]),
                    start_s=np.asarray(g.variables["start_s"][:], np.float64),
                    stop_s=np.asarray(g.variables["stop_s"][:], np.float64),
                    label=_read_strings(g.variables["label"]),
                    individual=_read_strings(g.variables["individual"]),
                )
        tracks = Tracks(
            time_s=np.asarray(f.variables["time"][:], np.float64),
            frame=np.asarray(f.variables["frame"][:], np.int64),
            individuals=individuals,
            keypoints=keypoints,
            position=np.transpose(np.asarray(f.variables["position"][...]), (0, 3, 2, 1)).copy(),
            confidence=np.transpose(np.asarray(f.variables["confidence"][...]), (0, 2, 1)).copy(),
            state=np.asarray(f.variables["state"][...], np.uint8),
            outlines=Outlines(
                points=np.asarray(f.variables["outline_points"][...], np.float32).reshape(-1, 2),
                offsets=np.asarray(f.variables["outline_offsets"][...], np.int64),
                n_individuals=len(individuals),
            ),
            layers=layers,
            attrs=json.loads(f.attrs["attrs_json"]),
            signals={name: np.asarray(v[...], np.float32) for name, v in f.groups["signals"].variables.items()}
            if "signals" in f.groups else {},
            **{n: np.asarray(f.variables[n][...], np.float32) for n in _PER_ANIMAL},
        )
    tracks.validate()
    return tracks
