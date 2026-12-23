"""A table of every frame's timestamp, built once per video without decoding.

Why this exists: a video's frame rate is a label, not a promise. Cameras drop frames, and then
``frame number / frame rate`` gives the wrong time. Each frame carries its own presentation
timestamp (PTS); this module reads them all and everything else in the package takes time from
here.

Frame numbers in this package always mean *presentation order*: frame 0 is shown first.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import av
import numpy as np

INDEX_VERSION = 2
_FINGERPRINT_CHUNK = 4 * 1024 * 1024


def fingerprint(path: str | os.PathLike) -> str:
    """A quick identity for a video file: its size plus a hash of its first and last 4 MiB.

    Two files with the same fingerprint are, for practical purposes, the same recording. It is
    quick enough to compute on every open, even for multi-gigabyte files.
    """
    path = Path(path)
    size = path.stat().st_size
    h = hashlib.sha256()
    h.update(str(size).encode())
    with open(path, "rb") as f:
        h.update(f.read(_FINGERPRINT_CHUNK))
        if size > 2 * _FINGERPRINT_CHUNK:
            f.seek(size - _FINGERPRINT_CHUNK)
            h.update(f.read(_FINGERPRINT_CHUNK))
    return f"v1-{size}-{h.hexdigest()[:32]}"


@dataclass(frozen=True)
class TimingReport:
    """How regular a video's frame timing is."""

    n_frames: int
    duration_s: float  # first frame to last frame, plus one typical interval
    typical_interval_s: float  # the median time between frames
    nominal_fps: float  # what the file claims
    measured_fps: float  # 1 / typical interval
    n_gaps: int  # intervals longer than 1.5x typical: frames were dropped here
    missing_s: float  # total time lost in those gaps
    longest_gap_s: float

    @property
    def missing_fraction(self) -> float:
        return self.missing_s / self.duration_s if self.duration_s > 0 else 0.0

    @property
    def is_regular(self) -> bool:
        return self.n_gaps == 0


@dataclass(frozen=True)
class VideoIndex:
    """Timestamps and keyframe flags for every frame of one video, in presentation order."""

    pts: np.ndarray  # (N,) int64, in units of time_base, increasing
    keyframe: np.ndarray  # (N,) bool
    time_base: Fraction  # seconds per PTS unit
    width: int
    height: int
    nominal_fps: float
    codec: str
    pix_fmt: str
    rotation: int  # degrees the picture should be turned for display (phone videos); 0 if none
    fingerprint: str
    pixel_aspect: float = 1.0  # width of a pixel over its height; 1 unless the file says otherwise (DVD, capture cards)

    def about(self, n_frames: int | None = None) -> dict:
        """What tracks and run records keep about the video."""
        return {"fingerprint": self.fingerprint, "width": self.width, "height": self.height,
                "n_frames": self.n_frames if n_frames is None else int(n_frames),
                **({"pixel_aspect": round(self.pixel_aspect, 4)} if self.pixel_aspect != 1.0 else {})}

    @property
    def n_frames(self) -> int:
        return len(self.pts)

    @property
    def time_s(self) -> np.ndarray:
        """Seconds since the first frame, one per frame, from the stored timestamps."""
        return (self.pts - self.pts[0]).astype(np.float64) * float(self.time_base)

    def frame_of_pts(self, pts: int) -> int:
        """The frame number carrying exactly this timestamp, or -1 if there is none."""
        i = int(np.searchsorted(self.pts, pts))
        return i if i < len(self.pts) and self.pts[i] == pts else -1

    def keyframe_at_or_before(self, i: int) -> int:
        """The nearest frame at or before ``i`` from which decoding can start."""
        k = np.flatnonzero(self.keyframe[: i + 1])
        return int(k[-1]) if len(k) else 0

    def frame_at_time(self, t_s: float) -> int:
        """The last frame shown at or before time ``t_s`` (clamped to the video)."""
        i = int(np.searchsorted(self.time_s, t_s, side="right")) - 1
        return min(max(i, 0), self.n_frames - 1)

    def timing(self) -> TimingReport:
        t = self.time_s
        if len(t) < 2:
            return TimingReport(len(t), 0.0, 0.0, self.nominal_fps, 0.0, 0, 0.0, 0.0)
        dt = np.diff(t)
        typical = float(np.median(dt))
        gaps = dt > 1.5 * typical
        return TimingReport(
            n_frames=len(t),
            duration_s=float(t[-1] + typical),
            typical_interval_s=typical,
            nominal_fps=self.nominal_fps,
            measured_fps=1.0 / typical if typical > 0 else 0.0,
            n_gaps=int(gaps.sum()),
            missing_s=float((dt[gaps] - typical).sum()),
            longest_gap_s=float(dt[gaps].max()) if gaps.any() else 0.0,
        )

    # ------------------------------------------------------------------ cache
    def save(self, path: str | os.PathLike) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".partial.npz")
        np.savez_compressed(
            tmp,
            version=INDEX_VERSION,
            pts=self.pts,
            keyframe=self.keyframe,
            time_base=np.array([self.time_base.numerator, self.time_base.denominator], np.int64),
            size=np.array([self.width, self.height, self.rotation], np.int64),
            nominal_fps=self.nominal_fps,
            pixel_aspect=self.pixel_aspect,
            text=np.array([self.codec, self.pix_fmt, self.fingerprint]),
        )
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str | os.PathLike) -> VideoIndex:
        with np.load(path, allow_pickle=False) as z:
            if int(z["version"]) != INDEX_VERSION:
                raise ValueError("index file is from a different version")
            num, den = (int(v) for v in z["time_base"])
            width, height, rotation = (int(v) for v in z["size"])
            codec, pix_fmt, fp = (str(v) for v in z["text"])
            return cls(
                pts=z["pts"].astype(np.int64),
                keyframe=z["keyframe"].astype(bool),
                time_base=Fraction(num, den),
                width=width,
                height=height,
                nominal_fps=float(z["nominal_fps"]),
                codec=codec,
                pix_fmt=pix_fmt,
                rotation=rotation,
                fingerprint=fp,
                pixel_aspect=float(z["pixel_aspect"]),
            )


class VideoError(Exception):
    """A video could not be opened or read. The message is written for the user."""


_BUILT: dict[tuple, VideoIndex] = {}  # the last few indexes built in this process
_BUILT_MAX = 8


def build_index(path: str | os.PathLike) -> VideoIndex:
    """Read every frame's timestamp from the file. Fast: nothing is decoded.

    An index already built in this process for the same unchanged file (same size and modification
    time) is returned again: one analysis used to read the whole file three times for it (the tracker's
    settings, the tracker, the pose model), minutes for a long video on a network drive."""
    path = Path(path)
    if not path.exists():
        raise VideoError(f"The video file was not found: {path}")
    try:
        st = path.stat()
        key = (str(path.resolve()), st.st_size, st.st_mtime_ns)
    except OSError:
        key = None
    if key is not None and key in _BUILT:
        return _BUILT[key]
    index = _build_index(path)
    if key is not None:
        if len(_BUILT) >= _BUILT_MAX:
            _BUILT.pop(next(iter(_BUILT)))
        _BUILT[key] = index
    return index


def _build_index(path: Path) -> VideoIndex:
    try:
        container = av.open(str(path))
    except av.error.FFmpegError as e:  # corrupt or not a video
        raise VideoError(f"This file could not be opened as a video: {path.name} ({e})") from e
    with container:
        if not container.streams.video:
            raise VideoError(f"This file has no video in it: {path.name}")
        stream = container.streams.video[0]
        pts_list: list[int] = []
        key_list: list[bool] = []
        for packet in container.demux(stream):
            if packet.pts is None or packet.size == 0:
                continue  # end-of-stream marker
            if packet.is_discard or packet.is_corrupt:
                continue
            pts_list.append(packet.pts)
            key_list.append(bool(packet.is_keyframe))
        if not pts_list:
            raise VideoError(f"No frames could be read from this video: {path.name}")
        pts = np.asarray(pts_list, np.int64)
        key = np.asarray(key_list, bool)
        order = np.argsort(pts, kind="stable")  # packets arrive in decode order
        pts, key = pts[order], key[order]
        if np.any(np.diff(pts) <= 0):
            # Two frames claim the same instant. Keep the first; such files are rare and broken.
            keep = np.concatenate([[True], np.diff(pts) > 0])
            pts, key = pts[keep], key[keep]
        ctx = stream.codec_context
        rate = stream.average_rate or stream.guessed_rate
        nominal = float(stream.guessed_rate or rate or 0)
        rotation = 0
        try:
            container.seek(0)
            for frame in container.decode(stream):
                rotation = int(round(getattr(frame, "rotation", 0) or 0)) % 360
                break
        except av.error.FFmpegError:
            pass
        return VideoIndex(
            pts=pts,
            keyframe=key,
            time_base=Fraction(stream.time_base.numerator, stream.time_base.denominator),
            width=int(ctx.width),
            height=int(ctx.height),
            nominal_fps=nominal,
            codec=str(ctx.name),
            pix_fmt=str(ctx.pix_fmt),
            rotation=rotation,
            fingerprint=fingerprint(path),
            pixel_aspect=float(stream.sample_aspect_ratio or ctx.sample_aspect_ratio or 1.0) or 1.0,
        )


def load_or_build_index(path: str | os.PathLike, cache_dir: str | os.PathLike | None = None) -> VideoIndex:
    """Return the index for a video, using a cached copy when the file has not changed."""
    if cache_dir is None:
        return build_index(path)
    fp = fingerprint(path)
    cached = Path(cache_dir) / f"{fp}.index.npz"
    if cached.exists():
        try:
            index = VideoIndex.load(cached)
            if index.fingerprint == fp:
                return index
        except (ValueError, KeyError, OSError):
            pass  # unreadable cache: rebuild
    index = build_index(path)
    index.save(cached)
    return index
