"""Reading frames: in order for analysis, and by exact frame number for viewing.

Two promises:

* ``frames()`` yields every frame once, in presentation order, each with its frame number from
  the :class:`~vole.video.index.VideoIndex`. Analysis uses this and never seeks.
* ``read(i)`` returns exactly frame ``i`` - the same picture ``frames()`` would give for ``i``.
  It finds the frame by its timestamp, not by counting, so it cannot be off by one.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import av
import numpy as np

from .index import VideoError, VideoIndex, load_or_build_index

_FORMATS = {"gray": "gray", "rgb": "rgb24", "bgr": "bgr24"}



UNMATCHED_LIMIT = 300  # decoded frames in a row, from the start of a read, none of them in the frame list
DECODE_THREAD_TYPE = "AUTO"  # how the decoder may use threads (FFmpeg's "AUTO", "SLICE", "FRAME"; "NONE": one)

class VideoReader:
    """Frames of one video file, addressed by presentation-order frame number."""

    def __init__(
        self,
        path: str | os.PathLike,
        index: VideoIndex | None = None,
        cache_dir: str | os.PathLike | None = None,
    ) -> None:
        self.path = Path(path)
        self.index = index if index is not None else load_or_build_index(self.path, cache_dir)
        try:
            self._container = av.open(str(self.path))
        except av.error.FFmpegError as e:
            raise VideoError(f"This file could not be opened as a video: {self.path.name} ({e})") from e
        self._stream = self._container.streams.video[0]
        if DECODE_THREAD_TYPE != "NONE":
            self._stream.thread_type = DECODE_THREAD_TYPE
        self._decoder: Iterator[av.VideoFrame] | None = None
        self._next: int | None = None  # frame number the running decoder will produce next

    # ------------------------------------------------------------------ housekeeping
    def close(self) -> None:
        self._decoder = None
        self._container.close()

    def __enter__(self) -> VideoReader:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @property
    def n_frames(self) -> int:
        return self.index.n_frames

    # ------------------------------------------------------------------ decoding
    def _start_decoder_at(self, keyframe: int) -> None:
        """Position the decoder so the next frames come from ``keyframe`` onward."""
        self._container.seek(
            int(self.index.pts[keyframe]), stream=self._stream, backward=True, any_frame=False
        )
        self._decoder = self._container.decode(self._stream)
        self._next = None  # unknown until a frame arrives

    def _decoded(self) -> Iterator[tuple[int, av.VideoFrame]]:
        """Frames from the running decoder, each with its frame number from the index."""
        assert self._decoder is not None
        unknown = 0
        matched = False
        for frame in self._decoder:
            i = self.index.frame_of_pts(frame.pts) if frame.pts is not None else -1
            if i < 0:
                unknown += 1
                if not matched and unknown >= UNMATCHED_LIMIT:
                    # every decoded frame so far is missing from the frame list: the file's frames and its
                    # list disagree throughout (some AVI files), and reading on would find nothing at all
                    # after minutes of silence
                    raise VideoError(
                        f"The frames of {self.path.name} do not match its list of frames, so they cannot be "
                        "timed. Convert the file (for example to MP4 with a video converter) and use the copy.")
                continue  # a frame the index does not know (broken stream); skip it
            matched = True
            self._next = i + 1
            yield i, frame
        self._decoder = None
        self._next = None

    @staticmethod
    def _to_array(frame: av.VideoFrame, fmt: str) -> np.ndarray:
        try:
            return frame.to_ndarray(format=_FORMATS[fmt])
        except KeyError:
            raise ValueError(f"fmt must be one of {sorted(_FORMATS)}") from None

    def frames(
        self, start: int = 0, stop: int | None = None, fmt: str = "gray"
    ) -> Iterator[tuple[int, np.ndarray]]:
        """Yield ``(frame_number, picture)`` for frames ``start`` to ``stop - 1``, in order.

        ``fmt`` is ``"gray"`` (height x width), ``"rgb"`` or ``"bgr"`` (height x width x 3).
        A frame the file cannot produce (damage) is skipped, so callers must use the yielded
        frame number and not count.
        """
        stop = self.n_frames if stop is None else min(stop, self.n_frames)
        if start >= stop:
            return
        self._start_decoder_at(self.index.keyframe_at_or_before(start))
        for i, frame in self._decoded():
            if i < start:
                continue
            if i >= stop:
                break
            yield i, self._to_array(frame, fmt)
        self._decoder = None
        self._next = None

    def read(self, i: int, fmt: str = "gray") -> np.ndarray:
        """Return exactly frame ``i``.

        Reading frames in increasing order (as when playing or stepping forward) continues from
        where the last call stopped, without seeking again.
        """
        if not 0 <= i < self.n_frames:
            raise IndexError(f"frame {i} is outside this video (0 to {self.n_frames - 1})")
        key = self.index.keyframe_at_or_before(i)
        # Continue the running decoder only if the target is ahead of it and no later keyframe
        # would get us there faster.
        if self._decoder is None or self._next is None or not (key <= self._next <= i):
            self._start_decoder_at(key)
        attempt_key = key
        while True:
            for j, frame in self._decoded():
                if j == i:
                    return self._to_array(frame, fmt)
                if j > i:
                    break  # the decoder started after the target: step back a keyframe
            if attempt_key == 0:
                raise VideoError(
                    f"Frame {i} of {self.path.name} could not be decoded. The file may be damaged."
                )
            attempt_key = self.index.keyframe_at_or_before(attempt_key - 1)
            self._start_decoder_at(attempt_key)

    def read_at_time(self, t_s: float, fmt: str = "gray") -> tuple[int, np.ndarray]:
        """The frame on screen at time ``t_s`` (seconds from the first frame)."""
        i = self.index.frame_at_time(t_s)
        return i, self.read(i, fmt)
