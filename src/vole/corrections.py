"""Corrections made by a person, kept apart from what the tracker found.

The tracker's output is never changed. A correction is a small record ("on frame 812 the body
centre is here", "from frame 900 to 960 the animal is not visible", "between frames 400 and 430
join the two positions with a straight line"). :func:`apply_corrections` takes the tracker's
tracks and a list of corrections and returns *new* tracks with the corrections applied in order;
removing a correction from the list and applying again undoes it exactly. The list travels with
the result (run record, export), so anyone can see what was changed by hand.

Frames are named by their number in the video (presentation order), not by their row in a
track, so a correction still means the same thing if the track covers a different stretch.

What a correction does to a frame:

* ``set_point`` - the named point is where the user put it; the frame becomes ``CORRECTED``.
  Whatever else the tracker reported for that frame (other points, outline, heading, size) is
  dropped, because it described a shape the user has just said was wrong. Points the user sets
  on a frame that is already corrected are added to it, and once nose and tail base are both
  set the heading is computed from them.
* ``not_visible`` - every frame of the stretch loses its position and becomes ``NOT_FOUND``.
* ``interpolate`` - the frames strictly between the two ends get positions on a straight line
  in time between the positions at the ends, and become ``INTERPOLATED``. Both ends must have a
  position.

Corrections are applied in the order they were made and a later one wins: a straight line
drawn across a stretch earlier marked "not visible" replaces that mark.

Manual tracking (:func:`manual_tracks`) is the same thing starting from nothing: clicks every
few frames, straight lines between them.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any

import numpy as np

from vole.tracks import BODY_CENTRE, NOSE, TAIL_BASE, FrameState, Outlines, Tracks

SET_POINT = "set_point"
NOT_VISIBLE = "not_visible"
INTERPOLATE = "interpolate"
KINDS = (SET_POINT, NOT_VISIBLE, INTERPOLATE)


class CorrectionError(ValueError):
    """A correction that cannot be applied; the message is written for the user."""


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(frozen=True)
class Correction:
    kind: str
    frame: int  # video frame number; the first frame of a stretch
    last_frame: int | None = None  # last frame of a stretch (inclusive); None for one frame
    point: str = BODY_CENTRE
    x: float | None = None  # picture pixels, for set_point
    y: float | None = None
    individual: str = ""  # "" means the first animal
    made_at: str = ""  # when the user made it (UTC), for the record

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise CorrectionError(f"Unknown kind of correction: {self.kind!r}.")
        if self.kind == SET_POINT:
            if self.x is None or self.y is None or not (np.isfinite(self.x) and np.isfinite(self.y)):
                raise CorrectionError("A corrected point needs a position.")
        if self.kind == INTERPOLATE and (self.last_frame is None or self.last_frame <= self.frame):
            raise CorrectionError("A straight line needs two different frames: mark where the stretch "
                                  "starts and where it ends.")
        if self.last_frame is not None and self.last_frame < self.frame:
            raise CorrectionError("A stretch must end on or after the frame it starts on.")

    @property
    def end_frame(self) -> int:
        return self.frame if self.last_frame is None else self.last_frame

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Correction:
        return cls(**{k: data[k] for k in cls.__dataclass_fields__ if k in data})


def set_point(frame: int, x: float, y: float, point: str = BODY_CENTRE, individual: str = "") -> Correction:
    return Correction(SET_POINT, int(frame), None, point, float(x), float(y), individual, _now())


def not_visible(frame: int, last_frame: int | None = None, individual: str = "") -> Correction:
    a, b = int(frame), int(frame if last_frame is None else last_frame)
    return Correction(NOT_VISIBLE, min(a, b), max(a, b), individual=individual, made_at=_now())


def interpolate(frame: int, last_frame: int, point: str = BODY_CENTRE, individual: str = "") -> Correction:
    a, b = sorted((int(frame), int(last_frame)))
    return Correction(INTERPOLATE, a, b, point, individual=individual, made_at=_now())


# ---------------------------------------------------------------------------- applying
def _copy(tracks: Tracks) -> Tracks:
    return Tracks(
        time_s=tracks.time_s.copy(), frame=tracks.frame.copy(), individuals=list(tracks.individuals),
        keypoints=list(tracks.keypoints), position=tracks.position.copy(),
        confidence=tracks.confidence.copy(), state=tracks.state.copy(),
        frame_confidence=tracks.frame_confidence.copy(), area=tracks.area.copy(),
        orientation=tracks.orientation.copy(), length=tracks.length.copy(), width=tracks.width.copy(),
        outlines=Outlines(tracks.outlines.points, tracks.outlines.offsets, tracks.outlines.n_individuals),
        layers=dict(tracks.layers), attrs=dict(tracks.attrs),
        signals={k: v.copy() for k, v in tracks.signals.items()},
    )


def _without_outlines(outlines: Outlines, dropped: np.ndarray) -> Outlines:
    """The same outlines with those of the flagged (frame, animal) slots removed."""
    if not dropped.any():
        return outlines
    counts = np.diff(outlines.offsets)
    keep_points = ~np.repeat(dropped, counts)
    counts = np.where(dropped, 0, counts)
    return Outlines(points=outlines.points[keep_points],
                    offsets=np.concatenate([[0], np.cumsum(counts)]).astype(np.int64),
                    n_individuals=outlines.n_individuals)


def _row(tracks: Tracks, frame: int) -> int:
    row = int(np.searchsorted(tracks.frame, frame))
    if row >= tracks.n_frames or int(tracks.frame[row]) != int(frame):
        raise CorrectionError(f"Frame {frame} of the video was not analysed, so nothing can be changed there.")
    return row


def _animal(tracks: Tracks, name: str) -> int:
    if not name:
        return 0
    try:
        return tracks.individuals.index(name)
    except ValueError:
        raise CorrectionError(f"The tracking of this video has no animal called {name!r}.") from None


def _clear_shape(t: Tracks, rows: slice | int, i: int) -> None:
    for name in ("area", "orientation", "length", "width"):
        getattr(t, name)[rows, i] = np.nan


def apply_corrections(tracks: Tracks, corrections: list[Correction]) -> Tracks:
    """New tracks with ``corrections`` applied in order. ``tracks`` itself is not touched."""
    out = _copy(tracks)
    if not corrections:
        return out
    dropped = np.zeros(tracks.n_frames * tracks.n_individuals, bool)
    n_i = tracks.n_individuals
    for c in corrections:
        i = _animal(out, c.individual)
        if c.kind == SET_POINT:
            row = _row(out, c.frame)
            k = out.keypoint_index(c.point) if out.has_keypoint(c.point) else None
            if k is None:
                raise CorrectionError(f"The tracking of this video has no point called {c.point!r}.")
            if out.state[row, i] != FrameState.CORRECTED:
                out.position[row, i] = np.nan
                out.confidence[row, i] = np.nan
                _clear_shape(out, row, i)
                dropped[row * n_i + i] = True
            out.position[row, i, k] = (c.x, c.y)
            out.confidence[row, i, k] = 1.0
            out.frame_confidence[row, i] = 1.0
            out.state[row, i] = FrameState.CORRECTED
            if out.has_keypoint(NOSE) and out.has_keypoint(TAIL_BASE):
                nose, tail = out.point(NOSE, i)[row], out.point(TAIL_BASE, i)[row]
                if np.isfinite(nose).all() and np.isfinite(tail).all():
                    out.orientation[row, i] = np.arctan2(nose[1] - tail[1], nose[0] - tail[0])
        elif c.kind == NOT_VISIBLE:
            rows = np.flatnonzero((out.frame >= c.frame) & (out.frame <= c.end_frame))
            if len(rows) == 0:
                raise CorrectionError("None of the frames in this stretch was analysed, so nothing can "
                                      "be changed there.")
            out.position[rows, i] = np.nan
            out.confidence[rows, i] = np.nan
            out.frame_confidence[rows, i] = np.nan
            out.state[rows, i] = FrameState.NOT_FOUND
            _clear_shape(out, rows, i)
            dropped[rows * n_i + i] = True
        else:  # INTERPOLATE
            a, b = _row(out, c.frame), _row(out, c.end_frame)
            if not out.has_keypoint(c.point):
                raise CorrectionError(f"The tracking of this video has no point called {c.point!r}.")
            k = out.keypoint_index(c.point)
            pa, pb = out.position[a, i, k].astype(float), out.position[b, i, k].astype(float)
            if not (np.isfinite(pa).all() and np.isfinite(pb).all()):
                raise CorrectionError(
                    "A straight line needs a position at both ends: move the body centre on the first "
                    "and on the last frame of the stretch, then join them.")
            if b - a < 2:
                continue  # neighbouring frames: nothing lies between them
            rows = np.arange(a + 1, b)
            w = (out.time_s[rows] - out.time_s[a]) / (out.time_s[b] - out.time_s[a])
            out.position[rows, i] = np.nan
            out.confidence[rows, i] = np.nan
            out.position[rows, i, k] = pa + w[:, None] * (pb - pa)
            out.frame_confidence[rows, i] = np.nan
            out.state[rows, i] = FrameState.INTERPOLATED
            _clear_shape(out, rows, i)
            dropped[rows * n_i + i] = True
    out.outlines = _without_outlines(tracks.outlines, dropped)
    out.attrs["corrections"] = [c.to_dict() for c in corrections]
    out.validate()
    return out


_POINT_WORDS = {BODY_CENTRE: "body centre", NOSE: "nose", TAIL_BASE: "tail base"}


def describe(correction: Correction, tracks: Tracks | None = None) -> str:
    """One correction in plain words, for a list the user reads. With ``tracks`` the time of the
    frame is added (from its timestamp)."""
    def when(frame: int) -> str:
        if tracks is None:
            return ""
        row = int(np.searchsorted(tracks.frame, frame))
        if row >= tracks.n_frames or int(tracks.frame[row]) != int(frame):
            return ""
        return f" ({float(tracks.time_s[row]):.1f} s)"

    c = correction
    who = f" of {c.individual}" if c.individual else ""
    part = _POINT_WORDS.get(c.point, c.point.replace("_", " "))
    if c.kind == SET_POINT:
        return f"Frame {c.frame}{when(c.frame)}: {part}{who} placed by hand"
    stretch = (f"Frames {c.frame} to {c.end_frame}{when(c.frame)[:-1]} to {when(c.end_frame)[2:]}"
               if when(c.frame) and when(c.end_frame) else f"Frames {c.frame} to {c.end_frame}")
    if c.kind == NOT_VISIBLE:
        if c.end_frame == c.frame:
            return f"Frame {c.frame}{when(c.frame)}: animal{who} marked as not visible"
        return f"{stretch}: animal{who} marked as not visible"
    return f"{stretch}: {part}{who} on a straight line between the two ends"


def corrections_from_attrs(tracks: Tracks) -> list[Correction]:
    """The corrections recorded in corrected tracks (empty for a tracker's own output)."""
    return [Correction.from_dict(d) for d in tracks.attrs.get("corrections", [])]


def count_by_state(tracks: Tracks, individual: int = 0) -> dict[str, int]:
    """How many frames are in each state, by name (``good``, ``corrected`` and so on)."""
    s = tracks.state[:, individual]
    return {state.name.lower(): int((s == state).sum()) for state in FrameState}


# ---------------------------------------------------------------------------- manual tracking
def manual_tracks(
    time_s: np.ndarray, clicks: dict[int, tuple[float, float] | None], frame: np.ndarray | None = None,
    point: str = BODY_CENTRE, scorer: str = "", attrs: dict[str, Any] | None = None,
) -> Tracks:
    """Tracks made by hand: the animal clicked on some frames, straight lines between clicks.

    ``clicks`` maps a video frame number to where the user clicked, or to ``None`` for "the
    animal is not visible on this frame". Between two neighbouring clicks that both have a
    position, the frames in between are filled in on a straight line in time and marked
    ``INTERPOLATED``. Nothing is filled in next to a "not visible" mark, before the first click
    or after the last.
    """
    time_s = np.asarray(time_s, np.float64)
    base = Tracks.empty(time_s, frame, keypoints=(point,),
                        attrs={"tracker": "manual", "scorer": scorer, **(attrs or {})})
    marked = sorted(int(f) for f in clicks)
    corrections: list[Correction] = []
    for f in marked:
        xy = clicks[f]
        corrections.append(not_visible(f) if xy is None else set_point(f, xy[0], xy[1], point))
    for a, b in zip(marked[:-1], marked[1:], strict=True):
        if clicks[a] is not None and clicks[b] is not None:
            corrections.append(interpolate(a, b, point))
    out = apply_corrections(base, corrections)
    out.attrs.pop("corrections", None)  # these are the track itself, not changes to one
    out.attrs["n_clicks"] = len(marked)
    return out
