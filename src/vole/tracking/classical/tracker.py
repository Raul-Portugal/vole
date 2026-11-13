"""The fast tracker: one animal, no GPU, no training.

It works on recorded video, so it looks at the whole recording before deciding anything:

1. learn the empty arena from frames spread across the video;
2. go through every frame once, find animal-sized shapes, pick the animal, measure its shape;
3. with the whole track in hand, decide which end is the head (using the tail, the direction
   of travel and continuity together), score every frame, and mark the doubtful ones.

A frame with no plausible animal is recorded as "not found". Nothing is filled in.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from vole import __version__
from vole.tracks import CLASSICAL_KEYPOINTS, FrameState, IntervalLayer, Outlines, Tracks
from vole.video import VideoReader

from ..context import TrackerContext
from .background import BackgroundModel, build_background
from .segment import Candidate, FrameScan, SearchArea, SegmentParams, scan_frame
from .shape import BodyShape, analyse_shape

MOUSE_AREA_SHARE = 0.27  # body area as a share of (nose-to-tail-base length) squared


@dataclass
class ClassicalParams:
    """Settings of the fast tracker. Defaults are meant to work without adjustment."""

    working_body_px: float = 40.0  # the video is shrunk so the animal is about this long
    n_background_frames: int = 100
    segment: SegmentParams = field(default_factory=SegmentParams)
    min_area_ratio: float = 0.3  # plausible animal: between these multiples of the expected area
    max_area_ratio: float = 3.0
    max_outside_share: float = 0.4  # this much body-thick change (in animal areas) just outside the arena: something is reaching in
    lean_over: float = 0.5  # the animal may reach this many body lengths beyond the arena edge
    max_speed_cm_s: float = 150.0  # faster than this between frames is treated as a jump
    lost_reset_s: float = 0.5  # after this long without the animal, look everywhere again
    doubtful_below: float = 0.5  # frames with confidence under this are marked doubtful
    trial_start_stable_s: float = 1.0  # animal present and nothing foreign for this long


@dataclass
class _Observation:
    shape: BodyShape
    core_area: float
    strength: float
    n_plausible: int
    jump: bool


def _working_scale(context: TrackerContext, params: ClassicalParams) -> tuple[float, float]:
    """How much to shrink the video, and the animal's expected length in shrunk pixels."""
    if context.px_per_cm:
        body_px = context.animal_length_cm * context.px_per_cm
        scale = min(1.0, params.working_body_px / body_px)
        return scale, body_px * scale
    return 1.0, params.working_body_px  # uncalibrated: keep full size, assume a typical animal


def _learn_background(
    reader: VideoReader, size: tuple[int, int], polarity: str, n: int, search: SearchArea,
    seg: SegmentParams, expected_area: float, params: ClassicalParams,
) -> BackgroundModel:
    """Learn the empty arena from frames spread across the video.

    Done twice. The first estimate (each pixel's most common value) is only used to find the
    sampled frames with something foreign in view, a hand or an arm. Those frames are then left
    out, and the final estimate is made from the rest.
    """
    picks = np.unique(np.linspace(0, reader.n_frames - 1, n).astype(int))
    stack = np.stack([cv2.resize(reader.read(int(i)), size, interpolation=cv2.INTER_AREA) for i in picks])
    first = build_background(stack, polarity, search.floor, allow_resting=False)
    clean = np.array([not _foreign(scan_frame(f, first, seg, search), expected_area, params)
                      for f in stack])
    if clean.sum() >= max(10, len(stack) // 2):
        stack = stack[clean]
    return build_background(stack, polarity, search.floor, resting_area=search.tolerance)


def _foreign(scan: FrameScan, expected_area: float, params: ClassicalParams) -> bool:
    """Is something in view that is too big for an animal, or reaching in from outside?"""
    if scan.outside_area > params.max_outside_share * expected_area:
        return True
    return any(c.core_area > params.max_area_ratio * expected_area for c in scan.candidates)


def _pick(
    scan: FrameScan, expected_area: float, predicted: np.ndarray | None,
    max_jump: float, params: ClassicalParams,
) -> tuple[Candidate | None, int, bool, bool]:
    """Choose the animal among the candidates.

    Returns ``(candidate, number of plausible candidates, jumped, foreign object present)``.
    """
    lo, hi = params.min_area_ratio * expected_area, params.max_area_ratio * expected_area
    if _foreign(scan, expected_area, params):  # a hand, an arm, a foot
        return None, 0, False, True  # nothing found in this frame can be trusted
    plausible = [c for c in scan.candidates if lo <= c.core_area <= hi]
    if not plausible:
        return None, 0, False, False
    if predicted is None:
        best = max(plausible, key=lambda c: c.core_area * c.strength)
        return best, len(plausible), False, False
    dist = [float(np.hypot(c.centroid[0] - predicted[0], c.centroid[1] - predicted[1])) for c in plausible]
    k = int(np.argmin(dist))
    return plausible[k], len(plausible), dist[k] > max_jump, False


def _resolve_head_tail(
    time_s: np.ndarray, shapes: list[BodyShape | None], body_px: float
) -> np.ndarray:
    """Decide, for the whole track at once, which frames have head and tail the wrong way round.

    Three kinds of evidence are combined: a visible tail (strong), the animal usually moving
    nose-first (medium, only when it is actually moving), and the heading not reversing between
    neighbouring frames (strong). Returns a boolean array: ``True`` = exchange the ends.
    """
    n = len(shapes)
    flip = np.zeros(n, bool)
    idx = [i for i, s in enumerate(shapes) if s is not None]
    if not idx:
        return flip
    centre = np.array([shapes[i].centre for i in idx])
    head = np.array([[np.cos(shapes[i].orientation), np.sin(shapes[i].orientation)] for i in idx])
    evidence = np.array([shapes[i].head_evidence for i in idx])
    t = time_s[idx]

    # direction of travel over about a fifth of a second, where the animal is really moving
    unary = 2.0 * evidence
    for a in range(len(idx)):
        lo = max(a - 3, 0)
        hi = min(a + 3, len(idx) - 1)
        dt = t[hi] - t[lo]
        if dt <= 0 or dt > 1.0:
            continue
        v = (centre[hi] - centre[lo]) / dt
        speed = float(np.hypot(*v))
        moving = min(1.0, speed / (1.0 * body_px))  # full weight from one body length per second
        if speed > 1e-6:
            unary[a] += 2.0 * moving * float(head[a] @ v) / speed

    # dynamic programme over two states per frame: 0 = keep, 1 = exchange
    cost = np.zeros((len(idx), 2))
    back = np.zeros((len(idx), 2), np.int8)
    cost[0] = [-unary[0], unary[0]]
    sign = np.array([1.0, -1.0])
    for a in range(1, len(idx)):
        linked = (t[a] - t[a - 1]) < 0.5
        agree = float(head[a] @ head[a - 1]) if linked else 0.0
        for s in (0, 1):
            trans = cost[a - 1] - 4.0 * agree * sign * sign[s]
            back[a, s] = int(np.argmin(trans))
            cost[a, s] = trans[back[a, s]] - sign[s] * unary[a]
    s = int(np.argmin(cost[-1]))
    for a in range(len(idx) - 1, -1, -1):
        flip[idx[a]] = bool(s)
        s = int(back[a, s])
    return flip


def _confidence(obs: list[_Observation | None]) -> np.ndarray:
    """A number between 0 and 1 per frame: how much the detection looked like this animal
    usually looks. NaN where nothing was found."""
    conf = np.full(len(obs), np.nan, np.float32)
    found = [o for o in obs if o is not None]
    if not found:
        return conf
    typical_area = float(np.median([o.core_area for o in found]))
    typical_strength = float(np.median([o.strength for o in found]))
    for i, o in enumerate(obs):
        if o is None:
            continue
        c = float(np.exp(-((np.log(o.core_area / typical_area) / 0.45) ** 2)))  # unusual size
        if o.n_plausible > 1:
            c *= 0.7  # something else of animal size was in view
        if o.jump:
            c *= 0.3  # it moved impossibly far since the last frame
        if o.strength < 0.5 * typical_strength:
            c *= 0.7  # much fainter than usual
        conf[i] = c
    return conf


def track_video(
    video_path: str | Path,
    context: TrackerContext,
    params: ClassicalParams | None = None,
    progress: Callable[[float], bool | None] | None = None,
) -> Tracks:
    """Track one animal through a video.

    ``progress`` is called with a fraction between 0 and 1; if it returns ``False`` tracking
    stops early and the frames not reached are left as "not analysed".
    """
    params = params or ClassicalParams()
    if context.n_animals != 1:
        raise NotImplementedError("the fast tracker follows one animal per arena for now")
    with VideoReader(video_path) as reader:
        index = reader.index
        scale, body_px = _working_scale(context, params)
        size = (max(8, round(index.width * scale)), max(8, round(index.height * scale)))
        sx, sy = size[0] / index.width, size[1] / index.height
        roi = None
        if context.arena_mask is not None:
            roi = cv2.resize(context.arena_mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0

        expected_area = MOUSE_AREA_SHARE * body_px**2
        seg = SegmentParams(**{**asdict(params.segment), "min_area": 0.1 * expected_area})
        search = SearchArea.build(roi, (size[1], size[0]), tolerance_px=params.lean_over * body_px,
                                  watch_px=body_px, thin_width=0.2 * body_px)
        background = _learn_background(reader, size, context.polarity, params.n_background_frames,
                                       search, seg, expected_area, params)
        max_speed_px = params.max_speed_cm_s / context.animal_length_cm * body_px  # per second

        n = index.n_frames
        time_s = index.time_s
        obs: list[_Observation | None] = [None] * n
        analysed = np.zeros(n, bool)
        foreign = np.zeros(n, bool)
        last_pos: np.ndarray | None = None
        last_t = -np.inf
        cancelled = False
        for i, frame in reader.frames():
            small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            scan = scan_frame(small, background, seg, search)
            dt = time_s[i] - last_t
            predicted = last_pos if dt <= params.lost_reset_s else None
            max_jump = max(1.5 * body_px, max_speed_px * dt) if predicted is not None else np.inf
            cand, n_plausible, jumped, foreign[i] = _pick(scan, expected_area, predicted, max_jump, params)
            analysed[i] = True
            if cand is not None:
                shape = analyse_shape(cand.core, cand.loose, offset=(cand.x0, cand.y0),
                                      difference=cand.difference, boundary=cand.boundary)
                if shape is not None:
                    obs[i] = _Observation(shape, float(cand.core_area), cand.strength, n_plausible, jumped)
                    last_pos, last_t = np.array(shape.centre), time_s[i]
            if progress is not None and i % 200 == 0 and progress(i / n) is False:
                cancelled = True
                break

    shapes = [o.shape if o is not None else None for o in obs]
    flip = _resolve_head_tail(time_s, shapes, body_px)
    conf = _confidence(obs)

    tracks = Tracks.empty(time_s, keypoints=CLASSICAL_KEYPOINTS)
    polygons: list[list[np.ndarray | None]] = [[None] for _ in range(n)]

    def to_full(p: tuple[float, float]) -> tuple[float, float]:
        return (p[0] + 0.5) / sx - 0.5, (p[1] + 0.5) / sy - 0.5

    for i, o in enumerate(obs):
        if not analysed[i]:
            continue
        if o is None:
            tracks.state[i, 0] = FrameState.NOT_FOUND
            continue
        s = o.shape.flipped() if flip[i] else o.shape
        tracks.position[i, 0, 0] = to_full(s.centre)
        tracks.position[i, 0, 1] = to_full(s.nose)
        tracks.position[i, 0, 2] = to_full(s.tail_base)
        c = float(conf[i])
        tracks.frame_confidence[i, 0] = c
        tracks.confidence[i, 0, 0] = c
        tracks.confidence[i, 0, 1:] = c * (0.6 + 0.4 * min(1.0, abs(s.head_evidence)))
        tracks.orientation[i, 0] = np.arctan2(
            (s.nose[1] - s.tail_base[1]) / sy, (s.nose[0] - s.tail_base[0]) / sx)
        tracks.length[i, 0] = s.length / sx
        tracks.width[i, 0] = s.width / sx
        tracks.area[i, 0] = s.area / (sx * sy)
        tracks.state[i, 0] = FrameState.DOUBTFUL if c < params.doubtful_below else FrameState.GOOD
        polygons[i][0] = np.c_[(s.outline[:, 0] + 0.5) / sx - 0.5, (s.outline[:, 1] + 0.5) / sy - 0.5]
    tracks.outlines = Outlines.from_polygons(polygons)

    tracks.layers["foreign_object"] = _intervals("foreign_object", "auto:size", time_s, foreign, "foreign object")
    tracks.attrs.update(
        tracker="classical",
        version=__version__,
        params=asdict(params),
        working_scale=scale,
        video={"fingerprint": index.fingerprint, "width": index.width, "height": index.height,
               "n_frames": n},
        px_per_cm=context.px_per_cm,
        polarity=context.polarity,
        trial_start_s=_trial_start(time_s, tracks.found(0), foreign, params.trial_start_stable_s),
        cancelled=cancelled,
    )
    return tracks


def _intervals(name: str, source: str, time_s: np.ndarray, flag: np.ndarray, label: str) -> IntervalLayer:
    """Turn a per-frame yes/no into a list of time intervals."""
    padded = np.concatenate([[False], flag, [False]])
    starts = np.flatnonzero(~padded[:-1] & padded[1:])
    stops = np.flatnonzero(padded[:-1] & ~padded[1:]) - 1
    return IntervalLayer(
        name=name, source=source, start_s=time_s[starts], stop_s=time_s[stops],
        label=[label] * len(starts), individual=[""] * len(starts),
    )


def _trial_start(time_s: np.ndarray, found: np.ndarray, foreign: np.ndarray, stable_s: float) -> float | None:
    """The first moment from which the animal is present, with nothing large and foreign in the
    arena, for at least ``stable_s`` seconds. ``None`` if that never happens."""
    ok = found & ~foreign
    run_start = None
    for i in range(len(ok)):
        if ok[i]:
            if run_start is None:
                run_start = i
            if time_s[i] - time_s[run_start] >= stable_s:
                return float(time_s[run_start])
        else:
            run_start = None
    return None
