"""The fast tracker: one animal, no GPU, no training.

It works on recorded video, so it looks at the whole recording before deciding anything:

1. learn the empty arena from frames spread across the video;
2. go through every frame once, find animal-sized shapes, pick the animal, measure its shape;
3. with the whole track in hand, decide which end is the head (using the tail, the direction
   of travel and continuity together), score every frame, and mark the doubtful ones.

A frame with no plausible animal is recorded as "not found". Nothing is filled in.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from vole import __version__
from vole.tracks import CLASSICAL_KEYPOINTS, FrameState, IntervalLayer, Outlines, Tracks
from vole.video import VideoReader

from ..context import TrackerContext
from .background import NOISE_FLOOR, BackgroundModel, brightness_gain, build_background
from .motion import SIGNAL as BODY_MOTION
from .motion import BodyMotion
from .segment import Candidate, FrameScan, SearchArea, SegmentParams, scan_frame
from .shape import BodyShape, analyse_shape

MOUSE_AREA_SHARE = 0.27  # body area as a share of (nose-to-tail-base length) squared
SEEN_MAX_AREA_RATIO = 12.0  # the Check step's length estimate ignores regions bigger than this (a hand)
FAINT_SHARE = 1 / 3  # change fainter than this share of the animal's (too big, or reaching in) is lighting
GHOST_MIN_FRAMES = 2  # an absorbed animal must show up as a 'ghost' in at least this many sampled frames
GHOST_ON_FLOOR_SHARE = 0.8  # ...and at least this share of the ghost must lie on the floor
NEAR_ANIMAL_BODY_LENGTHS = 0.75  # beyond the floor edge, frames with the animal this close are not used
MIN_FRAMES_WITHOUT_ANIMAL = 2  # ...and a pixel needs at least this many frames without it


OWN_SIZE_MIN_FRAMES = 100  # frames with the animal found before its own size is trusted
OWN_SIZE_WINDOW = 3000  # its typical size is the median core area over the last this many
# Leaving a false spot behind (see _Takeover): the followed region has stayed within this many body
# lengths for TAKEOVER_S seconds while another animal-sized region, at least TAKEOVER_RATIO times as
# strong and out of reach of one frame's movement, was in view the whole time and moved continuously.
TAKEOVER_S = 1.0
TAKEOVER_RATIO = 2.0
TAKEOVER_STILL = 0.1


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
    watch_band: float = 1.5  # body lengths watched beyond that for something reaching in (see segment.py)
    max_speed_cm_s: float = 150.0  # faster than this between frames is treated as a jump
    lost_reset_s: float = 0.5  # after this long without the animal, look everywhere again
    doubtful_below: float = 0.5  # frames with confidence under this are marked doubtful
    trial_start_stable_s: float = 1.0  # animal present and nothing foreign for this long
    # How the animal is found: "brightness" (its difference from the empty arena), "learned" (how it looks, the
    # learned finder: vole.tracking.finder) or "auto" (chosen from a few frames before tracking: choose_finder).
    finder: str = "auto"
    # The band watched for hands narrows to RIG_BAND when something "reaches in" on most frames sampled for the empty
    # arena ("auto"), always ("on") or never ("off"). Run records store "on" or "off": what was done.
    narrow_band: str = "auto"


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
    other_samples: np.ndarray | None = None, record: dict | None = None, span: tuple[int, int] | None = None,
) -> tuple[BackgroundModel, float]:
    """Learn the empty arena from frames spread across the video. Returns it and the share of the
    sampled frames that have something foreign in view against it.

    ``other_samples`` (grey frames of the same arena from other recordings, a home cage's other hours): animals
    that rested in one spot for the whole video are taken back out of the arena where those frames show it
    without them (``absorbed.repair_absorbed``); what was done goes into ``record``. None (the default) changes
    nothing.

    Done twice. The first estimate (each pixel's most common value) is only used to find the
    sampled frames with something foreign in view, a hand or an arm. Those frames are then left
    out, and the final estimate is made from the rest. ``span`` (first frame, frame after the last): learn
    from that stretch of the video only (a home cage changed during the file); None, the whole video.
    """
    lo, hi = span if span is not None else (0, reader.n_frames)
    picks = np.unique(np.linspace(lo, hi - 1, n).astype(int))
    stack = np.stack([cv2.resize(reader.read(int(i)), size, interpolation=cv2.INTER_AREA) for i in picks])
    first = build_background(stack, polarity, search.floor, allow_resting=False)
    clean = np.array([not _foreign(scan_frame(f, first, seg, search), expected_area, params)
                      for f in stack])
    sampled = stack
    if clean.sum() >= max(10, len(stack) // 2):
        stack = stack[clean]
    # The rule that protects a resting animal assumes the floor is on one known side of the
    # animal's grey (lighter, for a dark animal). That is what the user told us about the floor;
    # it says nothing about what lies beyond the floor's edge. A grey animal's head over a
    # black surround is the lighter of the two, and the rule would keep the head as background.
    # So the rule applies on the floor only.
    background = build_background(stack, polarity, search.floor, resting_area=search.floor)
    background = _uncover_resting_animal(stack, background, search, seg, expected_area, params)
    background = _relearn_beyond_the_floor(stack, background, search, seg, expected_area, params)
    if other_samples is not None:
        from .absorbed import repair_absorbed

        others = np.stack([f if f.shape == stack.shape[1:] else
                           cv2.resize(f, size, interpolation=cv2.INTER_AREA) for f in other_samples])
        background, rec = repair_absorbed(background, others, search.floor, search.tolerance, seg.z_threshold,
                                          seg.min_difference, expected_area)
        if record is not None:
            record.update(rec)
    # what the tracker will see: every sampled frame against the final estimate
    foreign_share = float(np.mean([_foreign(scan_frame(f, background, seg, search), expected_area, params)
                                   for f in sampled[::2]]))
    return background, foreign_share


def _relearn_beyond_the_floor(
    stack: np.ndarray, background: BackgroundModel, search: SearchArea, seg: SegmentParams,
    expected_area: float, params: ClassicalParams,
) -> BackgroundModel:
    """Learn the band just beyond the floor edge (wall tops, the drop beside an open arm) from
    the sampled frames in which the animal was somewhere else.

    Grey levels alone cannot say what is background there: an animal leaning on a wall for
    most of the test, and a grey animal's head briefly over a black surround, give a pixel the
    same two groups of values with opposite right answers. Where the animal was does say. The
    animal is found on the floor in each sampled frame with the background learned so far, and
    each pixel of the band takes its typical value over the frames in which the animal was
    more than about a body length away. Pixels with too few such frames keep what they had.
    """
    band = search.tolerance & ~search.floor
    if not band.any():
        return background
    body_px = float(np.sqrt(expected_area / MOUSE_AREA_SHARE))
    k = 2 * int(round(NEAR_ANIMAL_BODY_LENGTHS * body_px)) + 1
    reach = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    near = np.zeros(stack.shape, bool)
    for i, frame in enumerate(stack):
        cand = _pick(scan_frame(frame, background, seg, search), expected_area, None, np.inf, params)[0]
        if cand is not None:
            h, w = cand.loose.shape
            mark = np.zeros(frame.shape, np.uint8)
            mark[cand.y0:cand.y0 + h, cand.x0:cand.x0 + w] = cand.loose
            near[i] = cv2.dilate(mark, reach) > 0
    ys, xs = np.nonzero(band)
    gains = np.array([brightness_gain(f, background.level, search.floor) for f in stack], np.float32)
    values = stack[:, ys, xs].astype(np.float32) * gains[:, None]
    values[near[:, ys, xs]] = np.nan
    enough = np.isfinite(values).sum(axis=0) >= MIN_FRAMES_WITHOUT_ANIMAL
    if not enough.any():
        return background
    values, ys, xs = values[:, enough], ys[enough], xs[enough]
    typical = np.nanmedian(values, axis=0)
    spread = 1.4826 * np.nanmedian(np.abs(values - typical), axis=0)
    level, noise = background.level.copy(), background.noise.copy()
    level[ys, xs] = typical
    # possibly few samples: never trust such a pixel more than a typical one
    noise[ys, xs] = np.maximum(spread, max(float(np.median(background.noise)), NOISE_FLOOR))
    return BackgroundModel(level=level, noise=noise, polarity=background.polarity,
                           n_samples=background.n_samples, usual_change=background.usual_change)


def _uncover_resting_animal(
    stack: np.ndarray, background: BackgroundModel, search: SearchArea, seg: SegmentParams,
    expected_area: float, params: ClassicalParams,
) -> BackgroundModel:
    """Repair the background where an animal that hardly moved was taken for floor.

    An animal that stays in one spot for nearly the whole recording ends up in the learned
    background. The sign of this is a *ghost*: in the few sampled frames where the animal was
    somewhere else, that spot shows an animal-sized patch that differs from the background
    the wrong way round (brighter, for a dark animal). Where such a patch appears in at least
    ``GHOST_MIN_FRAMES`` sampled frames, the floor is what those frames show, and the
    background is corrected there. Frames with something foreign in view are not used.
    See docs/notes/resting-animal-and-the-learned-background.md.
    """
    if background.polarity == "both":
        return _uncover_resting_either_coat(stack, background, search, seg, expected_area)
    opposite = BackgroundModel(level=background.level, noise=background.noise,
                               polarity="light" if background.polarity == "dark" else "dark",
                               n_samples=background.n_samples, usual_change=background.usual_change)
    lo, hi = params.min_area_ratio * expected_area, params.max_area_ratio * expected_area
    seen = np.zeros(stack.shape, bool)
    grow = np.ones((5, 5), np.uint8)  # the rim of an absorbed animal is faint: take a little more
    for k, frame in enumerate(stack):
        scan = scan_frame(frame, opposite, seg, search)
        if _foreign(scan, expected_area, params):
            continue
        for c in scan.candidates:
            h, w = c.loose.shape
            on_floor = int((c.core & search.floor[c.y0:c.y0 + h, c.x0:c.x0 + w]).sum())
            # A ghost lies on the floor, where an animal rests. A patch mostly beyond the floor
            # edge is something else: a dark animal's head over a darker surround looks brighter
            # than what is beneath it, and must not be taken for one.
            if lo <= c.core_area <= hi and on_floor >= GHOST_ON_FLOOR_SHARE * c.core_area:
                seen[k, c.y0:c.y0 + h, c.x0:c.x0 + w] |= c.loose
        if seen[k].any():
            seen[k] = cv2.dilate(seen[k].astype(np.uint8), grow) > 0
    ghost = (seen.sum(axis=0) >= GHOST_MIN_FRAMES) & search.tolerance
    ghost &= cv2.dilate(search.floor.astype(np.uint8), grow) > 0  # the floor and its very edge only
    if not ghost.any():
        return background
    ys, xs = np.nonzero(ghost)
    gains = np.array([brightness_gain(f, background.level, search.floor) for f in stack], np.float32)
    values = stack[:, ys, xs].astype(np.float32) * gains[:, None]
    values[~seen[:, ys, xs]] = np.nan
    floor_level = np.nanmedian(values, axis=0)
    spread = 1.4826 * np.nanmedian(np.abs(values - floor_level), axis=0)
    typical = max(float(np.median(background.noise)), NOISE_FLOOR)
    level, noise = background.level.copy(), background.noise.copy()
    level[ys, xs] = floor_level
    noise[ys, xs] = np.maximum(spread, typical)  # few samples: never trust it more than a typical pixel
    return BackgroundModel(level=level, noise=noise, polarity=background.polarity,
                           n_samples=background.n_samples, usual_change=background.usual_change)


BOTH_GHOST_CONTRAST = 30.0  # grey levels: a patch of the learned floor this far from the floor around it may be an animal


def _uncover_resting_either_coat(
    stack: np.ndarray, background: BackgroundModel, search: SearchArea, seg: SegmentParams,
    expected_area: float,
) -> BackgroundModel:
    """The resting-animal repair for animals of both coats (polarity "both").

    A ghost cannot be told by its side of the floor's grey here. What gives an absorbed animal away is the
    learned floor itself: an animal-sized patch far from the floor around it (smoothed, so bedding grain does
    not count). Where the sampled frames show the floor there (values near the floor around it) on enough of
    the patch in at least ``GHOST_MIN_FRAMES + 1`` frames, the patch takes the median of those values.
    (Session 18: on CalMS21 the black resident rested by one wall in nearly every sampled frame.)
    """
    floor = search.floor
    if not floor.any():
        return background
    level = background.level
    fill = np.where(floor, level, float(np.median(level[floor])))
    k = min(255, max(5, max(level.shape) // 6) | 1)
    local = cv2.medianBlur(np.clip(fill, 0, 255).astype(np.uint8), k).astype(np.float32)
    smooth = cv2.GaussianBlur(level, (0, 0), 1.5)
    suspect = (floor & (np.abs(smooth - local) > BOTH_GHOST_CONTRAST)).astype(np.uint8)
    suspect = cv2.morphologyEx(suspect, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n_lab, labels, stats, _ = cv2.connectedComponentsWithStats(suspect, connectivity=8)
    big = [j for j in range(1, n_lab) if stats[j, cv2.CC_STAT_AREA] >= 0.25 * expected_area]
    if not big:
        return background
    gains = np.array([brightness_gain(f, level, floor) for f in stack], np.float32)
    frames = stack.astype(np.float32) * gains[:, None, None]
    out_level, out_noise = level.copy(), background.noise.copy()
    typical = max(float(np.median(background.noise)), NOISE_FLOOR)
    grow = np.ones((5, 5), np.uint8)
    for j in big:
        patch = cv2.dilate((labels == j).astype(np.uint8), grow) > 0
        patch &= cv2.dilate(floor.astype(np.uint8), grow) > 0
        ys, xs = np.nonzero(patch)
        smooth_vals = np.stack([cv2.GaussianBlur(f, (0, 0), 1.5)[ys, xs] for f in frames])
        near = np.abs(smooth_vals - local[ys, xs]) <= BOTH_GHOST_CONTRAST
        shown = near.mean(axis=1) >= 0.5  # frames where the floor shows over most of the patch
        if shown.sum() < GHOST_MIN_FRAMES + 1:
            continue
        vals = frames[shown][:, ys, xs]
        out_level[ys, xs] = np.median(vals, axis=0)
        spread = 1.4826 * np.median(np.abs(vals - out_level[ys, xs]), axis=0)
        out_noise[ys, xs] = np.maximum(spread, typical)
    return BackgroundModel(level=out_level, noise=out_noise, polarity=background.polarity,
                           n_samples=background.n_samples, usual_change=background.usual_change)


def _foreign(scan: FrameScan, expected_area: float, params: ClassicalParams,
             own_area: float | None = None, ignore_faint_outside: bool = False) -> bool:
    """Is something in view that is too big for an animal, or reaching in from outside?

    ``own_area`` is the animal's typical size measured so far in this video; "too big" is judged
    against it when it is larger than the size expected from the settings (see ``track_video``).

    ``ignore_faint_outside``: change crossing the watched band that is much fainter than an
    animal-sized region in view is left out. It may be lighting (the room's light shifting on the
    ground around an elevated maze) or a white sleeve against a white floor, which look alike, so it
    only decides whether the animal's position can still be read; the frame stays marked as having
    something in view (the trial start waits for it to go).
    """
    size = max(expected_area, own_area or 0.0)
    # A light flickering dimmer (a lamp reflected on a water maze) makes a large patch on the floor that
    # is very faint beside the animal; a dark hand is about as strong as the animal (below).
    animal = [c.strength for c in scan.candidates if params.min_area_ratio * expected_area <= c.core_area
              <= params.max_area_ratio * size]
    reaching, beside = scan.outside_area, scan.outside_beside_animal
    if animal and ignore_faint_outside:
        for area, strength, joined in scan.outside_parts:
            if strength < FAINT_SHARE * max(animal):
                reaching -= area
                beside -= area if joined else 0.0
    if beside > 0 and scan.candidates:
        # joined to the animal and, together with it, no bigger than an animal may be: the animal
        # rearing or leaning out (Sturman's closed arms, its head beyond the arm's end), not a hand
        whole = beside + max(c.core_area for c in scan.candidates)
        if whole <= params.max_area_ratio * size:
            reaching -= beside
    if reaching > params.max_outside_share * expected_area:
        return True
    too_big = [c for c in scan.candidates if c.core_area > params.max_area_ratio * size]
    if not too_big:
        return False
    if animal:
        too_big = [c for c in too_big if c.strength >= FAINT_SHARE * max(animal)]
    return bool(too_big)


def _pick(
    scan: FrameScan, expected_area: float, predicted: np.ndarray | None,
    max_jump: float, params: ClassicalParams, own_area: float | None = None,
) -> tuple[Candidate | None, int, bool, bool]:
    """Choose the animal among the candidates.

    Returns ``(candidate, number of plausible candidates, jumped, foreign object present)``.
    """
    lo, hi = params.min_area_ratio * expected_area, params.max_area_ratio * max(expected_area, own_area or 0.0)
    seen = False  # something in view, but only faint change outside the arena: the animal is still read
    if _foreign(scan, expected_area, params, own_area):  # a hand, an arm, a foot
        if _foreign(scan, expected_area, params, own_area, ignore_faint_outside=True):
            return None, 0, False, True  # nothing found in this frame can be trusted
        # Only change much fainter than the animal crosses the band: the room's light on the ground
        # around an elevated maze, or a white sleeve against a white floor. Keep the animal's position,
        # but the frame stays marked (BehaviorDEPOT's plus maze, 2026-11-25: a mouse lost for 31 s).
        seen = True
    plausible = [c for c in scan.candidates if lo <= c.core_area <= hi]
    if not plausible:
        return None, 0, False, seen
    if predicted is None:
        best = max(plausible, key=lambda c: c.core_area * c.strength)
        return best, len(plausible), False, seen
    dist = [float(np.hypot(c.centroid[0] - predicted[0], c.centroid[1] - predicted[1])) for c in plausible]
    k = int(np.argmin(dist))
    return plausible[k], len(plausible), dist[k] > max_jump, seen


class _Takeover:
    """Notice when the tracker is following something that stays put while the animal is elsewhere.

    Frame to frame the tracker follows the region nearest the animal's last position. When the
    animal walks off a spot the learned background gets wrong (a fold of floor cloth it moved, a
    spot where it rested), that spot can stay animal-sized and the nearest, and the tracker stays
    on it while the animal runs about elsewhere (a real light/dark box video: 89 s of 600). Only
    one animal is in the arena, so a still, fainter region with a much stronger region moving
    continuously elsewhere for a whole second is the wrong one. Then the stronger one is taken.
    See docs/notes/light-dark-box-first-real-video.md.
    """

    def __init__(self, body_px: float) -> None:
        self.body_px = body_px
        self.history: list[tuple[float, tuple[float, float], tuple[float, float]]] = []

    def check(self, t: float, chosen: Candidate, plausible: list[Candidate], max_jump: float) -> Candidate | None:
        """The region to take instead of ``chosen`` at time ``t``, or None."""
        cx, cy = chosen.centroid
        far = [c for c in plausible if c is not chosen
               and np.hypot(c.centroid[0] - cx, c.centroid[1] - cy) > max_jump
               and c.core_area * c.strength >= TAKEOVER_RATIO * chosen.core_area * chosen.strength]
        if not far:
            self.history.clear()
            return None
        rival = max(far, key=lambda c: c.core_area * c.strength)
        if self.history:
            _, _, (rx, ry) = self.history[-1]
            if np.hypot(rival.centroid[0] - rx, rival.centroid[1] - ry) > max(max_jump, 1.5 * self.body_px):
                self.history.clear()  # not the same region as before: start again
        self.history.append((t, chosen.centroid, rival.centroid))
        if t - self.history[0][0] < TAKEOVER_S:
            return None
        still = np.array([h[1] for h in self.history])
        moving = np.array([h[2] for h in self.history])
        if np.ptp(still, axis=0).max() > TAKEOVER_STILL * self.body_px:
            self.history = [h for h in self.history if t - h[0] < TAKEOVER_S]
            return None
        if np.ptp(moving, axis=0).max() <= TAKEOVER_STILL * self.body_px:
            return None  # two still regions: nothing says which is the animal
        self.history.clear()
        return rival


def _dump_shapes(folder: str, video_path, time_s: np.ndarray, shapes: list, body_px: float,  # noqa: ANN001
                 sx: float, sy: float) -> None:
    """Each frame's shape before the whole-video head/tail decision, in the working picture's pixels."""
    n = len(shapes)
    arr = {k: np.full((n, 2), np.nan) for k in ("centre", "nose", "tail_base")}
    ev, ori, length, width, tail = (np.full(n, np.nan) for _ in range(5))
    for i, s in enumerate(shapes):
        if s is None:
            continue
        arr["centre"][i], arr["nose"][i], arr["tail_base"][i] = s.centre, s.nose, s.tail_base
        ev[i], ori[i], length[i], width[i], tail[i] = (s.head_evidence, s.orientation, s.length, s.width,
                                                        float(s.tail_found))
    Path(folder).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(Path(folder) / f"{Path(video_path).stem}.shapes.npz", time_s=time_s, body_px=body_px,
                        sx=sx, sy=sy, evidence=ev, orientation=ori, length=length, width=width, tail_found=tail,
                        **arr)


# How strongly neighbouring frames must agree on which end is the head, against one frame's own look (the narrower
# end, a visible tail). Chosen on Sturman's 20 open-field videos against DeepLabCut's nose and tail base (frames the
# wrong way round 4.4% -> 0.35%, swaps 5.1 -> 0.8 a minute) and checked on their 24 plus-maze videos, not used for
# the choice (8.3% -> 2.3%, 8.3 -> 2.3 a minute). Until 2026-11-24 the weights were 4 and 2, and the link was the
# axes' directions alone: a rounded outline cut the chain and each frame decided by itself (the owner saw the nose
# and tail swap quickly). See docs/notes/head-and-tail-need-the-ends-to-stay-put.md.
HEAD_LINK_WEIGHT = 32.0
HEAD_EVIDENCE_WEIGHT = 1.0
HEAD_JUMP = 0.5  # body lengths the centre may move between neighbouring frames and still link them
HEAD_POINT_SCALE = 0.5  # body lengths: how far the ends must sit apart from the other way round to be sure


def end_link(nose0: np.ndarray, tail0: np.ndarray, nose1: np.ndarray, tail1: np.ndarray, scale_px: float) -> float:
    """From -1 to 1: how much more the second frame's two ends lie on the first frame's (nose near nose, tail base
    near tail base) than the other way round. A nose tip barely moves between frames even when a rounded outline's
    axis turns a quarter round, so this links frames where the axes' directions say nothing."""
    straight = float(np.hypot(*(nose1 - nose0)) + np.hypot(*(tail1 - tail0)))
    crossed = float(np.hypot(*(nose1 - tail0)) + np.hypot(*(tail1 - nose0)))
    return float(np.clip((crossed - straight) / max(scale_px, 1e-9), -1.0, 1.0))


def _resolve_head_tail(
    time_s: np.ndarray, shapes: list[BodyShape | None], body_px: float,
    link_weight: float | None = None, evidence_weight: float | None = None,
) -> np.ndarray:
    """Decide, for the whole track at once, which frames have head and tail the wrong way round.

    Three kinds of evidence are combined: a visible tail and the narrower end (each frame's own look), the
    animal usually moving nose-first (only when it is actually moving), and the ends staying where they were
    between neighbouring frames: the stronger of the two ends' positions (``end_link``) and the axes' directions.
    Returns a boolean array: ``True`` = exchange the ends.
    """
    link_weight = HEAD_LINK_WEIGHT if link_weight is None else link_weight
    evidence_weight = HEAD_EVIDENCE_WEIGHT if evidence_weight is None else evidence_weight
    n = len(shapes)
    flip = np.zeros(n, bool)
    idx = [i for i, s in enumerate(shapes) if s is not None]
    if not idx:
        return flip
    centre = np.array([shapes[i].centre for i in idx])
    head = np.array([[np.cos(shapes[i].orientation), np.sin(shapes[i].orientation)] for i in idx])
    evidence = np.array([shapes[i].head_evidence for i in idx])
    noses = np.array([shapes[i].nose for i in idx], float)
    tails = np.array([shapes[i].tail_base for i in idx], float)
    t = time_s[idx]

    # direction of travel over about a fifth of a second, where the animal is really moving
    unary = evidence_weight * evidence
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
        # a jump of the body centre (the detection moved to something else, or two animals' names were exchanged
        # in a contact) cuts the link: the strong link must not carry one animal's ends onto another
        jumped = float(np.hypot(*(centre[a] - centre[a - 1]))) > HEAD_JUMP * body_px
        linked = (t[a] - t[a - 1]) < 0.5 and not jumped
        agree = 0.0
        if linked:
            axes = float(head[a] @ head[a - 1])
            ends = end_link(noses[a - 1], tails[a - 1], noses[a], tails[a], HEAD_POINT_SCALE * body_px)
            agree = ends if abs(ends) >= abs(axes) else axes
        for s in (0, 1):
            trans = cost[a - 1] - link_weight * agree * sign * sign[s]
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


@dataclass
class _Setup:
    """Everything worked out once per video before frames are analysed."""

    scale: float
    body_px: float  # expected animal length in working pixels
    size: tuple[int, int]  # working picture (width, height)
    sx: float
    sy: float
    expected_area: float
    seg: SegmentParams
    search: SearchArea
    background: BackgroundModel
    finder: Any = None  # the learned finder (vole.tracking.finder.Finder) when the animal is found by it
    finder_box: Any = None
    choice: dict = field(default_factory=dict)  # how the way of finding was chosen (FinderChoice.as_dict)
    band_narrowed: bool = False  # the band watched for hands was narrowed: something "reached in" on most frames
    absorbed: dict | None = None  # animals taken back out of the arena with other recordings' frames (home cage)

    @property
    def finder_used(self) -> str:
        return "learned" if self.finder is not None else "brightness"

    def learned(self, small: np.ndarray) -> np.ndarray | None:
        """The learned finder's map of the working picture, or None when the animal is found by brightness."""
        if self.finder is None:
            return None
        return self.finder.animal_map(small, self.finder_box, self.search.floor, self.background.level)

    def scan(self, small: np.ndarray, **kw: Any) -> FrameScan:
        return scan_frame(small, self.background, self.seg, self.search, learned=self.learned(small), **kw)

    def to_full(self, p: tuple[float, float]) -> tuple[float, float]:
        """A working-picture position in pixels of the full-size picture."""
        return (p[0] + 0.5) / self.sx - 0.5, (p[1] + 0.5) / self.sy - 0.5


# When most of the frames sampled for the empty arena have something "reaching in", the band watched for hands is
# narrowed to this many body lengths (and the animal may lean over the floor's edge by no more than that).
RIG_FOREIGN_SHARE = 0.5
RIG_BAND = 0.2


def working_size(width: int, height: int, context: TrackerContext, params: ClassicalParams | None = None
                 ) -> tuple[int, int]:
    """The (width, height) of the picture the tracker works on for a video of this size."""
    scale, _ = _working_scale(context, params or ClassicalParams())
    return max(8, round(width * scale)), max(8, round(height * scale))


def _prepare(reader: VideoReader, context: TrackerContext, params: ClassicalParams,
             other_samples: np.ndarray | None = None) -> _Setup:
    index = reader.index
    scale, body_px = _working_scale(context, params)
    size = working_size(index.width, index.height, context, params)
    sx, sy = size[0] / index.width, size[1] / index.height
    roi = None
    if context.arena_mask is not None:
        roi = cv2.resize(context.arena_mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
    expected_area = MOUSE_AREA_SHARE * body_px**2
    seg = SegmentParams(**{**asdict(params.segment), "min_area": 0.1 * expected_area})
    search = SearchArea.build(roi, (size[1], size[0]), tolerance_px=params.lean_over * body_px,
                              watch_px=params.watch_band * body_px, thin_width=0.2 * body_px)
    absorbed: dict | None = {} if other_samples is not None else None
    background, foreign_share = _learn_background(reader, size, context.polarity, params.n_background_frames,
                                                  search, seg, expected_area, params, other_samples, absorbed)
    if params.narrow_band not in ("auto", "on", "off"):
        raise ValueError("narrow_band is 'auto', 'on' or 'off'")
    narrowed = False
    wanted = params.narrow_band == "on" or (params.narrow_band == "auto" and foreign_share > RIG_FOREIGN_SHARE)
    if wanted and params.watch_band > RIG_BAND:
        # Something "reaching in" on most of the frames is the rig, not a hand: walls that hug the floor in the
        # picture, with the mouse's reflection in them (the Bohacek lab's diazepam open field: found in 0% of
        # frames with the usual band). Watch only a narrow band beyond the floor, and learn the arena again.
        narrowed = True
        search = SearchArea.build(roi, (size[1], size[0]), tolerance_px=min(params.lean_over, RIG_BAND) * body_px,
                                  watch_px=RIG_BAND * body_px, thin_width=0.2 * body_px)
        background, foreign_share = _learn_background(reader, size, context.polarity, params.n_background_frames,
                                                      search, seg, expected_area, params, other_samples, absorbed)
    st = _Setup(scale, body_px, size, sx, sy, expected_area, seg, search, background)
    st.band_narrowed = narrowed
    st.absorbed = absorbed
    if params.finder not in ("brightness", "learned", "auto"):
        raise ValueError("finder is 'brightness', 'learned' or 'auto'")
    if params.finder != "brightness":
        from vole.tracking.finder import Finder, FinderBox, default_model_path

        path = default_model_path()
        if path is None:
            if params.finder == "learned":
                raise FileNotFoundError("the learned finder (mouse_finder.onnx) is not installed")
            st.choice = {"chosen": "brightness", "why": "the learned finder is not installed"}
        else:
            from vole.tracking.finder import model_identity

            finder = Finder(path)
            box = FinderBox.around(search.floor, (size[1], size[0]), body_px)
            if params.finder == "learned":
                st.finder, st.finder_box = finder, box
                st.choice = {"chosen": "learned", "why": "set by the user"}
            else:
                choice = choose_finder(reader, st, finder, box, context.n_animals, params)
                st.choice = choice.as_dict()
                if choice.chosen == "learned":
                    st.finder, st.finder_box = finder, box
            st.choice["model"] = model_identity(path)  # which network decided (or was weighed)
    return st


# Choosing how to find the animal (finder "auto"): both ways look at the same frames, spread over the video.
CHOICE_FRAMES = 30
CHOICE_MORE_FOUND = 0.15  # the learned finder finds this share of the animals more often...
CHOICE_PART = 0.5  # ...or as often, while brightness sees under this share of its bodies and they of brightness's
CHOICE_SAME_FOUND = 0.05  # "as often": within this share


@dataclass
class FinderChoice:
    chosen: str  # "brightness" or "learned"
    found_brightness: float  # share of the animals found on the sampled frames
    found_learned: float
    part_seen: float | None  # median share of the learned finder's body that the brightness regions cover
    frames: int
    agreed: float | None = None  # median share of a brightness region that the learned finder holds to be a body

    def as_dict(self) -> dict:
        if self.chosen == "learned":
            why = ("the learned finder found the animals more often"
                   if self.found_learned - self.found_brightness >= CHOICE_MORE_FOUND
                   else "the difference from the empty arena saw little of the animal and found other things")
        else:
            why = "the difference from the empty arena found the animals"
        return {"chosen": self.chosen, "why": why, "found_brightness": round(self.found_brightness, 3),
                "found_learned": round(self.found_learned, 3),
                "part_seen": None if self.part_seen is None else round(self.part_seen, 3),
                "agreed": None if self.agreed is None else round(self.agreed, 3), "frames": self.frames}


def choose_finder(reader: VideoReader, st: _Setup, finder: Any, box: Any, n_animals: int,
                  params: ClassicalParams) -> FinderChoice:
    """Decide between the brightness difference and the learned finder from frames spread over the video.

    On each frame both ways list the animal-sized regions (what the tracker could follow): the share of the
    animals each finds; where the learned finder finds an animal, how much of its body the brightness regions
    cover (all their unusual pixels: under glare the strong core of a drawn mouse covered only 30%); and how much
    of each brightness region the learned finder holds to be a body. On DAMM's white mice on white bedding
    brightness found regions on most frames, but none was a mouse (overlap 0). The learned finder is chosen when it
    finds the animals clearly more often, or as often while brightness sees under half of its bodies and what
    brightness finds is mostly not a body to it. Both conditions: the learned finder took a drawn glare spot for
    a curled white mouse, which brightness rightly did not see. Otherwise brightness stays: it is faster and is
    what every check of the tracker so far was made with."""
    n = reader.n_frames
    picks = np.unique(np.linspace(0.02 * n, 0.98 * n - 1, CHOICE_FRAMES).astype(int))
    lo = params.min_area_ratio * st.expected_area
    hi = (params.max_area_ratio + (n_animals - 1) * 1.3) * st.expected_area
    found_b = found_l = 0
    parts: list[float] = []
    agreed: list[float] = []
    h, w = st.size[1], st.size[0]
    for i in picks:
        small = cv2.resize(reader.read(int(i)), st.size, interpolation=cv2.INTER_AREA)
        sb = scan_frame(small, st.background, st.seg, st.search, pieces=n_animals > 1)
        learned = finder.animal_map(small, box, st.search.floor, st.background.level)
        sl = scan_frame(small, st.background, st.seg, st.search, pieces=n_animals > 1, learned=learned)
        rb = [c for c in sb.candidates if lo <= c.core_area <= hi]
        rl = sorted((c for c in sl.candidates if lo <= c.core_area <= hi), key=lambda c: -c.core_area)
        found_b += min(len(rb), n_animals)
        found_l += min(len(rl), n_animals)
        seen = np.zeros((h, w), bool)
        for b in sb.candidates:  # everything brightness marks as unusual, not only its strong core
            seen[b.y0:b.y0 + b.loose.shape[0], b.x0:b.x0 + b.loose.shape[1]] |= b.loose
        for c in rl[:n_animals]:
            inside = seen[c.y0:c.y0 + c.core.shape[0], c.x0:c.x0 + c.core.shape[1]] & c.core
            parts.append(float(inside.sum()) / max(1, int(c.core.sum())))
        body = learned > 0.5
        for b in rb:
            inside = body[b.y0:b.y0 + b.core.shape[0], b.x0:b.x0 + b.core.shape[1]] & b.core
            agreed.append(float(inside.sum()) / max(1, int(b.core.sum())))
    total = max(1, len(picks) * n_animals)
    fb, fl = found_b / total, found_l / total
    part = float(np.median(parts)) if parts else None
    agree = float(np.median(agreed)) if agreed else None
    learned_better = fl - fb >= CHOICE_MORE_FOUND or (
        fl >= fb - CHOICE_SAME_FOUND and part is not None and part < CHOICE_PART
        and (agree is None or agree < CHOICE_PART))
    return FinderChoice("learned" if learned_better else "brightness", fb, fl, part, len(picks), agree)


@dataclass
class FramePreview:
    """What the tracker finds on one frame looked at alone. Positions are in pixels of the
    full-size picture. Which end is the head is a single-frame guess here; the full run decides
    it over the whole video."""

    frame: int
    time_s: float
    found: bool
    foreign_object: bool  # something too large for an animal, or reaching in, was in view
    centre: tuple[float, float] | None = None
    nose: tuple[float, float] | None = None
    tail_base: tuple[float, float] | None = None
    outline: np.ndarray | None = None  # (n, 2)
    # How long the most animal-like region in view looks, nose to tail base, from its area (cm; None
    # without a scale or with nothing in view). Measured whether or not it passed the size limits, so
    # that a length set far from the animal's can be noticed (see ``length_mismatch``).
    seen_length_cm: float | None = None
    finder: str = "brightness"  # how the animal was found: "brightness" or "learned" (see choose_finder)
    band_narrowed: bool = False  # only a narrow band around the floor is watched for hands (see _prepare)
    # animals sharing the arena: the outlines of the other animal-sized regions in view (at most n - 1; animals
    # touching each other are one region here: the full run separates them)
    others: list = field(default_factory=list)


def length_mismatch(previews: list[FramePreview], length_cm: float, min_frames: int = 3,
                    factor: float = 1.6) -> float | None:
    """If the animal looks much shorter or longer on the checked frames than the length the user set,
    the length it looks (the median over frames where something was seen, cm); otherwise None.

    The tracker accepts regions from 0.3 to 3 times the area expected from the set length, so a length
    about twice the animal's loses the animal on most frames (the owner's first plus-maze video: found
    in 98.5% of frames at 9 and 14 cm, 31% at 18 cm, none at 25 cm). The estimate comes from the
    region's area, which a rearing or curled animal makes smaller, hence the wide ``factor``."""
    seen = [p.seen_length_cm for p in previews if p.seen_length_cm is not None]
    if len(seen) < min_frames or length_cm <= 0:
        return None
    typical = float(np.median(seen))
    if typical * factor < length_cm or typical > factor * length_cm:
        return typical
    return None


def preview_frames(
    video_path: str | Path, context: TrackerContext, frame_numbers: list[int],
    params: ClassicalParams | None = None,
) -> list[FramePreview]:
    """Run the tracker's detection on a few chosen frames, for checking settings before a full
    run. The empty arena is learned exactly as in a full run (this takes a few seconds)."""
    params = params or ClassicalParams()
    n = max(1, int(context.n_animals))
    # animals sharing the arena: a group of touching animals may be up to n animals big, and a hand is judged
    # against that, as in the full run (multi.track_video_multi); before, two mice touching were "a hand"
    pick_params = params
    if n > 1:
        pick_params = ClassicalParams(**{**asdict(params), "segment": params.segment})
        pick_params.max_area_ratio = params.max_area_ratio + (n - 1) * 1.3
    out: list[FramePreview] = []
    with VideoReader(video_path) as reader:
        st = _prepare(reader, context, params)
        for i in sorted({int(f) for f in frame_numbers}):
            small = cv2.resize(reader.read(i), st.size, interpolation=cv2.INTER_AREA)
            scan = st.scan(small)
            cand, _, _, foreign = _pick(scan, st.expected_area, None, np.inf, pick_params)
            preview = FramePreview(frame=i, time_s=float(reader.index.time_s[i]), found=False,
                                   foreign_object=bool(foreign), finder=st.finder_used,
                                   band_narrowed=st.band_narrowed)
            if context.px_per_cm:  # a region "too big" may be the animal itself, with a length set too short
                usable = [c for c in scan.candidates if c.core_area <= SEEN_MAX_AREA_RATIO * st.expected_area]
                if usable:
                    best = max(usable, key=lambda c: c.core_area * c.strength)
                    length_px = float(np.sqrt(best.core_area / MOUSE_AREA_SHARE)) / st.scale
                    preview.seen_length_cm = length_px / float(context.px_per_cm)
            shape = None
            if cand is not None:
                shape = analyse_shape(cand.core, cand.loose, offset=(cand.x0, cand.y0),
                                      difference=cand.difference, boundary=cand.boundary)
            if shape is not None:
                preview.found = True
                preview.centre, preview.nose = st.to_full(shape.centre), st.to_full(shape.nose)
                preview.tail_base = st.to_full(shape.tail_base)
                preview.outline = np.c_[(shape.outline[:, 0] + 0.5) / st.sx - 0.5,
                                        (shape.outline[:, 1] + 0.5) / st.sy - 0.5]
            if n > 1 and cand is not None:
                lo = pick_params.min_area_ratio * st.expected_area
                hi = pick_params.max_area_ratio * st.expected_area
                rest = sorted((c for c in scan.candidates if c is not cand and lo <= c.core_area <= hi),
                              key=lambda c: -c.core_area * c.strength)[:n - 1]
                for c in rest:
                    s = analyse_shape(c.core, c.loose, offset=(c.x0, c.y0), difference=c.difference,
                                      boundary=c.boundary)
                    if s is not None:
                        preview.others.append(np.c_[(s.outline[:, 0] + 0.5) / st.sx - 0.5,
                                                    (s.outline[:, 1] + 0.5) / st.sy - 0.5])
            out.append(preview)
    return out


def track_video(
    video_path: str | Path,
    context: TrackerContext,
    params: ClassicalParams | None = None,
    progress: Callable[[float], bool | None] | None = None,
) -> Tracks:
    """Track one animal through a video (two to four sharing an arena: ``multi.track_video_multi``).

    ``progress`` is called with a fraction between 0 and 1; if it returns ``False`` tracking
    stops early and the frames not reached are left as "not analysed".
    """
    params = params or ClassicalParams()
    if context.n_animals != 1:  # animals sharing the arena: see multi.py
        from .multi import track_video_multi

        return track_video_multi(video_path, context, params, progress)
    from vole.tracking import limit_opencv_threads

    limit_opencv_threads()
    from vole.stage import BACKGROUND, TRACKING, set_stage

    with VideoReader(video_path) as reader:
        index = reader.index
        set_stage(BACKGROUND)
        st = _prepare(reader, context, params)
        set_stage(TRACKING)
        if progress is not None:
            progress(0.0)
        scale, body_px, size, sx, sy = st.scale, st.body_px, st.size, st.sx, st.sy
        expected_area, seg, background = st.expected_area, st.seg, st.background
        max_speed_px = params.max_speed_cm_s / context.animal_length_cm * body_px  # per second

        n = index.n_frames
        time_s = index.time_s
        obs: list[_Observation | None] = [None] * n
        analysed = np.zeros(n, bool)
        foreign = np.zeros(n, bool)
        last_pos: np.ndarray | None = None
        last_t = -np.inf
        cancelled = False
        # The expected size comes from the animal length and scale the user gave, which may be off
        # (on the owner's Y-maze videos the mouse is about twice the expected area). A mouse rearing
        # at an end wall then exceeded "three times the expected size" and was refused as a hand.
        # So "too big" is judged against the animal's own typical size once enough is seen of it.
        own_cores: list[float] = []
        own_area: float | None = None
        takeover = _Takeover(body_px)
        steps = np.diff(time_s)
        motion = np.full(n, np.nan, np.float32)
        body_motion = BodyMotion(background.noise, seg.min_difference,
                                 float(np.median(steps)) if len(steps) else 1.0)
        for i, frame in reader.frames():
            small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            scan = st.scan(small)
            dt = time_s[i] - last_t
            predicted = last_pos if dt <= params.lost_reset_s else None
            max_jump = max(1.5 * body_px, max_speed_px * dt) if predicted is not None else np.inf
            cand, n_plausible, jumped, foreign[i] = _pick(scan, expected_area, predicted, max_jump, params,
                                                          own_area)
            if cand is not None and predicted is not None and n_plausible > 1:
                hi = params.max_area_ratio * max(expected_area, own_area or 0.0)
                plausible = [c for c in scan.candidates if params.min_area_ratio * expected_area <= c.core_area <= hi]
                better = takeover.check(float(time_s[i]), cand, plausible, max_jump)
                if better is not None:
                    cand, jumped = better, True
            else:
                takeover.history.clear()
            analysed[i] = True
            if cand is not None:
                shape = analyse_shape(cand.core, cand.loose, offset=(cand.x0, cand.y0),
                                      difference=cand.difference, boundary=cand.boundary)
                if shape is not None:
                    obs[i] = _Observation(shape, float(cand.core_area), cand.strength, n_plausible, jumped)
                    own_cores.append(float(cand.core_area))
                    if len(own_cores) >= OWN_SIZE_MIN_FRAMES and len(own_cores) % 50 == 0:
                        own_area = float(np.median(own_cores[-OWN_SIZE_WINDOW:]))
                    last_pos, last_t = np.array(shape.centre), time_s[i]
                    motion[i] = body_motion.add(float(time_s[i]), small, cand.core, cand.x0, cand.y0,
                                                cand.centroid)
                else:
                    body_motion.lost()
            else:
                body_motion.lost()
            if progress is not None and i % 200 == 0 and progress(i / n) is False:
                cancelled = True
                break

    shapes = [o.shape if o is not None else None for o in obs]
    if os.environ.get("VOLE_SHAPE_DUMP"):  # for trying ways of deciding head and tail without tracking again
        _dump_shapes(os.environ["VOLE_SHAPE_DUMP"], video_path, time_s, shapes, body_px, sx, sy)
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
    tracks.signals[BODY_MOTION] = np.where(tracks.state[:, 0] == FrameState.NOT_FOUND, np.nan, motion)[:, None]

    tracks.layers["foreign_object"] = _intervals("foreign_object", "auto:size", time_s, foreign, "foreign object")
    tracks.attrs.update(
        tracker="classical",
        version=__version__,
        params={**asdict(params), "finder": st.finder_used, "narrow_band": "on" if st.band_narrowed else "off"},
        finder=st.choice,
        band_narrowed=st.band_narrowed,
        working_scale=scale,
        video={"fingerprint": index.fingerprint, "width": index.width, "height": index.height,
               "n_frames": n},
        px_per_cm=context.px_per_cm,
        polarity=context.polarity,
        animal_length_cm=context.animal_length_cm,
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
