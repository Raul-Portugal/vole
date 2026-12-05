"""Finding one animal in each compartment of a side-view set-up (tail suspension: several mice
hung side by side, one per compartment) and how much of it moves from frame to frame.

What this does, per compartment and frame:

* **The empty compartment** is learned from 60 frames spread over the whole video: for a dark
  animal on a light background, each pixel's brightness is the 90th percentile of its values
  over those frames, so a pixel must show the background in at least a tenth of them. A mouse
  that hangs in exactly the same place for more than nine tenths of the video would be lost
  (hanging mice swing and turn; on the owner's videos each was found in 98-100% of its window).
  "Brightness" is the largest of the red, green and blue values,
  so red tape counts as background and a black mouse does not.
* **The animal** is the set of pixels much darker than the empty compartment (less than
  ``dark_fraction`` of its brightness), cleaned of specks. Its area and centre are recorded.
  A compartment with too little such area has no animal ("not found"), for example before the
  mouse is hung.
* **How much moved**: the share of the animal's pixels that changed between consecutive frames
  (pixels that are animal in one frame and not in the other, divided by the larger of the two
  areas). This is the area-change measure used by DBscorer and EthoVision's mobility; it is
  stored as the track signal ``changed_share``.
* **How much the shape changed**: the same, after moving the previous frame's outline so that
  its centre lies on this frame's (whole pixels). A hanging mouse that only swings keeps its
  shape and scores low; one that struggles, twists or curls up scores high. Stored as the
  track signal ``shape_change``.
* **How much moved over a fifth of a second**: the share of the animal's pixels that changed
  between this frame and the one ``LAG_S`` (0.2 s) earlier, divided by the time between them,
  so it is already per second. Comparing frames a fixed time apart, as freezing programs do
  (Video Freeze, Phobos), keeps the flicker at the outline's edge from growing with the frame
  rate: on BehaviorDEPOT's two scored freezing videos (50 and 30 fps) it separated a person's
  freezing from moving better than consecutive frames (AUC 0.94 and 0.94 against 0.88 and 0.82)
  and its threshold carried over from one video to the other. Stored as the track signal
  ``changed_share_lagged``; used for freezing.
* **How much moved, the same at any frame rate** (``changed_share_30``, per second; used for tail
  suspension since its version 3): the share of the animal's pixels that changed between this frame and
  the latest one at least 1/30 s earlier, divided by the time between them. At 30 frames per second that
  is ``changed_share`` per second; at 60 or 120 it compares frames 2 or 4 apart, so the flicker at the
  outline's edge (about the same per comparison) does not grow with the frame rate. Slower videos compare
  frames further apart, which reads lower; the rate is then multiplied by ``(gap * 30) ** 0.32`` (measured:
  the iMOSS videos at 15 fps then give the 30 fps results within 3.4 s per mouse on average, against 18 s
  more immobility without it). A camera's repeated frame (with two or more compartments: every animal found
  exactly as on the frame before, after a frame where something changed; seen on 1.7% and 2.6% of the frames
  of two of the owner's videos, never bit-identical) is not a measurement: it is left out, and the next frame is compared with the last distinct
  one. With one compartment it cannot be told from a still animal and is kept (its effect on the owner's
  videos: 0 to 3 s of immobility per mouse).
* **When each test started**: the first moment from which the animal is present for
  ``start_hold_s`` seconds without a break (the mouse has been hung). Stored per animal as
  ``attrs["trial_starts_s"]``.

Known limits: a passive pendulum swing moves the whole body and counts as movement (manual
scorers do not count it); the hand that hangs the mouse can count as animal while it is in the
compartment; very fast movement blurs and lowers the contrast.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from vole.arena import Arena
from vole.tracks import FrameState, Tracks
from vole.video import VideoReader

SIGNAL = "changed_share"
SHAPE_SIGNAL = "shape_change"
LAGGED_SIGNAL = "changed_share_lagged"  # already per second (see the module text)
LAG_S = 0.2
RATE_SIGNAL = "changed_share_30"  # already per second, the same at any frame rate (see the module text)
REFERENCE_S = 1.0 / 30.0
FRAME_RATE_EXPONENT = 0.32  # comparisons further apart than 1/30 s, scaled up by (gap * 30) ** this:
# measured on iMOSS's 16 mice (30 fps) against the same videos at 15 fps (docs/notes/tail-suspension-against-a-person-and-a-sensor.md)
GAP_LIMIT = 2.5  # a comparison spanning more than this many usual spans (a jump in the video's clock) is left out:
# the outline's change is bounded, so dividing it by a long time would read a moving animal as still


@dataclass(frozen=True)
class CompartmentParams:
    polarity: str = "dark"  # the animal is darker ("dark") or lighter ("light") than the background
    background_frames: int = 60  # frames spread over the video to learn the empty compartments
    background_percentile: float = 90.0  # for a dark animal; 100 - this for a light one (98 and 100
    # find a mouse that never leaves its place, but agreed less with the blind labels: 80-85% against 85-90%)
    dark_fraction: float = 0.5  # animal: brightness under this share of the background's (dark animal)
    min_area_share: float = 0.004  # of the compartment's area: less than this is "no animal"
    speck_px: int = 40  # dark blobs smaller than this many pixels are ignored (at a picture speck_height tall)
    speck_height: int | None = 720  # speck_px is for a picture this tall, scaled by the area for others (None: not
    # scaled, as before session 33; the owner's videos are 720 tall, iMOSS's 1080)
    start_hold_s: float = 5.0  # present this long without a break: the test has started

    def to_dict(self) -> dict:
        return asdict(self)


def compartment_names(arena: Arena) -> list[str]:
    """The compartments of an arena, in order (zones named ``compartment_1``, ``compartment_2``...)."""
    names = [z for z in arena.zone_names if z.startswith("compartment_")]
    return sorted(names, key=lambda z: int(z.split("_")[1]))


def _brightness(frame: np.ndarray, polarity: str) -> np.ndarray:
    """Largest of the three colour values (dark animal) or smallest (light animal), as float32."""
    if frame.ndim == 2:
        return frame.astype(np.float32)
    return (frame.max(axis=2) if polarity == "dark" else frame.min(axis=2)).astype(np.float32)


def _brightness_u8(frame: np.ndarray, polarity: str) -> np.ndarray:
    if frame.ndim == 2:
        return frame
    return frame.max(axis=2) if polarity == "dark" else frame.min(axis=2)


def _boxes(arena: Arena, width: int, height: int) -> list[tuple[int, int, int, int, np.ndarray]]:
    """Per compartment: the bounding box (x0, y0, x1, y1) inside the picture and the mask of
    the compartment within it."""
    out = []
    for name in compartment_names(arena):
        poly = arena.zones[name]
        x0, y0 = np.maximum(np.floor(poly.min(axis=0)).astype(int), 0)
        x1, y1 = np.minimum(np.ceil(poly.max(axis=0)).astype(int) + 1, [width, height])
        mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(mask, [np.round(poly - [x0, y0]).astype(np.int32)], 1)
        out.append((int(x0), int(y0), int(x1), int(y1), mask.astype(bool)))
    return out


def learn_background(reader: VideoReader, params: CompartmentParams) -> np.ndarray:
    """The empty set-up: per-pixel percentile of brightness over frames spread over the video."""
    n = reader.n_frames
    picks = np.unique(np.linspace(0, n - 1, min(params.background_frames, n)).astype(int))
    stack = [_brightness(reader.read(int(i), fmt="bgr"), params.polarity) for i in picks]
    q = params.background_percentile if params.polarity == "dark" else 100.0 - params.background_percentile
    return np.percentile(np.stack(stack), q, axis=0).astype(np.float32)


def for_size(params: CompartmentParams, height: int) -> CompartmentParams:
    """The settings for a picture ``height`` pixels tall: the speck size scaled by the area."""
    if not params.speck_height or height == params.speck_height:
        return params
    return replace(params, speck_px=max(1, round(params.speck_px * (height / params.speck_height) ** 2)))


def animal_limit(background: np.ndarray, params: CompartmentParams) -> np.ndarray:
    """Per pixel, the whole-number brightness limit of the animal: for a dark animal a pixel is
    animal when its brightness is below the limit (exactly ``brightness < dark_fraction *
    background`` for whole-number brightness), for a light one when it is above."""
    if params.polarity == "dark":
        return np.clip(np.ceil(params.dark_fraction * background), 0, 255).astype(np.uint8)
    # light animal: as far above the background as a dark one is below it
    return np.clip(np.floor(background + (1.0 - params.dark_fraction) * (255.0 - background)), 0, 255
                   ).astype(np.uint8)


def animal_mask(bright: np.ndarray, limit: np.ndarray, region: np.ndarray, params: CompartmentParams,
                ) -> np.ndarray:
    """Pixels of the animal within one compartment (boolean, same shape as ``bright``, which is
    whole-number brightness as from :func:`_brightness_u8`; ``limit`` from :func:`animal_limit`)."""
    mask = (bright < limit) if params.polarity == "dark" else (bright > limit)
    mask &= region
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= params.speck_px
    return keep[labels]


def shifted(mask: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """``mask`` moved by whole pixels (``dy`` down, ``dx`` right), empty where nothing moved in."""
    out = np.zeros_like(mask)
    h, w = mask.shape
    if abs(dy) >= h or abs(dx) >= w:
        return out
    out[max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)] = mask[max(-dy, 0):h + min(-dy, 0),
                                                                     max(-dx, 0):w + min(-dx, 0)]
    return out


def trial_starts(found: np.ndarray, time_s: np.ndarray, hold_s: float) -> list[float | None]:
    """Per animal (column of ``found``): the first time from which it is found for ``hold_s``
    seconds without a break, or None."""
    starts: list[float | None] = []
    for i in range(found.shape[1]):
        start = None
        run_from = None
        for t, f in zip(time_s, found[:, i], strict=True):
            if f:
                if run_from is None:
                    run_from = t
                if t - run_from >= hold_s:
                    start = float(run_from)
                    break
            else:
                run_from = None
        starts.append(start)
    return starts


def track_compartments(video: str | Path, arena: Arena, params: CompartmentParams | None = None,
                       progress: Callable[[float], bool] | None = None) -> Tracks:
    """One track per compartment: the animal's centre and area on every frame, and the share of
    it that changed since the previous frame (signal ``changed_share``). ``progress(fraction)``
    is called now and then; returning False stops early (the rest is "not analysed")."""
    params = params or CompartmentParams()
    from vole.tracking import limit_opencv_threads

    limit_opencv_threads()
    names = compartment_names(arena)
    if not names:
        raise ValueError("the arena has no compartments (zones named compartment_1, compartment_2, ...)")
    with VideoReader(video) as reader:
        index = reader.index
        from vole import __version__

        tracks = Tracks.empty(index.time_s, individuals=names, keypoints=("body_centre",),
                              attrs={"tracker": "compartments", "version": __version__,
                                     "params": params.to_dict(), "polarity": params.polarity,
                                     "video": {"fingerprint": index.fingerprint, "width": index.width,
                                               "height": index.height, "n_frames": index.n_frames}})
        tracks.state[:] = FrameState.NOT_ANALYSED
        limit = animal_limit(learn_background(reader, params), params)
        sized = for_size(params, index.height)
        boxes = _boxes(arena, index.width, index.height)
        min_area = [params.min_area_share * float(m.sum()) for *_, m in boxes]
        changed = np.full((tracks.n_frames, len(names)), np.nan, np.float32)
        shape = np.full((tracks.n_frames, len(names)), np.nan, np.float32)
        lagged = np.full((tracks.n_frames, len(names)), np.nan, np.float32)
        rate30 = np.full((tracks.n_frames, len(names)), np.nan, np.float32)
        repeats = 0
        steps = np.diff(index.time_s)
        typical = float(np.median(steps)) if len(steps) else 1.0
        keep = max(2, int(math.ceil(LAG_S / max(typical, 1e-6))) + 2)
        recent: list[deque] = [deque(maxlen=keep) for _ in names]  # (time, mask) of unbroken frames
        keep30 = max(2, int(math.ceil(REFERENCE_S / max(typical, 1e-6))) + 4)
        distinct: list[deque] = [deque(maxlen=keep30) for _ in names]  # (time, mask) of unbroken, not repeated frames
        previous: list[np.ndarray | None] = [None] * len(names)
        prev_centre: list[tuple[float, float]] = [(0.0, 0.0)] * len(names)
        last_frame = -2
        was_unchanged = True  # (the first frames cannot be repeats)
        row_of = {int(f): r for r, f in enumerate(tracks.frame)}
        n = reader.n_frames
        for i, frame in reader.frames(fmt="bgr"):
            r = row_of.get(i)
            if r is None:
                continue
            pending = []  # (compartment, mask, area, unchanged since the previous frame) of the animals found
            for k, (x0, y0, x1, y1, region) in enumerate(boxes):
                bright = _brightness_u8(frame[y0:y1, x0:x1], params.polarity)
                mask = animal_mask(bright, limit[y0:y1, x0:x1], region, sized)
                area = int(mask.sum())
                if area < min_area[k]:
                    tracks.state[r, k] = FrameState.NOT_FOUND
                    previous[k] = None
                    recent[k].clear()
                    distinct[k].clear()
                    continue
                ys, xs = np.nonzero(mask)
                cy, cx = float(ys.mean()), float(xs.mean())
                tracks.position[r, k, 0] = (cx + x0, cy + y0)
                tracks.confidence[r, k, 0] = 1.0
                tracks.area[r, k] = area
                tracks.state[r, k] = FrameState.GOOD
                before = previous[k]
                unchanged = False
                if before is not None and i == last_frame + 1:
                    larger = max(area, int(before.sum()))
                    changed[r, k] = np.count_nonzero(mask ^ before) / larger
                    unchanged = changed[r, k] == 0
                    py, px = prev_centre[k]
                    moved = shifted(before, int(round(cy - py)), int(round(cx - px)))
                    shape[r, k] = np.count_nonzero(mask ^ moved) / larger
                if i != last_frame + 1:
                    recent[k].clear()
                    distinct[k].clear()
                now = float(tracks.time_s[r])
                pending.append((k, mask, area, unchanged))
                earlier = [(t, m) for t, m in recent[k] if now - t >= LAG_S - 0.25 * typical]
                if earlier and now - earlier[-1][0] <= LAG_S + GAP_LIMIT * typical:
                    t0, m0 = earlier[-1]
                    lagged[r, k] = np.count_nonzero(mask ^ m0) / max(area, int(m0.sum())) / (now - t0)
                recent[k].append((now, mask))
                previous[k] = mask
                prev_centre[k] = (cy, cx)
            # a camera's repeated frame: every animal found (two or more) exactly as on the frame before, after
            # a frame where something changed (repeats come one at a time; animals that are all perfectly still
            # for longer, as in a drawn video, are still, not repeated)
            all_unchanged = len(pending) >= 2 and all(u for *_, u in pending)
            repeated = all_unchanged and not was_unchanged
            was_unchanged = all_unchanged
            repeats += int(repeated)
            now = float(tracks.time_s[r])
            for k, mask, area, _ in pending if not repeated else ():
                back = [(t, m) for t, m in distinct[k] if now - t >= REFERENCE_S - 0.25 * min(typical, REFERENCE_S)]
                if back and now - back[-1][0] <= GAP_LIMIT * max(typical, REFERENCE_S):
                    t0, m0 = back[-1]
                    gap = now - t0
                    rate30[r, k] = (np.count_nonzero(mask ^ m0) / max(area, int(m0.sum())) / gap
                                    * max(gap / REFERENCE_S, 1.0) ** FRAME_RATE_EXPONENT)
                distinct[k].append((now, mask))
            last_frame = i
            if progress is not None and i % 100 == 0 and progress(i / max(n, 1)) is False:
                tracks.attrs["cancelled"] = True
                break
        else:
            tracks.attrs["cancelled"] = False
    tracks.signals[SIGNAL] = changed
    tracks.signals[SHAPE_SIGNAL] = shape
    tracks.signals[LAGGED_SIGNAL] = lagged
    tracks.signals[RATE_SIGNAL] = rate30
    tracks.attrs["repeated_frames"] = int(repeats)
    found = tracks.state == FrameState.GOOD
    tracks.attrs["trial_starts_s"] = trial_starts(found, tracks.time_s, params.start_hold_s)
    return tracks


@dataclass
class CompartmentPreview:
    """What the compartment tracker finds on one frame: per compartment, the animal's outline
    (largest piece, picture pixels) and area, or None where there is no animal."""

    frame: int
    time_s: float
    outlines: list[np.ndarray | None]
    areas: list[int]


def preview(video: str | Path, arena: Arena, frame_numbers: list[int], params: CompartmentParams | None = None,
            ) -> list[CompartmentPreview]:
    """The animals found on a few frames, for the Check step (learns the empty compartments
    first, so it takes a few seconds)."""
    params = params or CompartmentParams()
    out = []
    with VideoReader(video) as reader:
        limit = animal_limit(learn_background(reader, params), params)
        sized = for_size(params, reader.index.height)
        boxes = _boxes(arena, reader.index.width, reader.index.height)
        for f in frame_numbers:
            frame = reader.read(int(f), fmt="bgr")
            outlines, areas = [], []
            for x0, y0, x1, y1, region in boxes:
                mask = animal_mask(_brightness_u8(frame[y0:y1, x0:x1], params.polarity), limit[y0:y1, x0:x1],
                                   region, sized)
                area = int(mask.sum())
                areas.append(area)
                if area < params.min_area_share * float(region.sum()):
                    outlines.append(None)
                    continue
                contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                biggest = max(contours, key=cv2.contourArea)
                outlines.append(biggest.reshape(-1, 2).astype(float) + [x0, y0])
            out.append(CompartmentPreview(int(f), float(reader.index.time_s[int(f)]), outlines, areas))
    return out


def even_compartments(x0: float, y0: float, x1: float, y1: float, n: int, gap: float = 0.0,
                      px_per_cm: float | None = None) -> Arena:
    """``n`` equal compartments side by side between ``x0`` and ``x1`` (a gap of ``gap`` pixels
    between neighbours for the walls), from ``y0`` down to ``y1``."""
    width = (x1 - x0 - gap * (n - 1)) / n
    zones = {}
    for k in range(n):
        a = x0 + k * (width + gap)
        zones[f"compartment_{k + 1}"] = np.array([(a, y0), (a + width, y0), (a + width, y1), (a, y1)], float)
    return Arena(name="compartments", zones=zones, px_per_cm=px_per_cm, kind="compartments")


def changed_share_per_second(tracks: Tracks, individual: int) -> np.ndarray:
    """The ``changed_share`` signal divided by the time since the previous frame, so that a
    dropped frame does not look like a burst of movement and thresholds do not depend on the
    frame rate (NaN where unknown)."""
    s = tracks.signals[SIGNAL][:, individual].astype(float)
    dt = np.diff(tracks.time_s, prepend=math.nan)
    if len(dt) > 1:
        dt[dt > GAP_LIMIT * float(np.nanmedian(dt))] = math.nan  # a jump in the clock: no comparison
    with np.errstate(invalid="ignore", divide="ignore"):
        return s / dt
