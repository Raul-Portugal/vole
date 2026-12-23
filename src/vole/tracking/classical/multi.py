"""The fast tracker for two to four animals sharing one arena (milestone 6).

It reuses everything the one-animal tracker does to learn the empty arena and to find animal-like
regions, and adds what several animals need:

1. **Count the animals in each region.** Animals that touch make one region. Its size, against
   the size of one animal measured in this video, says how many it holds; where that falls short
   of the animals expected, the predicted positions say which region took in the missing one.
2. **Split a region holding several animals** around the positions predicted for them (each pixel
   goes to the nearest of the parts, refined a few times), and measure each part as a body.
3. **Give each region or part to an animal** by the best overall match between predicted and found
   positions (no animal takes two, no region two animals unless it was split for them).
4. **Contacts.** Frames where animals shared a region, where an animal vanished beside another, or
   where two animals passed so close that the match could have gone either way, are joined into
   contact events. After each one, which animal is which can be wrong. Over the whole video, each
   contact is then judged on the evidence around it: how each animal entered and left it
   (position, direction of travel and heading carried across the contact) and how each animal
   looks (its contrast against the floor and its size) before and after. Where the animals look
   clearly different, appearance decides. A contact is **listed for review** unless the evidence
   for the names kept is clearly stronger than for any exchange.

Nothing is invented: a hidden animal is "not found", frames in contact are marked doubtful.
Identity is never promised (docs/DESIGN.md section 6.2); every contact where names could have been
exchanged is listed, with a one-key exchange in the application (``vole.corrections``).
"""

from __future__ import annotations

import itertools
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from vole import __version__
from vole.tracks import CLASSICAL_KEYPOINTS, FrameState, IntervalLayer, Outlines, Tracks
from vole.video import VideoReader

from ..context import TrackerContext
from .segment import Candidate
from .shape import BodyShape, analyse_shape
from .tracker import (
    OWN_SIZE_MIN_FRAMES,
    OWN_SIZE_WINDOW,
    ClassicalParams,
    _confidence,
    _foreign,
    _intervals,
    _learn_background,
    _Observation,
    _prepare,
    _resolve_head_tail,
    _trial_start,
)

MAX_ANIMALS = 4
BODY_SPLIT = False  # split touching animals along their bodies of the frame before (else between centres)
MIN_PIECE = 0.25  # a separate strong piece this share of an animal's size counts as an animal of its own
CONTACT_GAP_S = 0.3  # contact frames this close in time belong to one contact
CLOSE_PASS_MARGIN = 0.35  # body lengths: a match that the other way round would cost less than this more
VELOCITY_WINDOW_S = 0.25  # direction of travel just before and after a contact, from this long
MAX_CARRY_S = 1.0  # entry and exit motion is carried across at most this long (mice stop and turn)
APPEARANCE_CLEAR = 4.0  # animals differ in look by this many within-animal spreads: appearance decides
DECIDED_MARGIN = 0.6  # body lengths of evidence by which the kept names must beat any exchange
APPEARANCE_CONFLICT = 1.0  # spreads: the look favours an exchange by this much: the contact is listed
# appearance leaves a contact off the list only when its choice wins by this many spreads. Drawn mice told
# apart by coat: 77-93 (45 contacts, none wrong); three real black mice of one strain (UDMT, session 17):
# 0-4.9, and above 2 (the old bar) it exchanged names wrongly.
APPEARANCE_SURE = 10.0
BACKWARD_SEED_S = 0.3  # the backward pass starts from this long after a contact and ends this long before it
LONG_CONTACT_S = 2.0  # longer contacts are always listed unless appearance decides
# The frame-to-frame match inside a contact never came closer than this (body lengths) to giving the
# animals the other way round, and the backward pass agrees: the names are taken as kept. Set on the drawn
# 'tune' videos (none kept wrongly at 0.85 or more; at 0.8 one), checked on the 'test' videos (0.9 before
# the backward pass existed).
ONLINE_SURE = 0.85
# Learned identity (session 17, ``vole.identity``): pictures of each animal alone, this many per second
# An animal found again within this many body lengths of where another just was, or a position leaping
# more than LEAP_LENGTHS in one frame (the fastest mouse covers about 0.3 at 30 frames a second), may have
# taken the other's name: marked as a contact.
NEAR_LENGTHS = 1.5
LEAP_LENGTHS = 0.5
# a region fainter than this share of the strongest animal-sized region in the same frame is not an animal. On
# UDMT's five black mice (session 17) a shadow on the wall beside the floor, 8-10 grey levels darker than the
# empty arena, was taken for a fifth mouse for 12 s while two real mice touching were taken for one, and their
# names changed unlisted; the mice there differ from the floor by 139-187
FAINT_REGION_SHARE = 0.2
CROPS_PER_S = 15.0
# the learned look decides a contact when every fragment entering and leaving it is at least this sure
IDENTITY_SURE = 0.99
# ... and every one of those fragments is its group's own choice by at least this distance margin (in typical
# distances of a picture from its group's centre; a fragment pushed off its nearest group is negative). On the
# real UDMT mice (session 17), fragments with a margin of 4 or more were right on 98.9% of the person's frames;
# the right fragments' margins: 5% under 8.0, the wrong ones 1.7-7.7 or negative
IDENTITY_MARGIN = 4.0
# and only when the pictures fall into clearly separate groups (silhouette score)
IDENTITY_MIN_SILHOUETTE = 0.5
# and only after it agreed with the contacts the tracker was certain of (never used in training): on the
# fragments either side of each (at least IDENTITY_EXAM_MIN of them, this share agreeing; identical drawn mice
# agreed on 5/12, 8/12, 17/27), and on fragments joined by chains of them at least 20 s apart, this share
# agreeing and that many agreements by chance (1 in n animals each) less likely than IDENTITY_EXAM_CHANCE
IDENTITY_EXAM_MIN = 8
IDENTITY_EXAM_SHARE = 0.95
IDENTITY_EXAM_CHANCE = 0.01
# After the exam, the look decides over chains of stretches joined by the contacts the tracking was certain of
# (``vole.identity.fragments.pool_chains``), so a short stretch borrows the evidence of the long ones it is joined to.
IDENTITY_POOL = True
# Where touching animals make one shape, what is reported and drawn of each (position, outline, pose crop) comes
# from the learned splitter (``vole.tracking.split``) when this copy of Vole has one and the animals are all darker or
# all lighter than the floor. Names, motion and contacts keep the classical split (each pixel to the nearest expected
# position), on which their rules were set: with the learned split deciding names, drawn pairs had 7 and 13 contacts
# listed instead of 2 and 7.
LEARNED_SPLIT = os.environ.get("VOLE_LEARNED_SPLIT", "1") != "0"  # "0": off, for comparisons


@dataclass
class CageOptions:
    """Tracking in a home cage (``vole.homecage``): given only there, so every other test is tracked as before.

    ``other_samples``: grey frames from the cage's other recordings (``vole.homecage.background``), so that mice
    asleep in one heap for the whole file are not learned as part of the empty cage. ``heap_min``: a shape holding
    at least this many mice that stays put is a heap (``heaps.mark_heaps``): no position is reported for the mice in
    it, only that they are in it (signals ``heap_size``, ``group_size``, ``group_x``, ``group_y``). ``partial_start``: start following the mice even when not
    all of them have been seen apart (in a home cage they may stay in a heap for the whole file).
    ``scene_changes``: frames where the cage was changed or moved (``vole.homecage.scenes``): the empty cage is
    learned again for each stretch, the mice are followed afresh after it, and the change is listed as a contact of
    all of them (names are not carried across it). ``every``: follow the mice on every ``every``-th frame only
    (the hours tracked in full are too many for 24/7 recording, docs/HOMECAGE.md H5): the tracks then hold those
    frames only, on their own timestamps, and ``attrs["frame_step"]`` says how many video frames each step is
    (``scene_changes`` stay video frame numbers)."""

    other_samples: np.ndarray | None = None
    heap_min: int = 3
    partial_start: bool = True
    scene_changes: tuple[int, ...] = ()
    every: int = 1


class _EveryNth:
    """A video seen as its every ``step``-th frame: frame k is the video's frame k * step."""

    def __init__(self, reader: VideoReader, step: int) -> None:
        import dataclasses

        self.base, self.step = reader, int(step)
        ix = reader.index
        self.index = dataclasses.replace(ix, pts=ix.pts[::self.step], keyframe=np.ones(len(ix.pts[::self.step]), bool))

    @property
    def n_frames(self) -> int:
        return self.index.n_frames

    def read(self, i: int, fmt: str = "gray") -> np.ndarray:
        return self.base.read(int(i) * self.step, fmt)

    def frames(self, start: int = 0, stop: int | None = None, fmt: str = "gray"):  # noqa: ANN201
        stop = self.n_frames if stop is None else min(stop, self.n_frames)
        for i, frame in self.base.frames(start * self.step, (stop - 1) * self.step + 1, fmt):
            if i % self.step == 0:
                yield i // self.step, frame


@dataclass
class ContactEvent:
    """A stretch of time during which some animals' names could have been exchanged."""

    start_s: float
    stop_s: float
    animals: list[int]  # indices of the animals involved, sorted
    kind: str  # "merged" (shared one region), "hidden" (one vanished beside another), "close" (passed close),
    # "lost" (several out of sight at once)
    exchange: list[int] = field(default_factory=list)  # the names after: animals[k] continues as exchange[k]
    listed: bool = True
    decided_by: str = ""  # "appearance", "motion" or "" (not decided: listed)
    margin: float = 0.0  # body lengths (motion) or spreads (appearance) by which the choice won
    # the smallest margin of the frame-to-frame match inside the contact (body lengths): how close the
    # tracker came, on its worst frame, to giving the animals the other way round
    online_margin: float = 0.0
    # how much better (within-animal spreads) the names kept fit each animal's look before and after than
    # the best exchange; negative when the look favours an exchange
    appearance_margin: float | None = None
    # the contact followed again backwards in time, from just after it to just before it: "agree" (the
    # same names as the forward pass), "disagree", or "" (could not be followed)
    backward: str = ""
    backward_exchange: list[int] = field(default_factory=list)  # the names the backward pass gives (as ``exchange``)
    # what the learned look of each animal says (``vole.identity``): the names after (as ``exchange``) and
    # how sure (the least sure fragment entering or leaving the contact); empty when it cannot say
    identity_exchange: list[int] = field(default_factory=list)
    identity_sure: float = 0.0

    def to_dict(self, names: list[str]) -> dict:
        d = asdict(self)
        d["animal_names"] = [names[i] for i in self.animals]
        return d


@dataclass
class _Centre:
    """Where a part of a region is, for the backward pass (no shape measured)."""

    centre: tuple[float, float]


@dataclass
class _Stored:
    """A region kept from the forward pass, small: its strong pixels, packed."""

    x0: int
    y0: int
    shape: tuple[int, int]
    bits: bytes
    core_area: int
    strength: float
    centroid: tuple[float, float]
    tone: float | None = None  # signed, kept only with polarity "both" (see Candidate.tone)

    @classmethod
    def of(cls, c: Candidate) -> _Stored:
        return cls(c.x0, c.y0, c.core.shape, np.packbits(c.core).tobytes(), int(c.core_area), float(c.strength),
                   c.centroid, None if c.signed is None else c.tone())

    def candidate(self) -> Candidate:
        h, w = self.shape
        core = np.unpackbits(np.frombuffer(self.bits, np.uint8), count=h * w).reshape(h, w).astype(bool)
        return Candidate(x0=self.x0, y0=self.y0, loose=core, core=core, difference=None, area=self.core_area,
                         core_area=self.core_area, strength=self.strength, centroid=self.centroid,
                         boundary=core & False,
                         signed=None if self.tone is None else np.full(core.shape, self.tone, np.float32))


@dataclass
class _Detection:
    shape: BodyShape
    core_area: float
    strength: float
    region: int  # index of the region (candidate) it came from
    shared: int  # how many animals that region was split among (1 = alone)
    pts: np.ndarray | None = None  # (N, 2) some of its strong pixels, working coordinates: its body
    tone: float | None = None  # signed contrast (darker positive), polarity "both" only
    # the body as the learned splitter cut it, for what is reported and drawn (positions, outline, pose crops);
    # names, motion and contacts follow ``shape`` (the classical split), on which their rules were set
    shown: BodyShape | None = None

    @property
    def look(self) -> float:
        """The contrast that tells animals apart: signed when some may be darker and some lighter."""
        return self.strength if self.tone is None else self.tone


def _split(cand: Candidate, seeds: np.ndarray, iterations: int = 6,
           bodies: list[np.ndarray] | None = None) -> list[tuple[np.ndarray, np.ndarray]]:
    """Split a region among ``len(seeds)`` animals. With ``bodies`` (each animal's strong pixels on the
    frame before, moved by its predicted movement), each pixel goes to the animal whose body it lies
    nearest: the cut follows the bodies' shapes, so two long bodies lying side by side are not cut across.
    Otherwise each pixel goes to the nearest part centre, the centres move to their pixels' mean, a few
    times over. The loose pixels follow their nearest core part. Returns ``(core, loose)`` crops per
    part, in the order of ``seeds`` (crop coordinates; seeds are in full-frame working pixels)."""
    ys, xs = np.nonzero(cand.core)
    pts = np.c_[xs + cand.x0, ys + cand.y0].astype(np.float64)
    ly, lx = np.nonzero(cand.loose)
    lpts = np.c_[lx + cand.x0, ly + cand.y0].astype(np.float64)
    centres = np.asarray(seeds, np.float64).copy()
    k = len(centres)
    shapes = bodies if bodies is not None and len(bodies) == k and all(b is not None for b in bodies) else None

    def dist(q: np.ndarray) -> np.ndarray:  # (N, k): plain, or along each animal's own body shape
        diff = q[:, None, :] - centres[None]
        if shapes is None:
            return (diff ** 2).sum(-1)
        return np.stack([np.einsum("ni,ij,nj->n", diff[:, j], shapes[j], diff[:, j]) for j in range(k)], 1)

    for _ in range(iterations):
        lab = dist(pts).argmin(1)
        for j in range(k):
            if np.any(lab == j):
                centres[j] = pts[lab == j].mean(0)
    lab = dist(pts).argmin(1)
    llab = dist(lpts).argmin(1)
    return _parts(cand, ys, xs, lab, ly, lx, llab, k)


def _parts(cand: Candidate, ys, xs, lab, ly, lx, llab, k: int) -> list[tuple[np.ndarray, np.ndarray]]:  # noqa: ANN001
    out = []
    for j in range(k):
        core = np.zeros_like(cand.core)
        core[ys[lab == j], xs[lab == j]] = True
        loose = np.zeros_like(cand.loose)
        loose[ly[llab == j], lx[llab == j]] = True
        out.append((core, loose | core))
    return out


def _body_points(core: np.ndarray, c: Candidate, most: int = 300) -> np.ndarray:
    """Some of a part's strong pixels (evenly picked), in working coordinates."""
    ys, xs = np.nonzero(core)
    step = max(1, len(xs) // most)
    return np.c_[xs[::step] + c.x0, ys[::step] + c.y0].astype(np.float64)


def _largest_piece(mask: np.ndarray) -> np.ndarray:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 2:
        return mask
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return lab == k


class _Motion:
    """Last known position and velocity of one animal (working pixels)."""

    def __init__(self) -> None:
        self.history: list[tuple[float, np.ndarray]] = []
        self.body: np.ndarray | None = None  # inverse covariance of its body, last seen alone (its shape)

    def set_body(self, d: _Detection) -> None:
        """Remember the body's shape (length and direction) from a frame where the animal was alone."""
        if d.shared != 1 or d.pts is None or len(d.pts) < 10:
            return
        cov = np.cov(d.pts.T) + np.eye(2) * 0.5
        self.body = np.linalg.inv(cov / np.sqrt(np.linalg.det(cov)))  # shape only, not size

    def body_at(self, pred: np.ndarray | None) -> np.ndarray | None:
        return self.body if pred is not None else None

    def add(self, t: float, p: tuple[float, float]) -> None:
        self.history.append((t, np.asarray(p, np.float64)))
        if len(self.history) > 12:
            self.history.pop(0)

    def last(self) -> tuple[float, np.ndarray] | None:
        return self.history[-1] if self.history else None

    def predict(self, t: float, lost_reset_s: float) -> np.ndarray | None:
        if not self.history:
            return None
        t1, p1 = self.history[-1]
        if t - t1 > lost_reset_s:
            return None
        old = [h for h in self.history if t1 - h[0] <= VELOCITY_WINDOW_S]
        t0, p0 = old[0]
        v = (p1 - p0) / (t1 - t0) if t1 > t0 else np.zeros(2)
        return p1 + v * min(t - t1, 0.2)


def _counts(regions: list[Candidate], unit: float, n: int, preds: list[np.ndarray | None],
            reach: float) -> list[int]:
    """How many animals each region holds: from its size against one animal's, then, where the
    regions hold fewer animals than are present, giving the missing ones to the regions their
    predicted positions lie in."""
    ratio = [c.core_area / unit for c in regions]
    k = [int(np.clip(np.floor(r + 0.4), 1, n)) for r in ratio]
    while sum(k) > n and any(x > 1 for x in k):  # more than there are: take back from the least full
        j = min((i for i in range(len(k)) if k[i] > 1), key=lambda i: ratio[i] / k[i])
        k[j] -= 1
    known = [p for p in preds if p is not None]
    if sum(k) < n and known:
        # for each region, the predicted animals whose nearest region it is (within reach)
        near = [0] * len(regions)
        for p in known:
            d = [float(np.hypot(c.centroid[0] - p[0], c.centroid[1] - p[1])) for c in regions]
            j = int(np.argmin(d))
            if d[j] <= reach:
                near[j] += 1
        while sum(k) < n:
            short = [i for i in range(len(k)) if near[i] > k[i] and ratio[i] / (k[i] + 1) > 0.45]
            if not short:
                break
            j = max(short, key=lambda i: ratio[i] / (k[i] + 1))
            k[j] += 1
    return k


def track_video_multi(
    video_path: str | Path,
    context: TrackerContext,
    params: ClassicalParams | None = None,
    progress: Callable[[float], bool | None] | None = None,
    names: list[str] | None = None,
    learned_identity: str = "auto",
    cage: CageOptions | None = None,
) -> Tracks:
    """Track ``context.n_animals`` animals (2 to 4) sharing one arena.

    ``learned_identity``: "auto" learns what each animal looks like (``vole.identity``) when PyTorch is
    installed, on a GPU if there is one; "off" never does; "on" fails without PyTorch. ``cage``: home-cage
    tracking (:class:`CageOptions`); None for every other test."""
    params = params or ClassicalParams()
    n = int(context.n_animals)
    if not 2 <= n <= MAX_ANIMALS:
        raise ValueError(f"this tracker follows 2 to {MAX_ANIMALS} animals in one arena")
    names = list(names) if names else [f"animal_{i + 1}" for i in range(n)]
    if len(names) != n or len(set(names)) != n:
        raise ValueError("give one distinct name per animal")
    from vole.tracking import limit_opencv_threads

    limit_opencv_threads()
    from vole.identity import CropStore
    from vole.identity.learn import available

    if learned_identity not in ("auto", "on", "off"):
        raise ValueError("learned_identity is 'auto', 'on' or 'off'")
    if learned_identity == "on" and not available():
        raise RuntimeError("learned identity needs PyTorch (the 'train' add-on)")
    use_identity = learned_identity != "off" and available()
    crops = CropStore()
    last_crop = np.full(n, -np.inf)
    track_share = 0.85 if use_identity else 1.0
    from vole.stage import BACKGROUND, CONTACTS, TRACKING_SEVERAL, set_stage

    step = max(1, int(cage.every)) if cage is not None else 1
    with VideoReader(video_path) as full:
        reader = _EveryNth(full, step) if step > 1 else full
        index = reader.index
        set_stage(BACKGROUND)
        st = _prepare(reader, context, params, None if cage is None else cage.other_samples)
        set_stage(TRACKING_SEVERAL)
        if progress is not None:
            progress(0.0)
        body_px, expected_area = st.body_px, st.expected_area
        max_speed_px = params.max_speed_cm_s / context.animal_length_cm * body_px
        # a group of touching animals may be up to n animals big; a hand is judged against that
        group_params = ClassicalParams(**{**asdict(params), "segment": params.segment})
        group_params.max_area_ratio = params.max_area_ratio + (n - 1) * 1.3

        T = index.n_frames
        time_s = index.time_s
        dets: list[list[_Detection | None]] = [[None] * n for _ in range(T)]
        # a home cage changed during the file: the empty cage of each stretch, from that stretch's frames
        stretches: dict[int, object] = {}
        # a cage change at video frame c: the first tracked row at or after it (row i is video frame i * step)
        cuts = sorted({-(-int(c) // step) for c in (cage.scene_changes if cage is not None else ()) if 0 < -(-int(c) // step) < T})
        if cuts:
            bounds = [0, *cuts, T]
            for lo, hi in zip(bounds[:-1], bounds[1:], strict=True):
                if hi - lo >= 5:
                    stretches[lo] = _learn_background(
                        reader, st.size, context.polarity, params.n_background_frames, st.search, st.seg,
                        expected_area, params, cage.other_samples, {}, span=(lo, hi))[0]
            st.background = stretches.get(0, st.background)
        contact = np.zeros((T, n, n), bool)  # animals i and j could be confused on this frame
        kind = np.zeros((T, n, n), np.int8)  # 1 close, 2 hidden, 3 merged, 4 lost (the strongest wins)
        # how much worse (body lengths) the frame's match would have been with the two exchanged
        margin = np.full((T, n, n), np.inf, np.float32)
        analysed = np.zeros(T, bool)
        foreign = np.zeros(T, bool)
        motions = [_Motion() for _ in range(n)]
        own_cores: list[float] = []
        own_area: float | None = None
        cancelled = False
        initialised = False
        first_apart: int | None = None  # the first frame on which every animal was seen apart from the others
        stored: list[list[_Stored] | None] = [None] * T  # each frame's regions, for the backward pass
        splitter = None
        # Not with a dark and a light animal together: their contrast already tells them apart, and the shape the
        # tracker hands over holds only part of the light animal on a light floor, so the splitter mixed their pixels
        # (DAMM home cage: the coat's margin fell from about 25 spreads to 5-9 and 8 of 13 contacts were listed).
        if LEARNED_SPLIT and context.polarity != "both":
            from vole.tracking.split import LearnedSplitter, splitter_path

            sp = splitter_path()
            splitter = LearnedSplitter(sp) if sp is not None else None
        units = np.full(T, np.nan)

        for i, frame in reader.frames():
            analysed[i] = True
            t = float(time_s[i])
            if i in stretches and i > 0:  # the cage changed: a new empty cage, and the mice followed afresh
                st.background = stretches[i]
                motions = [_Motion() for _ in range(n)]
                initialised = False
            small = cv2.resize(frame, st.size, interpolation=cv2.INTER_AREA)
            scan = st.scan(small, pieces=True, min_piece=MIN_PIECE * expected_area)
            unit = own_area or expected_area
            # something reaching in: the frame is marked, but as with one animal (tracker._pick) only change much
            # fainter than the animals crossing the band still lets their positions be read. A dark mouse rearing at
            # a white wall throws a faint change onto the wall beside it, which refused both mice on 7% of the
            # owner's social video (2026-12-03)
            refused = False
            if _foreign(scan, expected_area, group_params, own_area):
                foreign[i] = True
                refused = _foreign(scan, expected_area, group_params, own_area, ignore_faint_outside=True)
            if not refused:
                lo = params.min_area_ratio * expected_area
                hi = group_params.max_area_ratio * max(expected_area, own_area or 0.0)
                regions = [c for c in scan.candidates if lo <= c.core_area <= hi]
                regions = _not_faint(regions)
                units[i] = unit
                if regions:
                    preds = [m.predict(t, params.lost_reset_s) for m in motions]
                    if not initialised and len(regions) < n:
                        preds = [None] * n  # wait until every animal is seen apart once
                    found = _assign(regions, preds, unit, n, body_px, max_speed_px, motions, t,
                                    splitter=splitter, image=small,
                                    partial_start=cage is not None and cage.partial_start)
                    stored[i] = [_Stored.of(c) for c in regions]
                    if found is not None:
                        initialised = True
                        for a, det in enumerate(found):
                            dets[i][a] = det
                        _mark_contacts(i, found, preds, contact, kind, margin, body_px)
                        alone = [d for d in found if d is not None and d.shared == 1]
                        if len(alone) == n:
                            first_apart = i if first_apart is None else first_apart
                            own_cores.extend(d.core_area for d in alone)
                            if len(own_cores) >= OWN_SIZE_MIN_FRAMES and (i % 50 == 0 or own_area is None):
                                own_area = float(np.median(own_cores[-OWN_SIZE_WINDOW:]))
                        for a, det in enumerate(found):
                            if det is not None:
                                motions[a].add(t, det.shape.centre)
                                if BODY_SPLIT:
                                    motions[a].set_body(det)
                        if use_identity:
                            _gather(crops, last_crop, found, frame, st, body_px, i, t)
            if progress is not None and i % 200 == 0 and progress(track_share * i / T) is False:
                cancelled = True
                break

    set_stage(CONTACTS)
    _mark_lost(dets, analysed, time_s, contact, kind, margin)
    _mark_reappear(dets, analysed, contact, kind, margin, body_px)
    events = _contact_events(time_s, contact, kind, margin, n)
    for ev in events:
        ev.backward, ev.backward_exchange = _backward(ev, stored, units, dets, time_s, n, body_px, max_speed_px,
                                                      params.lost_reset_s)
    ident_record: dict = {"used": False}
    ident = None
    if use_identity and not cancelled:
        ident, ident_record = _learn_identity(crops, events, dets, time_s, body_px, n, progress, track_share)
        if ident_record.get("stopped") == "cancelled":  # Stop pressed while learning: not a finished analysis
            cancelled = True
    elif learned_identity != "off":
        ident_record["why"] = "needs PyTorch (the 'train' add-on)"
    else:
        ident_record["why"] = "turned off"
    unpooled = ident_record.pop("_unpooled", None)
    if unpooled is not None:  # what deciding fragment by fragment would have left listed, from the same training
        import copy

        alone = _decide(copy.deepcopy(events), dets, time_s, body_px, n, unpooled)
        ident_record["pooled"]["listed_without_pooling"] = int(sum(e.listed for e in alone))
    events = _decide(events, dets, time_s, body_px, n, ident)
    for c in cuts:  # names are not carried across a cage change: listed until every mouse is found again
        stop = c
        while stop < T - 1 and not all(dets[stop][a] is not None for a in range(n)):
            stop += 1
        events.append(ContactEvent(start_s=float(time_s[max(c - 1, 0)]), stop_s=float(time_s[stop]),
                                   animals=list(range(n)), kind="cage changed", exchange=list(range(n))))
    if cuts:
        events.sort(key=lambda e: e.start_s)
    perm = _label_map(events, time_s, n)
    if os.environ.get("VOLE_IDENTITY_DUMP") and len(crops):  # for trying ways of learning without tracking again
        pics_, lab_, frm_, t_ = crops.arrays()
        np.savez_compressed(os.environ["VOLE_IDENTITY_DUMP"], pics=pics_, label=lab_, frame=frm_, t=t_, perm=perm,
                            time_s=time_s, c_start=np.array([e.start_s for e in events]),
                            c_stop=np.array([e.stop_s for e in events]),
                            c_animals=np.array([e.animals + [-1] * (n - len(e.animals)) for e in events]).reshape(-1, n),
                            c_certain=np.array([e.online_margin >= ONLINE_SURE and e.backward == "agree" for e in events]))
    learned = ident_record.pop("_learned", None)
    if learned is not None:  # each fragment under the name it ends up with: to check the look against a person
        fr, res = learned
        rows = []
        for f in range(len(fr)):
            fi = min(int(np.searchsorted(time_s, (fr.start_s[f] + fr.stop_s[f]) / 2)), T - 1)
            a = int(np.flatnonzero(perm[fi] == fr.label[f])[0])
            rows.append([a, float(fr.start_s[f]), float(fr.stop_s[f]), int(res.fragment_group[f]),
                         round(float(res.fragment_sure[f]), 4), int(fr.size[f])])
        ident_record["fragment_groups"] = rows  # [name, start_s, stop_s, group, sure, pictures]
    # the tracker followed internal labels; after an exchange a label carries another animal. Each
    # contact is reported by the animals it involved under their final names (as entering it).
    reported = [_as_animals(ev, perm, time_s) for ev in events]

    in_contact = np.zeros((T, n), bool)  # online label in a contact (the whole event, gaps included)
    for ev in events:
        sel = (time_s >= ev.start_s) & (time_s <= ev.stop_s)
        for lab in ev.animals:
            in_contact[sel, lab] = True
    events = reported
    tracks = Tracks.empty(time_s, keypoints=CLASSICAL_KEYPOINTS, individuals=names)
    polygons: list[list[np.ndarray | None]] = [[None] * n for _ in range(T)]
    heap = None
    if cage is not None:
        heap = _heaps(dets, perm, st, n, cage.heap_min, time_s, analysed)
        tracks.signals.update(heap)
    for a in range(n):
        obs: list[_Observation | None] = [None] * T
        touching = np.zeros(T, bool)
        for f in range(T):
            src = perm[f, a]
            d = dets[f][src]
            touching[f] = in_contact[f, src]
            if d is not None:
                obs[f] = _Observation(d.shown or d.shape, d.core_area, d.strength, 1, False)
        shapes = [o.shape if o is not None else None for o in obs]
        flip = _resolve_head_tail(time_s, shapes, body_px)
        conf = _confidence(obs)
        for f, o in enumerate(obs):
            if not analysed[f]:
                continue
            if o is None or (heap is not None and heap["heap_size"][f, a] >= cage.heap_min):
                tracks.state[f, a] = FrameState.NOT_FOUND  # in a heap: where in it is not known
                continue
            s = o.shape.flipped() if flip[f] else o.shape
            tracks.position[f, a, 0] = st.to_full(s.centre)
            tracks.position[f, a, 1] = st.to_full(s.nose)
            tracks.position[f, a, 2] = st.to_full(s.tail_base)
            c = float(conf[f]) * (0.5 if touching[f] else 1.0)
            tracks.frame_confidence[f, a] = c
            tracks.confidence[f, a, 0] = c
            tracks.confidence[f, a, 1:] = c * (0.6 + 0.4 * min(1.0, abs(s.head_evidence)))
            tracks.orientation[f, a] = np.arctan2((s.nose[1] - s.tail_base[1]) / st.sy,
                                                  (s.nose[0] - s.tail_base[0]) / st.sx)
            tracks.length[f, a] = s.length / st.sx
            tracks.width[f, a] = s.width / st.sx
            tracks.area[f, a] = s.area / (st.sx * st.sy)
            tracks.state[f, a] = (FrameState.DOUBTFUL if touching[f] or c < params.doubtful_below
                                  else FrameState.GOOD)
            polygons[f][a] = np.c_[(s.outline[:, 0] + 0.5) / st.sx - 0.5, (s.outline[:, 1] + 0.5) / st.sy - 0.5]
    tracks.outlines = Outlines.from_polygons(polygons)
    tracks.layers["foreign_object"] = _intervals("foreign_object", "auto:size", time_s, foreign, "foreign object")
    tracks.layers["contacts"] = IntervalLayer(
        name="contacts", source="auto:contacts",
        start_s=np.array([e.start_s for e in events]), stop_s=np.array([e.stop_s for e in events]),
        label=["listed" if e.listed else f"decided by {e.decided_by}" for e in events],
        individual=["+".join(names[k] for k in e.animals) for e in events],
    )
    all_found = np.all([tracks.found(a) for a in range(n)], axis=0)
    # the test starts once every animal is in: before every animal has been seen apart once, one animal put in
    # first carries every name (the owner's social video: start at 0.0 s while the hand put in the second mouse)
    if first_apart is not None:
        all_found[:first_apart] = False
    hours = max(float(time_s[-1] - time_s[0]), 1e-9) / 3600.0 if T > 1 else float("nan")
    tracks.attrs.update(
        tracker="classical_multi",
        version=__version__,
        params={**asdict(params), "finder": st.finder_used, "narrow_band": "on" if st.band_narrowed else "off"},
        finder=st.choice,
        band_narrowed=st.band_narrowed,
        working_scale=st.scale,
        splitter=None if splitter is None else splitter.card.get("name", "learned"),
        video=index.about(T),
        px_per_cm=context.px_per_cm,
        polarity=context.polarity,
        animal_length_cm=context.animal_length_cm,
        n_animals=n,
        trial_start_s=_trial_start(time_s, all_found, foreign, params.trial_start_stable_s),
        cancelled=cancelled,
        contacts=[e.to_dict(names) for e in events],
        contacts_listed=int(sum(e.listed for e in events)),
        contacts_per_hour=len(events) / hours,
        listed_per_hour=sum(e.listed for e in events) / hours,
        learned_identity=ident_record,
    )
    if cage is not None:
        in_heap = heap["heap_size"] >= cage.heap_min
        tracks.attrs["frame_step"] = step
        tracks.frame = np.arange(tracks.n_frames, dtype=np.int64) * step  # the video's frame of each row
        tracks.attrs["home_cage"] = {
            "heap_min": cage.heap_min, "partial_start": cage.partial_start, "every": step,
            "scene_changes_s": [float(time_s[c] - time_s[0]) for c in cuts],
            "absorbed": st.absorbed, "share_in_heap": float(in_heap[analysed].mean()) if analysed.any() else None}
    return tracks


def _heaps(dets: list[list[_Detection | None]], perm: np.ndarray, st, n: int, heap_min: int,  # noqa: ANN001
           time_s: np.ndarray, analysed: np.ndarray) -> dict[str, np.ndarray]:
    """By final name and frame: ``group_size``, how many animals share the animal's shape (1 alone, 0 not
    found); ``group_x``, ``group_y``, the middle of that shape (the mean of its parts' centres, full-picture
    pixels); and ``heap_size`` (``heaps.mark_heaps``)."""
    from .heaps import mark_heaps

    T = len(dets)
    size = np.zeros((T, n), np.float32)
    gx = np.full((T, n), np.nan, np.float32)
    gy = np.full((T, n), np.nan, np.float32)
    for f in range(T):
        groups: dict[int, list[int]] = {}
        for lab in range(n):
            d = dets[f][lab]
            if d is not None:
                groups.setdefault(d.region, []).append(lab)
        for labs in groups.values():
            cs = np.array([dets[f][lab].shape.centre for lab in labs], float)
            c = st.to_full(tuple(cs.mean(0)))
            k = max(len(labs), max(dets[f][lab].shared for lab in labs))
            for lab in labs:
                a = int(np.flatnonzero(perm[f] == lab)[0])
                size[f, a], gx[f, a], gy[f, a] = k, c[0], c[1]
    heap, hx, hy = mark_heaps(size, gx, gy, time_s, analysed, st.body_px / st.sx, heap_min)
    return {"group_size": size, "group_x": hx, "group_y": hy, "heap_size": heap}


def _chance_at_least(k: int, m: int, p: float) -> float:
    """The chance of at least k agreements in m comparisons that each agree with probability p."""
    from math import comb

    return float(sum(comb(m, j) * p ** j * (1 - p) ** (m - j) for j in range(k, m + 1))) if m else 1.0


def _gather(crops, last_crop: np.ndarray, found: list[_Detection | None], frame: np.ndarray,  # noqa: ANN001
            st, body_px: float, i: int, t: float) -> None:  # noqa: ANN001
    """Keep a picture of each animal that is alone on this frame, at most CROPS_PER_S a second."""
    from vole.identity import crop_animal

    for a, det in enumerate(found):
        if det is None or det.shared != 1 or t - last_crop[a] < 1.0 / CROPS_PER_S - 1e-6:
            continue
        s = det.shape
        outline = np.c_[(s.outline[:, 0] + 0.5) / st.sx - 0.5, (s.outline[:, 1] + 0.5) / st.sy - 0.5]
        pic = crop_animal(frame, st.to_full(s.centre), s.orientation, body_px / st.sx, outline)
        if pic is not None:
            crops.add(pic, a, i, t)
            last_crop[a] = t


def _learn_identity(crops, events: list[ContactEvent], dets: list[list[_Detection | None]],  # noqa: ANN001
                    time_s: np.ndarray, body_px: float, n: int, progress, track_share: float):  # noqa: ANN001, ANN202
    """Learn what each animal looks like and give each fragment an animal (``vole.identity``)."""
    from vole.identity import assign_identities, build_fragments
    from vole.identity.learn import LearnSettings, learn_embeddings

    record: dict = {"used": False, "pictures": len(crops)}
    if not len(crops):
        record["why"] = "no pictures of the animals apart"
        return None, record
    _, label, frame, t = crops.arrays()
    # each picture was turned by the shape's own head guess; the whole-track decision may differ
    for a in range(n):
        shapes = [d.shape if d is not None else None for d in (dets[f][a] for f in range(len(time_s)))]
        flip = _resolve_head_tail(time_s, shapes, body_px)
        crops.flip((label == a) & flip[frame])
    pics = np.stack(crops.pics)
    contacts = [(e.start_s, e.stop_s, list(e.animals)) for e in events]
    frags = build_fragments(label, t, contacts)
    record["fragments"] = len(frags)
    if len(frags) < n or not frags.coexisting():
        record["why"] = "too few stretches with the animals apart"
        return None, record

    def prog(x: float) -> bool | None:
        return progress(track_share + (1 - track_share) * x) if progress is not None else None

    from vole.identity.learn import card_fault, out_of_memory, pick_device
    from vole.machine import gpu_slot
    from vole.stage import IDENTITY, set_stage

    set_stage(IDENTITY)
    try:
        # one video at a time on the graphics card (all its pictures go there at once: about 1.4 GB for an
        # hour of four mice); the others learn on the processor meanwhile
        with gpu_slot() as gpu_free:
            from vole.identity.learn import gpu_has_room

            room = gpu_free and gpu_has_room()  # a card nearly full (another program on it): the processor
            if gpu_free and not room:
                record["gpu_full"] = True
            device = "auto" if room else "cpu"
            # a deeper network where there is a GPU (real UDMT mice: 98.4% of the person's frames right against
            # 95.1% for the light one), the light one on a processor (0.4-0.6 s a batch instead of several)
            network = "light" if pick_device(device).type == "cpu" else "deep"
            try:
                res = learn_embeddings(pics, frags, n, LearnSettings(network=network, device=device), prog)
            except RuntimeError as exc:
                if pick_device(device).type == "cpu" or not (out_of_memory(exc) or card_fault(exc)):
                    raise
                # the graphics card was full or failed: learn on the processor instead of failing the video
                record["gpu_out_of_memory" if out_of_memory(exc) else "gpu_failed"] = True
                res = learn_embeddings(pics, frags, n, LearnSettings(network="light", device="cpu"), prog)
    except ValueError as exc:
        record["why"] = str(exc)
        return None, record
    ident = assign_identities(res.embeddings, frags, n)
    record["_learned"] = (frags, ident)  # for the record of what was learned, under final names (below)
    record.update(res.record())
    record.update(fragment_silhouette=ident.silhouette, collisions=ident.collisions,
                  connectivity=ident.connectivity)
    if not (np.isfinite(ident.silhouette) and ident.silhouette >= IDENTITY_MIN_SILHOUETTE):
        record["why"] = "the animals do not look different enough"
        return None, record
    # The exam. Training never links one fragment to the next across a contact, so pictures can fall into
    # clear groups that mean nothing (identical animals: each moment's animals pushed apart, at random
    # across moments). The contacts the frame-to-frame match was certain of were not used in training; the
    # learned look must agree with them before it may decide any other contact: on the fragments on either
    # side of each (neighbours, recorded) and, what decides, on fragments joined by chains of them and at
    # least 20 s apart (where sharing a place, a posture or the light cannot explain agreeing).
    from vole.identity.fragments import chain_exam, contact_verdict

    agree = checked = 0
    certain = []
    for ev in events:
        if ev.online_margin >= ONLINE_SURE and ev.backward == "agree":
            certain.append((ev.start_s, ev.stop_s, list(ev.animals)))
            verdict, sure = contact_verdict(frags, ident, ev.start_s, ev.stop_s, list(ev.animals), contacts)
            if verdict is not None:
                checked += 1
                agree += verdict == list(ev.animals)
    far_agree, far = chain_exam(frags, ident, certain, contacts)
    chance = _chance_at_least(far_agree, far, 1.0 / n)
    record.update(exam_contacts=checked, exam_agreed=agree, exam_far=far, exam_far_agreed=far_agree,
                  exam_far_chance=chance)
    if checked < IDENTITY_EXAM_MIN or agree < IDENTITY_EXAM_SHARE * checked:
        record["why"] = (f"what it learned agreed with {agree} of the {checked} contacts the tracking was certain "
                         f"of; at least {IDENTITY_EXAM_MIN} and {IDENTITY_EXAM_SHARE:.0%} are needed")
        return None, record
    # Passing the neighbours lets the look confirm names the tracking kept (a wrong name then needs the tracking
    # and the look to be wrong together); passing the far exam too lets it also exchange names.
    mode = "full"
    if far == 0 or far_agree < IDENTITY_EXAM_SHARE * far or chance >= IDENTITY_EXAM_CHANCE:
        mode = "confirm"
        record["why_not_full"] = (f"it may only confirm names kept: it agreed on {far_agree} of {far} stretches known "
                                  f"to be one animal and at least 20 s apart; {IDENTITY_EXAM_SHARE:.0%} are needed, "
                                  f"and more than luck would give (here {chance:.0%} likely by chance; under "
                                  f"{IDENTITY_EXAM_CHANCE:.0%} needed)")
    record["used"] = True
    record["mode"] = mode
    record["network"] = network
    if IDENTITY_POOL:
        from vole.identity.fragments import contact_links, pool_chains

        unpooled = ident
        ident, pool = pool_chains(res.embeddings, frags, ident, contact_links(frags, certain, contacts), n)
        record["pooled"] = pool
        record["_unpooled"] = (frags, unpooled, contacts, mode)
        record["_learned"] = (frags, ident)
    return (frags, ident, contacts, mode), record


def _as_animals(ev: ContactEvent, perm: np.ndarray, time_s: np.ndarray) -> ContactEvent:
    """A copy of a contact with its labels turned into the animals they carried as it began."""
    from dataclasses import replace

    f = max(int(np.searchsorted(time_s, ev.start_s)) - 1, 0)
    animal_of = {int(lab): a for a, lab in enumerate(perm[f])}
    return replace(ev, animals=[animal_of[lab] for lab in ev.animals],
                   exchange=[animal_of[lab] for lab in ev.exchange],
                   backward_exchange=[animal_of[lab] for lab in ev.backward_exchange],
                   identity_exchange=[animal_of[lab] for lab in ev.identity_exchange])


def _label_map(events: list[ContactEvent], time_s: np.ndarray, n: int) -> np.ndarray:
    """``perm[f, a]``: the online label that carries animal ``a`` on frame ``f``, after applying
    each contact's decision from its end onward. A contact's ``exchange[x]`` is the label that,
    after the contact, carries the animal whose label before it was ``animals[x]``."""
    T = len(time_s)
    perm = np.tile(np.arange(n), (T, 1))
    current = np.arange(n)
    pending = sorted(events, key=lambda e: e.stop_s)
    k = 0
    for f in range(T):
        while k < len(pending) and time_s[f] > pending[k].stop_s:
            ev = pending[k]
            if ev.exchange and ev.exchange != ev.animals:
                step = dict(zip(ev.animals, ev.exchange, strict=True))
                current = np.array([step.get(int(lab), int(lab)) for lab in current])
            k += 1
        perm[f] = current
    return perm


def _not_faint(regions: list) -> list:
    """The regions not much fainter than the strongest in the frame: a faint patch (a shadow on the wall) is not an
    animal (``FAINT_REGION_SHARE``)."""
    if not regions:
        return regions
    strongest = max(c.strength for c in regions)
    return [c for c in regions if c.strength >= FAINT_REGION_SHARE * strongest]


LEARNED_PART_MIN = 0.3  # a learned part smaller than this share of one animal's core: the classical split instead


def _learned_parts(c: Candidate, kr: int, splitter, image: np.ndarray | None,  # noqa: ANN001
                   body_px: float, unit: float) -> list[tuple[np.ndarray, np.ndarray]] | None:
    """The region split among ``kr`` animals by the learned splitter, as ``_split`` gives it (core, loose per
    part), or None when there is no splitter or it does not see ``kr`` animals of a plausible size."""
    if splitter is None or image is None:
        return None
    h, w = c.loose.shape
    mask = np.zeros(image.shape[:2], bool)
    mask[c.y0:c.y0 + h, c.x0:c.x0 + w] = c.loose
    llab = splitter.split(image, mask, (c.x0, c.y0, w, h), kr, body_px)
    if llab is None:
        return None
    ly, lx = np.nonzero(c.loose)  # same order as np.nonzero(mask) within the crop
    full = np.full(c.loose.shape, -1, int)
    full[ly, lx] = llab
    ys, xs = np.nonzero(c.core)
    lab = full[ys, xs]
    if np.any(lab < 0) or min(np.sum(lab == j) for j in range(kr)) < LEARNED_PART_MIN * unit:
        return None
    return _parts(c, ys, xs, lab, ly, lx, llab, kr)


def _assign(regions: list[Candidate], preds: list[np.ndarray | None], unit: float, n: int,
            body_px: float, max_speed_px: float, motions: list[_Motion], t: float,
            light: bool = False, splitter=None, image: np.ndarray | None = None,  # noqa: ANN001
            partial_start: bool = False) -> list[_Detection | None] | None:
    """Give the regions (split where they hold several animals) to the animals. ``light``: positions only
    (the middle of each part's strong pixels), no body shape: for the backward pass. ``splitter`` and
    ``image`` (the working picture): the learned splitter divides shapes holding several animals."""
    reach = 1.5 * body_px
    k = _counts(regions, unit, n, preds, reach)
    # cand, core, loose, region, shared, the learned part shown for it (core, loose) or None
    parts: list[tuple[Candidate, np.ndarray, np.ndarray, int, int, tuple | None]] = []
    for r, (c, kr) in enumerate(zip(regions, k, strict=True)):
        if kr == 1:
            parts.append((c, c.core, c.loose, r, 1, None))
            continue
        # seeds: the predicted positions nearest this region, else spread along its long axis
        known = [(a, p) for a, p in enumerate(preds) if p is not None]
        known.sort(key=lambda ap: np.hypot(ap[1][0] - c.centroid[0], ap[1][1] - c.centroid[1]))
        chosen = [(a, p) for a, p in known[:kr]
                  if np.hypot(p[0] - c.centroid[0], p[1] - c.centroid[1]) <= reach + body_px]
        seeds = [p for _, p in chosen]
        bodies = [motions[a].body_at(p) for a, p in chosen] if len(chosen) == kr else None
        if len(seeds) < kr:
            ys, xs = np.nonzero(c.core)
            pts = np.c_[xs + c.x0, ys + c.y0].astype(np.float64)
            mean = pts.mean(0)
            u = np.linalg.svd(pts - mean, full_matrices=False)[2][0]
            proj = (pts - mean) @ u
            extra = [mean + u * q for q in np.quantile(proj, np.linspace(0.2, 0.8, kr))]
            seeds = (seeds + [e for e in extra if all(np.hypot(*(e - s)) > 0.3 * body_px for s in seeds)])[:kr]
            while len(seeds) < kr:
                seeds.append(mean + u * (len(seeds) - kr / 2))
        classical = []
        for core, loose in _split(c, np.array(seeds), bodies=bodies):
            core = _largest_piece(core)
            if core.sum() >= 4:
                classical.append((core, loose))
        learned = None if light else _learned_parts(c, kr, splitter, image, body_px, unit)
        if learned is not None and classical:
            # each classical part is shown as the learned part it overlaps most (best overall match)
            ov = np.array([[float(np.sum(cc & lc)) for lc, _ in learned] for cc, _ in classical])
            rows, cols = linear_sum_assignment(-ov)
            match = {int(a): int(b) for a, b in zip(rows, cols, strict=True) if ov[a, b] > 0}
        for j, (core, loose) in enumerate(classical):
            lp = learned[match[j]] if learned is not None and classical and j in match else None
            parts.append((c, core, loose, r, kr, lp))
    detections: list[_Detection] = []
    for c, core, loose, r, shared, lp in parts:
        if light:
            ys, xs = np.nonzero(core)
            if not len(xs):
                continue
            detections.append(_Detection(_Centre((float(xs.mean()) + c.x0, float(ys.mean()) + c.y0)),  # type: ignore[arg-type]
                                         float(core.sum()), c.strength, r, shared, _body_points(core, c),
                                         None if c.signed is None else c.tone(core)))
            continue
        shape = analyse_shape(core, loose, offset=(c.x0, c.y0), difference=c.difference, boundary=c.boundary)
        if shape is None:
            continue
        strength = float(np.median(c.difference[core])) if core.any() else c.strength
        shown = None
        if lp is not None:
            lcore = _largest_piece(lp[0])
            if lcore.sum() >= 4:
                shown = analyse_shape(lcore, lp[1], offset=(c.x0, c.y0), difference=c.difference,
                                      boundary=c.boundary)
        detections.append(_Detection(shape, float(core.sum()), strength, r, shared, _body_points(core, c),
                                     None if c.signed is None else c.tone(core), shown))
    if not detections:
        return None
    out: list[_Detection | None] = [None] * n
    if all(p is None for p in preds):
        if len(detections) < n and not partial_start:
            return None
        # start: the n most animal-like, named left to right, then top to bottom (in a home cage, possibly fewer
        # than n: the others are not seen yet)
        best = sorted(detections, key=lambda d: -d.core_area * d.strength)[:n]
        best.sort(key=lambda d: (d.shape.centre[0], d.shape.centre[1]))
        return list(best) + [None] * (n - len(best))
    big = 1e6
    cost = np.full((n, len(detections)), big)
    for a, p in enumerate(preds):
        last = motions[a].last()
        for j, d in enumerate(detections):
            if p is not None:
                gate = max(1.5 * body_px, max_speed_px * max(t - last[0], 1e-3)) if last else np.inf
                dist = float(np.hypot(d.shape.centre[0] - p[0], d.shape.centre[1] - p[1]))
                if dist <= gate:
                    cost[a, j] = dist
            else:
                cost[a, j] = 0.5 * big  # a lost animal takes whatever is left over
    rows, cols = linear_sum_assignment(cost)
    for a, j in zip(rows, cols, strict=True):
        if cost[a, j] < big:
            out[a] = detections[j]
    return out


def _mark_contacts(i: int, found: list[_Detection | None], preds: list[np.ndarray | None],
                   contact: np.ndarray, kind: np.ndarray, margin: np.ndarray, body_px: float) -> None:
    n = len(found)

    def mark(a: int, b: int, k: int) -> None:
        contact[i, a, b] = contact[i, b, a] = True
        kind[i, a, b] = kind[i, b, a] = max(kind[i, a, b], k)

    for a, b in itertools.combinations(range(n), 2):
        da, db = found[a], found[b]
        if da is not None and db is not None:
            pa, pb = preds[a], preds[b]
            if pa is not None and pb is not None:
                ca, cb = np.array(da.shape.centre), np.array(db.shape.centre)
                keep = np.hypot(*(ca - pa)) + np.hypot(*(cb - pb))
                swap = np.hypot(*(cb - pa)) + np.hypot(*(ca - pb))
                margin[i, a, b] = margin[i, b, a] = (swap - keep) / body_px
                if swap - keep < CLOSE_PASS_MARGIN * body_px:
                    mark(a, b, 1)
            if da.region == db.region and da.shared > 1:
                mark(a, b, 3)
        else:
            # one vanished: beside the other (its prediction within reach of the other's region)
            gone, there = (a, b) if da is None else (b, a)
            if found[there] is None or preds[gone] is None:
                continue
            p = preds[gone]
            c = found[there].shape.centre
            if np.hypot(c[0] - p[0], c[1] - p[1]) <= 1.2 * body_px:
                mark(gone, there, 2)
                margin[i, gone, there] = margin[i, there, gone] = 0.0


def _mark_lost(dets: list[list[_Detection | None]], analysed: np.ndarray, time_s: np.ndarray,
               contact: np.ndarray, kind: np.ndarray, margin: np.ndarray) -> None:
    """Two or more animals out of sight at the same time (a frame thrown away as a hand, all of them
    huddled out of view): when they are found again, nothing says which is which. Mark those stretches
    as contacts ("lost"), from the first of them lost to the last found again, so they are judged and
    listed like any other contact. (Session 17: on a real video of three mice, whole frames taken for
    a hand left 16 name changes unlisted.)"""
    T, n = len(dets), len(dets[0]) if dets else 0
    found = np.array([[d is not None for d in row] for row in dets], bool).reshape(T, n)
    all_seen = np.flatnonzero(found.all(1))
    if not len(all_seen):
        return
    gaps: list[list[tuple[int, int]]] = []
    for a in range(n):
        g = []
        f = all_seen[0]
        while f < T:
            if analysed[f] and not found[f, a]:
                s = f
                while f < T and not found[f, a]:
                    f += 1
                if f < T:  # found again at f
                    g.append((s, f))
            f += 1
        gaps.append(g)
    for a, b in itertools.combinations(range(n), 2):
        for sa, ea in gaps[a]:
            for sb, eb in gaps[b]:
                if time_s[sa] <= time_s[eb] + CONTACT_GAP_S and time_s[sb] <= time_s[ea] + CONTACT_GAP_S:
                    sel = slice(min(sa, sb), max(ea, eb) + 1)
                    contact[sel, a, b] = contact[sel, b, a] = True
                    kind[sel, a, b] = np.maximum(kind[sel, a, b], 4)
                    kind[sel, b, a] = kind[sel, a, b]
                    margin[sel, a, b] = margin[sel, b, a] = 0.0


def _mark_reappear(dets: list[list[_Detection | None]], analysed: np.ndarray, contact: np.ndarray, kind: np.ndarray,
                   margin: np.ndarray, body_px: float) -> None:
    """An animal found again where another just was, or a position that leaps next to another animal, may
    have taken that animal's name (the other then leaps to wherever is left). Mark such moments as
    contacts ("hidden"): from when the animal was lost to the frame it is found again, or the frame of the
    leap and the one before. (Session 17: a mouse lost alone for 0.3 s, far from the others, came back on
    the mouse another name had been following; nothing was listed.)"""
    T = len(dets)
    n = len(dets[0]) if T else 0

    def pos(f: int, a: int) -> np.ndarray | None:
        d = dets[f][a]
        return None if d is None else np.asarray(d.shape.centre, float)

    for a in range(n):
        last_f, last_p = None, None
        for f in range(T):
            if not analysed[f]:
                continue
            p = pos(f, a)
            if p is None:
                continue
            if last_f is not None:
                lost = f - last_f > 1
                leap = float(np.hypot(*(p - last_p))) > LEAP_LENGTHS * body_px
                if lost or leap:
                    for b in range(n):
                        if b == a:
                            continue
                        qb, pb = pos(f - 1, b), pos(f, b)
                        took = qb is not None and float(np.hypot(*(p - qb))) < NEAR_LENGTHS * body_px
                        moved = (qb is not None and pb is not None
                                 and float(np.hypot(*(pb - qb))) > LEAP_LENGTHS * body_px)
                        if took or moved:
                            sel = slice(last_f, f + 1)
                            contact[sel, a, b] = contact[sel, b, a] = True
                            kind[sel, a, b] = np.maximum(kind[sel, a, b], 2)
                            kind[sel, b, a] = kind[sel, a, b]
                            margin[sel, a, b] = margin[sel, b, a] = 0.0
            last_f, last_p = f, p


def _backward(ev: ContactEvent, stored: list, units: np.ndarray, dets: list[list[_Detection | None]],
              time_s: np.ndarray, n: int, body_px: float, max_speed_px: float, lost_reset_s: float
              ) -> tuple[str, list[int]]:
    """Follow a contact's animals backwards in time, from the forward pass's positions just after it to just
    before it, with the same splitting and matching (time reversed), and compare the names reached with the
    forward pass's names there. A mistake of the forward pass at a contact is usually made where the animals
    come apart; followed backwards they come apart where the forward pass saw them meet, so the two passes'
    mistakes rarely coincide."""
    who = ev.animals
    after = np.flatnonzero((time_s > ev.stop_s) & (time_s <= ev.stop_s + BACKWARD_SEED_S))
    before = np.flatnonzero((time_s < ev.start_s) & (time_s >= ev.start_s - BACKWARD_SEED_S))
    if not len(after) or not len(before):
        return "", []
    motions = [_Motion() for _ in range(n)]
    for f in after[::-1]:  # seed with the positions after the contact, in reversed time
        for a in range(n):
            d = dets[f][a]
            if d is not None:
                motions[a].add(-float(time_s[f]), d.shape.centre)
                if BODY_SPLIT:
                    motions[a].set_body(d)
    if any(motions[a].last() is None for a in who):
        return "", []
    inside = np.flatnonzero((time_s <= ev.stop_s) & (time_s >= ev.start_s - BACKWARD_SEED_S))[::-1]
    reached: dict[int, tuple[float, float]] = {}
    for f in inside:
        regions = stored[f]
        if not regions:
            continue
        t = -float(time_s[f])
        preds = [m.predict(t, lost_reset_s) for m in motions]
        found = _assign([r.candidate() for r in regions], preds, float(units[f]), n, body_px, max_speed_px,
                        motions, t, light=True)
        if found is None:
            continue
        for a, d in enumerate(found):
            if d is not None:
                motions[a].add(t, d.shape.centre)
                if BODY_SPLIT:
                    motions[a].set_body(d)
                if f in before:
                    reached.setdefault(a, d.shape.centre)  # nearest the contact first
        if f <= before[0] and all(a in reached for a in who):
            break
    first = before[-1]  # the forward pass's names just before the contact
    if any(a not in reached for a in who) or any(dets[first][a] is None for a in who):
        return "", []
    cost = np.array([[np.hypot(*(np.array(reached[a]) - np.array(dets[first][b].shape.centre))) for b in who]
                     for a in who])
    rows, cols = linear_sum_assignment(cost)
    if cost[rows, cols].max() > 0.5 * body_px:
        return "", []
    # the animal named who[c] before the contact is, by the backward pass, the one named who[r] after it
    exchange = [0] * len(who)
    for r, c in zip(rows, cols, strict=True):
        exchange[c] = who[r]
    return ("agree" if exchange == list(who) else "disagree"), exchange


def _backward_word(ev: ContactEvent) -> None:
    """The backward pass's say on a contact the look did not decide. Only names both directions agree on
    are left off the list (every contact left off on the drawn videos had them agree). Where they
    disagree, the backward pass's names are taken and the contact listed: on the drawn videos the forward
    pass was the wrong one 6 times in 8, on the tuning and on the test videos alike."""
    if ev.backward == "disagree":
        ev.exchange = list(ev.backward_exchange)
        ev.decided_by = ""
    elif ev.backward != "agree":
        ev.decided_by = ""
    ev.listed = not ev.decided_by


def _contact_events(time_s: np.ndarray, contact: np.ndarray, kind: np.ndarray, margin: np.ndarray,
                    n: int) -> list[ContactEvent]:
    """Join contact frames into events: per pair, frames closer than CONTACT_GAP_S belong together;
    pair events that overlap in time and share an animal become one event."""
    pair_events: list[tuple[float, float, set[int], int]] = []
    for a, b in itertools.combinations(range(n), 2):
        idx = np.flatnonzero(contact[:, a, b])
        if not len(idx):
            continue
        start = prev = idx[0]
        strongest = int(kind[start, a, b])
        for f in idx[1:]:
            if time_s[f] - time_s[prev] > CONTACT_GAP_S:
                pair_events.append((float(time_s[start]), float(time_s[prev]), {a, b}, strongest))
                start, strongest = f, 0
            strongest = max(strongest, int(kind[f, a, b]))
            prev = f
        pair_events.append((float(time_s[start]), float(time_s[prev]), {a, b}, strongest))
    pair_events.sort(key=lambda e: e[0])
    merged: list[list] = []
    for s, e, who, k in pair_events:
        for m in merged:
            if s <= m[1] + CONTACT_GAP_S and e >= m[0] - CONTACT_GAP_S and m[2] & who:
                m[0], m[1] = min(m[0], s), max(m[1], e)
                m[2] |= who
                m[3] = max(m[3], k)
                break
        else:
            merged.append([s, e, set(who), k])
    names = {1: "close", 2: "hidden", 3: "merged", 4: "lost"}
    out = []
    for s, e, w, k in sorted(merged, key=lambda m: m[0]):
        sel = (time_s >= s) & (time_s <= e)
        who = sorted(w)
        m = min(float(np.min(margin[sel][:, a, b])) for a, b in itertools.combinations(who, 2))
        out.append(ContactEvent(start_s=s, stop_s=e, animals=who, kind=names.get(k, "close"),
                                online_margin=m if np.isfinite(m) else 0.0))
    return out


def _side(dets: list[list[_Detection | None]], time_s: np.ndarray, a: int, t0: float, t1: float,
          clean: np.ndarray) -> tuple[np.ndarray | None, np.ndarray, float | None, float | None]:
    """Where animal (online label) ``a`` was at the edge of a contact, its velocity and heading
    there: from the detections between t0 and t1 (in either order of time: the first is the edge).
    Returns (position, velocity per second, heading, time)."""
    lo, hi = (t0, t1) if t0 < t1 else (t1, t0)
    sel = np.flatnonzero((time_s >= lo) & (time_s <= hi))
    pts = [(float(time_s[f]), np.array(dets[f][a].shape.centre), dets[f][a].shape) for f in sel
           if dets[f][a] is not None and clean[f, a]]
    if not pts:
        return None, np.zeros(2), None, None
    edge = pts[-1] if t0 > t1 else pts[0]  # the frame nearest the contact
    far = pts[0] if t0 > t1 else pts[-1]
    dt = edge[0] - far[0]
    v = (edge[1] - far[1]) / dt if abs(dt) > 1e-6 else np.zeros(2)
    return edge[1], v, edge[2].orientation, edge[0]


def _signature(dets: list[list[_Detection | None]], a: int, frames: np.ndarray, clean: np.ndarray
               ) -> np.ndarray | None:
    """How animal (online label) ``a`` looks on the given frames, where it was alone: median
    contrast and median size (log). None with too few frames."""
    vals = [(dets[f][a].look, np.log(dets[f][a].core_area)) for f in frames
            if dets[f][a] is not None and clean[f, a]]
    if len(vals) < 10:
        return None
    return np.median(np.array(vals), axis=0)


def _decide(events: list[ContactEvent], dets: list[list[_Detection | None]], time_s: np.ndarray,
            body_px: float, n: int, ident=None) -> list[ContactEvent]:  # noqa: ANN001
    """Choose, for each contact, which online label continues as which animal, and whether to list
    it. Changes the events in place; returns them in order of time.

    Works on the online labels: the decision says whether the labels leaving the contact must be
    exchanged. Appearance is compared label by label across the contact (a label keeps one animal
    between contacts, whatever happens at the contacts), so decisions do not depend on each other.
    """
    T = len(time_s)
    clean = np.ones((T, n), bool)  # label a alone (not in any contact) on frame f
    for ev in events:
        sel = (time_s >= ev.start_s) & (time_s <= ev.stop_s)
        for a in ev.animals:
            clean[sel, a] = False
    # appearance of each label over the whole video where alone: how far apart the animals look
    spread = []
    whole = []
    for a in range(n):
        vals = np.array([(d.look, np.log(d.core_area)) for f, d in ((f, dets[f][a]) for f in range(T))
                         if d is not None and clean[f, a]])
        if len(vals) >= 10:
            med = np.median(vals, axis=0)
            spread.append(1.4826 * np.median(np.abs(vals - med), axis=0))
            whole.append(med)
    scale = np.maximum(np.median(np.array(spread), axis=0), [1.0, 0.05]) if spread else np.array([1.0, 0.05])

    starts = np.array([e.start_s for e in events])
    stops = np.array([e.stop_s for e in events])
    for k, ev in enumerate(events):
        who = ev.animals
        # neighbouring stretch on each side, up to the previous / next contact involving any of them
        prev_stop = max([stops[j] for j in range(len(events)) if j != k and stops[j] < ev.start_s
                         and set(events[j].animals) & set(who)] + [-np.inf])
        next_start = min([starts[j] for j in range(len(events)) if j != k and starts[j] > ev.stop_s
                          and set(events[j].animals) & set(who)] + [np.inf])
        before = np.flatnonzero((time_s > prev_stop) & (time_s < ev.start_s))
        after = np.flatnonzero((time_s > ev.stop_s) & (time_s < next_start))
        perms = list(itertools.permutations(range(len(who))))

        # --- appearance
        sig_b = [_signature(dets, a, before, clean) for a in who]
        sig_a = [_signature(dets, a, after, clean) for a in who]
        app_cost = None
        if all(s is not None for s in sig_b + sig_a):
            app_cost = [sum(float(np.abs((sig_b[x] - sig_a[p[x]]) / scale).sum()) for x in range(len(who)))
                        for p in perms]
        # how different the animals look from each other (before the contact)
        distinct = 0.0
        if all(s is not None for s in sig_b):
            distinct = min(float(np.abs((sig_b[x] - sig_b[y]) / scale).sum())
                           for x, y in itertools.combinations(range(len(who)), 2))

        # --- motion carried across the contact
        mot_cost = None
        ins = [_side(dets, time_s, a, ev.start_s - 1e-9, ev.start_s - VELOCITY_WINDOW_S, clean) for a in who]
        outs = [_side(dets, time_s, a, ev.stop_s + 1e-9, ev.stop_s + VELOCITY_WINDOW_S, clean) for a in who]
        if all(s[0] is not None for s in ins + outs):
            mot_cost = []
            for p in perms:
                c = 0.0
                for x in range(len(who)):
                    pin, vin, hin, tin = ins[x]
                    pout, vout, hout, tout = outs[p[x]]
                    gap = max(tout - tin, 1e-3)
                    carry = min(gap / 2, MAX_CARRY_S)
                    a_end = pin + vin * carry
                    b_end = pout - vout * carry
                    c += float(np.hypot(*(a_end - b_end))) / body_px
                    if gap < MAX_CARRY_S and hin is not None and hout is not None:
                        # heading kept across a short contact; ends unknown, so compare as axes
                        c += 0.5 * (1 - abs(np.cos(hin - hout)))
                mot_cost.append(c)

        identity = perms.index(tuple(range(len(who))))
        duration = ev.stop_s - ev.start_s
        conflict = False
        if ident is not None:
            from vole.identity.fragments import contact_verdict

            frags, res, contacts, mode = ident
            verdict, sure, fmargin = contact_verdict(frags, res, ev.start_s, ev.stop_s, list(who), contacts, margin=True)
            if verdict is not None:
                ev.identity_exchange, ev.identity_sure = verdict, sure
                clear = sure >= IDENTITY_SURE and fmargin >= IDENTITY_MARGIN
                # confirming needs a pair: in a heap of three or more the stretches either side share the most (real
                # UDMT mice: the one confirmation that kept wrong names was a three-mouse heap of 1.9 s)
                keeps = verdict == list(who) and ev.backward != "disagree" and len(who) == 2
                if clear and (mode == "full" or keeps):
                    ev.exchange = list(verdict)
                    ev.decided_by, ev.margin, ev.listed = "identity", sure, False
                    continue
                # the learned look leans towards an exchange: nothing else may confirm the names kept
                conflict = verdict != list(who) and sure >= 0.5
        if app_cost is not None:
            ev.appearance_margin = float(min(c for j, c in enumerate(app_cost) if j != identity) - app_cost[identity])
            # the look says the names were exchanged, even if the animals do not differ clearly enough for
            # appearance to decide: nothing else may then confirm the names kept
            conflict = conflict or ev.appearance_margin <= -APPEARANCE_CONFLICT
        if app_cost is not None and distinct >= APPEARANCE_CLEAR:
            best = int(np.argmin(app_cost))
            second = min(c for j, c in enumerate(app_cost) if j != best)
            ev.exchange = [who[q] for q in perms[best]]
            ev.decided_by, ev.margin = "appearance", float(second - app_cost[best])
            ev.listed = ev.margin < APPEARANCE_SURE
        elif mot_cost is not None:
            best = int(np.argmin(mot_cost))
            second = min(c for j, c in enumerate(mot_cost) if j != best)
            ev.margin = float(second - mot_cost[best])
            # The frame-to-frame match inside the contact is the better witness: on the drawn 'tune'
            # videos, the exchanges that motion across the contact proposed were wrong 5 times in 6. So
            # motion never exchanges names; it can only confirm the names kept.
            ev.exchange = list(who)
            confirmed = best == identity and ev.margin >= DECIDED_MARGIN and duration <= LONG_CONTACT_S
            ev.decided_by = "motion" if confirmed else ("tracking" if ev.online_margin >= ONLINE_SURE else "")
            if conflict:
                ev.decided_by = ""
            _backward_word(ev)
        else:
            ev.exchange = list(who)
            ev.decided_by = "tracking" if ev.online_margin >= ONLINE_SURE and not conflict else ""
            _backward_word(ev)
    return sorted(events, key=lambda e: e.start_s)
