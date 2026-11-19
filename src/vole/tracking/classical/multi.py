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
from .segment import Candidate, scan_frame
from .shape import BodyShape, analyse_shape
from .tracker import (
    OWN_SIZE_MIN_FRAMES,
    OWN_SIZE_WINDOW,
    ClassicalParams,
    _confidence,
    _foreign,
    _intervals,
    _Observation,
    _prepare,
    _resolve_head_tail,
    _trial_start,
)

MAX_ANIMALS = 4
MIN_PIECE = 0.25  # a separate strong piece this share of an animal's size counts as an animal of its own
CONTACT_GAP_S = 0.3  # contact frames this close in time belong to one contact
CLOSE_PASS_MARGIN = 0.35  # body lengths: a match that the other way round would cost less than this more
VELOCITY_WINDOW_S = 0.25  # direction of travel just before and after a contact, from this long
MAX_CARRY_S = 1.0  # entry and exit motion is carried across at most this long (mice stop and turn)
APPEARANCE_CLEAR = 4.0  # animals differ in look by this many within-animal spreads: appearance decides
DECIDED_MARGIN = 0.6  # body lengths of evidence by which the kept names must beat any exchange
APPEARANCE_CONFLICT = 1.0  # spreads: the look favours an exchange by this much: the contact is listed
LONG_CONTACT_S = 2.0  # longer contacts are always listed unless appearance decides
# The frame-to-frame match inside a contact never came closer than this (body lengths) to giving the
# animals the other way round: the names are taken as kept. Set on the drawn 'tune' videos (144 contacts
# of look-alike mice: none kept wrongly at 0.85 or more), checked on the 'test' videos.
ONLINE_SURE = 0.9


@dataclass
class ContactEvent:
    """A stretch of time during which some animals' names could have been exchanged."""

    start_s: float
    stop_s: float
    animals: list[int]  # indices of the animals involved, sorted
    kind: str  # "merged" (shared one region), "hidden" (one vanished beside another), "close" (passed close)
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

    def to_dict(self, names: list[str]) -> dict:
        d = asdict(self)
        d["animal_names"] = [names[i] for i in self.animals]
        return d


@dataclass
class _Detection:
    shape: BodyShape
    core_area: float
    strength: float
    region: int  # index of the region (candidate) it came from
    shared: int  # how many animals that region was split among (1 = alone)


def _split(cand: Candidate, seeds: np.ndarray, iterations: int = 6) -> list[tuple[np.ndarray, np.ndarray]]:
    """Split a region among ``len(seeds)`` animals: each pixel of the core goes to the nearest
    part centre, the centres move to their pixels' mean, a few times over. The loose pixels follow
    their nearest core part. Returns ``(core, loose)`` crops per part, in the order of ``seeds``
    (crop coordinates; seeds are in full-frame working pixels)."""
    ys, xs = np.nonzero(cand.core)
    pts = np.c_[xs + cand.x0, ys + cand.y0].astype(np.float64)
    centres = np.asarray(seeds, np.float64).copy()
    k = len(centres)
    for _ in range(iterations):
        d = ((pts[:, None, :] - centres[None]) ** 2).sum(-1)
        lab = d.argmin(1)
        for j in range(k):
            if np.any(lab == j):
                centres[j] = pts[lab == j].mean(0)
    d = ((pts[:, None, :] - centres[None]) ** 2).sum(-1)
    lab = d.argmin(1)
    ly, lx = np.nonzero(cand.loose)
    lpts = np.c_[lx + cand.x0, ly + cand.y0].astype(np.float64)
    llab = ((lpts[:, None, :] - centres[None]) ** 2).sum(-1).argmin(1)
    out = []
    for j in range(k):
        core = np.zeros_like(cand.core)
        core[ys[lab == j], xs[lab == j]] = True
        loose = np.zeros_like(cand.loose)
        loose[ly[llab == j], lx[llab == j]] = True
        out.append((core, loose | core))
    return out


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
) -> Tracks:
    """Track ``context.n_animals`` animals (2 to 4) sharing one arena."""
    params = params or ClassicalParams()
    n = int(context.n_animals)
    if not 2 <= n <= MAX_ANIMALS:
        raise ValueError(f"this tracker follows 2 to {MAX_ANIMALS} animals in one arena")
    names = list(names) if names else [f"animal_{i + 1}" for i in range(n)]
    if len(names) != n or len(set(names)) != n:
        raise ValueError("give one distinct name per animal")
    from vole.tracking import limit_opencv_threads

    limit_opencv_threads()
    with VideoReader(video_path) as reader:
        index = reader.index
        st = _prepare(reader, context, params)
        body_px, expected_area = st.body_px, st.expected_area
        max_speed_px = params.max_speed_cm_s / context.animal_length_cm * body_px
        # a group of touching animals may be up to n animals big; a hand is judged against that
        group_params = ClassicalParams(**{**asdict(params), "segment": params.segment})
        group_params.max_area_ratio = params.max_area_ratio + (n - 1) * 1.3

        T = index.n_frames
        time_s = index.time_s
        dets: list[list[_Detection | None]] = [[None] * n for _ in range(T)]
        contact = np.zeros((T, n, n), bool)  # animals i and j could be confused on this frame
        kind = np.zeros((T, n, n), np.int8)  # 1 close, 2 hidden, 3 merged (the strongest wins)
        # how much worse (body lengths) the frame's match would have been with the two exchanged
        margin = np.full((T, n, n), np.inf, np.float32)
        analysed = np.zeros(T, bool)
        foreign = np.zeros(T, bool)
        motions = [_Motion() for _ in range(n)]
        own_cores: list[float] = []
        own_area: float | None = None
        cancelled = False
        initialised = False

        for i, frame in reader.frames():
            analysed[i] = True
            t = float(time_s[i])
            small = cv2.resize(frame, st.size, interpolation=cv2.INTER_AREA)
            scan = scan_frame(small, st.background, st.seg, st.search, pieces=True,
                              min_piece=MIN_PIECE * expected_area)
            unit = own_area or expected_area
            if _foreign(scan, expected_area, group_params, own_area):
                foreign[i] = True
            else:
                lo = params.min_area_ratio * expected_area
                hi = group_params.max_area_ratio * max(expected_area, own_area or 0.0)
                regions = [c for c in scan.candidates if lo <= c.core_area <= hi]
                if regions:
                    preds = [m.predict(t, params.lost_reset_s) for m in motions]
                    if not initialised and len(regions) < n:
                        preds = [None] * n  # wait until every animal is seen apart once
                    found = _assign(regions, preds, unit, n, body_px, max_speed_px, motions, t)
                    if found is not None:
                        initialised = True
                        for a, det in enumerate(found):
                            dets[i][a] = det
                        _mark_contacts(i, found, preds, contact, kind, margin, body_px)
                        alone = [d for d in found if d is not None and d.shared == 1]
                        if len(alone) == n:
                            own_cores.extend(d.core_area for d in alone)
                            if len(own_cores) >= OWN_SIZE_MIN_FRAMES and (i % 50 == 0 or own_area is None):
                                own_area = float(np.median(own_cores[-OWN_SIZE_WINDOW:]))
                        for a, det in enumerate(found):
                            if det is not None:
                                motions[a].add(t, det.shape.centre)
            if progress is not None and i % 200 == 0 and progress(i / T) is False:
                cancelled = True
                break

    events = _contact_events(time_s, contact, kind, margin, n)
    events = _decide(events, dets, time_s, body_px, n)
    perm = _label_map(events, time_s, n)

    in_contact = np.zeros((T, n), bool)  # online label in a contact (the whole event, gaps included)
    for ev in events:
        sel = (time_s >= ev.start_s) & (time_s <= ev.stop_s)
        for lab in ev.animals:
            in_contact[sel, lab] = True
    tracks = Tracks.empty(time_s, keypoints=CLASSICAL_KEYPOINTS, individuals=names)
    polygons: list[list[np.ndarray | None]] = [[None] * n for _ in range(T)]
    for a in range(n):
        obs: list[_Observation | None] = [None] * T
        touching = np.zeros(T, bool)
        for f in range(T):
            src = perm[f, a]
            d = dets[f][src]
            touching[f] = in_contact[f, src]
            if d is not None:
                obs[f] = _Observation(d.shape, d.core_area, d.strength, 1, False)
        shapes = [o.shape if o is not None else None for o in obs]
        flip = _resolve_head_tail(time_s, shapes, body_px)
        conf = _confidence(obs)
        for f, o in enumerate(obs):
            if not analysed[f]:
                continue
            if o is None:
                tracks.state[f, a] = FrameState.NOT_FOUND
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
    hours = max(float(time_s[-1] - time_s[0]), 1e-9) / 3600.0 if T > 1 else float("nan")
    tracks.attrs.update(
        tracker="classical_multi",
        version=__version__,
        params=asdict(params),
        working_scale=st.scale,
        video={"fingerprint": index.fingerprint, "width": index.width, "height": index.height, "n_frames": T},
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
    )
    return tracks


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


def _assign(regions: list[Candidate], preds: list[np.ndarray | None], unit: float, n: int,
            body_px: float, max_speed_px: float, motions: list[_Motion], t: float,
            ) -> list[_Detection | None] | None:
    """Give the regions (split where they hold several animals) to the animals."""
    reach = 1.5 * body_px
    k = _counts(regions, unit, n, preds, reach)
    parts: list[tuple[Candidate, np.ndarray, np.ndarray, int, int]] = []  # cand, core, loose, region, shared
    for r, (c, kr) in enumerate(zip(regions, k, strict=True)):
        if kr == 1:
            parts.append((c, c.core, c.loose, r, 1))
            continue
        # seeds: the predicted positions nearest this region, else spread along its long axis
        known = [p for p in preds if p is not None]
        known.sort(key=lambda p: np.hypot(p[0] - c.centroid[0], p[1] - c.centroid[1]))
        seeds = [p for p in known[:kr]
                 if np.hypot(p[0] - c.centroid[0], p[1] - c.centroid[1]) <= reach + body_px]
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
        for core, loose in _split(c, np.array(seeds)):
            core = _largest_piece(core)
            if core.sum() >= 4:
                parts.append((c, core, loose, r, kr))
    detections: list[_Detection] = []
    for c, core, loose, r, shared in parts:
        shape = analyse_shape(core, loose, offset=(c.x0, c.y0), difference=c.difference, boundary=c.boundary)
        if shape is None:
            continue
        strength = float(np.median(c.difference[core])) if core.any() else c.strength
        detections.append(_Detection(shape, float(core.sum()), strength, r, shared))
    if not detections:
        return None
    out: list[_Detection | None] = [None] * n
    if all(p is None for p in preds):
        if len(detections) < n:
            return None
        # start: the n most animal-like, named left to right, then top to bottom
        best = sorted(detections, key=lambda d: -d.core_area * d.strength)[:n]
        best.sort(key=lambda d: (d.shape.centre[0], d.shape.centre[1]))
        return list(best)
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
    names = {1: "close", 2: "hidden", 3: "merged"}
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
    vals = [(dets[f][a].strength, np.log(dets[f][a].core_area)) for f in frames
            if dets[f][a] is not None and clean[f, a]]
    if len(vals) < 10:
        return None
    return np.median(np.array(vals), axis=0)


def _decide(events: list[ContactEvent], dets: list[list[_Detection | None]], time_s: np.ndarray,
            body_px: float, n: int) -> list[ContactEvent]:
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
        vals = np.array([(d.strength, np.log(d.core_area)) for f, d in ((f, dets[f][a]) for f in range(T))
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
        if app_cost is not None:
            ev.appearance_margin = float(min(c for j, c in enumerate(app_cost) if j != identity) - app_cost[identity])
            # the look says the names were exchanged, even if the animals do not differ clearly enough for
            # appearance to decide: nothing else may then confirm the names kept
            conflict = ev.appearance_margin <= -APPEARANCE_CONFLICT
        if app_cost is not None and distinct >= APPEARANCE_CLEAR:
            best = int(np.argmin(app_cost))
            second = min(c for j, c in enumerate(app_cost) if j != best)
            ev.exchange = [who[q] for q in perms[best]]
            ev.decided_by, ev.margin = "appearance", float(second - app_cost[best])
            ev.listed = ev.margin < APPEARANCE_CLEAR / 2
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
            ev.listed = not ev.decided_by
        else:
            ev.exchange = list(who)
            ev.decided_by = "tracking" if ev.online_margin >= ONLINE_SURE and not conflict else ""
            ev.listed = not ev.decided_by
    return sorted(events, key=lambda e: e.start_s)
