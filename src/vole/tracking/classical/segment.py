"""Finding animal-like shapes in one frame.

Each pixel is scored by how far it departs from the empty arena *in units of that pixel's own
normal variation*. Connected regions of unusual pixels become candidates. Each candidate has
two masks:

* ``loose``: everything unusual. Includes the tail, and may include a soft shadow.
* ``core``: only the strongly different part, relative to this region's own strongest
  difference. Shadows are weaker than the animal, so they fall away; so does much of the tail.

**Three zones.** The *floor* is the arena the user drew. An animal may lean over its edge, so
its silhouette is accepted within a *tolerance* band around the floor. Beyond that lies a
*watched* band, where *any* change counts, darker or brighter, because a hand or sleeve may be
either. The area of body-thick change in the watched band is reported for the whole frame as
``outside_area``: a large value means something is reaching in. Thin things there (a tail, an
implant cable leaving the arena) are not counted, nor are patches that do not cross the band from
its outer line to the tolerance zone as an arm reaching in does (the animal's reflection in a glossy
wall or a glass door: Sturman's open field, 2026-11-16).

Deciding which candidate is the animal is the tracker's job, not this module's.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from .background import BackgroundModel, brightness_gain

SMOOTHING_SIGMA = 1.0  # pixels; the difference picture is smoothed a little before thresholding
SMOOTHED_NOISE_SHARE = 0.5  # how much pixel noise remains after that smoothing
LEARNED_SCORE = 100.0  # the learned finder's map (0..1) reads as this many grey levels (see scan_frame)


@dataclass(frozen=True)
class SegmentParams:
    z_threshold: float = 4.0  # how many noise units a pixel must depart to count as unusual
    min_difference: float = 3.0  # ...and at least this many grey levels
    core_fraction: float = 0.5  # core = at least this share of the region's strong difference
    loose_fraction: float = 0.2  # loose = at least this share: sheds a shadow far fainter than the animal
    min_area: float = 20.0  # pixels; smaller regions are ignored
    correct_brightness: bool = True


@dataclass(frozen=True)
class SearchArea:
    """Where to look, worked out once per video."""

    floor: np.ndarray  # (H, W) bool: the arena as the user drew it
    tolerance: np.ndarray  # (H, W) bool: floor plus a band where the animal may lean over
    watched: np.ndarray  # (H, W) bool: tolerance plus the band watched for things reaching in
    edge: np.ndarray  # (H, W) bool: last line of the watched area; a shape touching it runs on
    rim: np.ndarray  # (H, W) bool: the first pixels beyond the tolerance zone (where reaching in starts)
    thin_kernel: np.ndarray | None  # width filter: narrower parts do not count as "reaching in"

    @classmethod
    def build(cls, floor: np.ndarray | None, shape: tuple[int, int], tolerance_px: float = 0.0,
              watch_px: float = 0.0, thin_width: float = 0.0) -> SearchArea:
        if floor is None:
            floor = np.ones(shape, bool)

        def grow(mask: np.ndarray, by: float) -> np.ndarray:
            if by < 1:
                return mask
            k = 2 * int(round(by)) + 1
            return cv2.dilate(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0

        tolerance = grow(floor, tolerance_px)
        watched = grow(tolerance, watch_px)
        edge = watched & ~(cv2.erode(watched.astype(np.uint8), np.ones((3, 3), np.uint8),
                                     borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0)
        kernel = None
        if thin_width >= 2:
            k = 2 * int(round(thin_width / 2)) + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        rim = watched & ~tolerance & (cv2.dilate(tolerance.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
        return cls(floor=floor, tolerance=tolerance, watched=watched, edge=edge, rim=rim, thin_kernel=kernel)


@dataclass
class Candidate:
    """One unusual region. Masks are crops; ``x0, y0`` is the crop's top-left corner."""

    x0: int
    y0: int
    loose: np.ndarray  # (h, w) bool
    core: np.ndarray  # (h, w) bool
    difference: np.ndarray  # (h, w) float32, grey levels, positive where animal-like
    area: int  # pixels in loose
    core_area: int
    strength: float  # typical grey-level difference of the core
    centroid: tuple[float, float]  # of the core, full-frame coordinates
    boundary: np.ndarray  # (h, w) bool: pixels of this region on the edge of the watched area
    # (h, w) float32 or None: the difference with its sign, positive where darker than the floor. Only with
    # polarity "both", where ``difference`` is its size: it says whether this is the dark or the light animal.
    signed: np.ndarray | None = None

    def tone(self, core: np.ndarray | None = None) -> float:
        """Typical difference of the core (or of ``core``) from the floor, positive for an animal darker than
        the floor. Equal to ``strength`` unless the polarity is "both"."""
        if self.signed is None:
            return self.strength
        core = self.core if core is None or not core.any() else core
        return float(np.median(self.signed[core]))


@dataclass
class FrameScan:
    """Everything found in one frame."""

    candidates: list[Candidate]  # animal-like regions on the floor, largest first
    outside_area: float  # pixels of body-thick change in the watched band around the arena
    # the part of outside_area joined to an animal-like region: an animal leaning or rearing out
    # beyond the tolerance zone, or a hand holding it (the tracker tells them apart by size)
    outside_beside_animal: float = 0.0
    # each crossing patch: (pixels, typical size of its change in grey levels, joined to an animal-like
    # region). The room's light shifting is large and faint; a dark hand is about as strong as the animal.
    outside_parts: list[tuple[float, float, bool]] = field(default_factory=list)


def difference(
    frame: np.ndarray, background: BackgroundModel, params: SegmentParams | None = None,
    roi: np.ndarray | None = None,
) -> np.ndarray:
    """Signed difference in grey levels, positive where the pixel looks like the animal.

    The frame is first brought to the background's overall brightness, then the difference is
    smoothed slightly so single-pixel noise does not break a faint animal into speckles.
    """
    params = params or SegmentParams()
    f = frame.astype(np.float32)
    if params.correct_brightness:
        gain = brightness_gain(frame, background.level, roi)
        if abs(gain - 1.0) > 0.002:
            f *= gain
    d = background.level - f if background.polarity != "light" else f - background.level
    d = cv2.GaussianBlur(d, (0, 0), SMOOTHING_SIGMA)
    return np.abs(d) if background.polarity == "both" else d


def scan_frame(
    frame: np.ndarray,
    background: BackgroundModel,
    params: SegmentParams | None = None,
    area: SearchArea | np.ndarray | None = None,
    pieces: bool = False,
    min_piece: float = 0.0,
    learned: np.ndarray | None = None,
) -> FrameScan:
    """Find the animal-like regions in ``frame`` and measure what is going on around the arena.

    ``area`` is a :class:`SearchArea` (preferred: built once per video), or a plain floor mask,
    or ``None`` to search the whole picture.

    With ``pieces`` (several animals in one arena), a region whose strong part falls into separate
    pieces of at least ``min_piece`` pixels gives one candidate per piece: two animals joined only by
    a tail or a faint rim are two candidates. Each piece takes the faint pixels nearest it. Without
    it, a region keeps its largest piece only (one animal: the rest is tail, shadow or noise).

    With ``learned`` (the learned finder's map, 0..1 per pixel, ``vole.tracking.finder``) the animal-like pixels
    are those the finder holds more likely than not to be an animal's body, and a candidate's difference is the
    map scaled to ``LEARNED_SCORE``; the band watched for things reaching in, and the sign of the contrast with
    polarity "both", still come from the difference from the empty arena.
    """
    params = params or SegmentParams()
    if not isinstance(area, SearchArea):
        area = SearchArea.build(area, frame.shape)
    d = difference(frame, background, params, area.floor)
    signed = None
    if background.polarity == "both":
        signed = difference(frame, replace(background, polarity="dark"), params, area.floor)
    limit = np.maximum(params.z_threshold * SMOOTHED_NOISE_SHARE * background.noise, params.min_difference)
    animal_like = (d > limit) & area.tolerance
    band_d = d
    if learned is not None:
        d = LEARNED_SCORE * learned.astype(np.float32)
        animal_like = (learned > 0.5) & area.tolerance
    band_limit = limit if background.usual_change is None else np.maximum(limit, background.usual_change)
    band = (np.abs(band_d) > band_limit) & area.watched & ~area.tolerance  # here any unusual change counts
    outside_area = beside = 0.0
    parts: list[tuple[float, float, bool]] = []
    if band.any():
        thick = band.astype(np.uint8)
        if area.thin_kernel is not None:
            thick = cv2.morphologyEx(thick, cv2.MORPH_OPEN, area.thin_kernel)
        # only what reaches in counts: change that crosses the watched band, from its outer line
        # to the edge of the tolerance zone, as an arm does. Patches on the walls (the animal's
        # reflection in a glossy wall or a glass door) do not cross it.
        n_band, band_labels = cv2.connectedComponents(band.astype(np.uint8), connectivity=8)
        touching = np.intersect1d(band_labels[band & area.rim], band_labels[band & area.edge])
        touching = touching[touching > 0]
        if len(touching):
            crossing = thick.astype(bool) & np.isin(band_labels, touching)
            outside_area = float(np.count_nonzero(crossing))
            near_animal = cv2.dilate(animal_like.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            joined = np.unique(band_labels[band & near_animal])
            joined = np.intersect1d(joined[joined > 0], touching)
            if len(joined):
                beside = float(np.count_nonzero(crossing & np.isin(band_labels, joined)))
            absd = np.abs(band_d)
            for lab in touching:
                m = crossing & (band_labels == lab)
                if m.any():
                    parts.append((float(np.count_nonzero(m)), float(np.median(absd[m])), bool(lab in joined)))

    changed = animal_like | band
    n, labels, stats, _ = cv2.connectedComponentsWithStats(changed.astype(np.uint8), connectivity=8)
    out: list[Candidate] = []
    for j in range(1, n):
        if stats[j, cv2.CC_STAT_AREA] < params.min_area:
            continue
        x0, y0 = int(stats[j, cv2.CC_STAT_LEFT]), int(stats[j, cv2.CC_STAT_TOP])
        w, h = int(stats[j, cv2.CC_STAT_WIDTH]), int(stats[j, cv2.CC_STAT_HEIGHT])
        window = (slice(y0, y0 + h), slice(x0, x0 + w))
        region = labels[window] == j
        loose = region & animal_like[window]
        if int((loose & area.floor[window]).sum()) < params.min_area:
            continue  # essentially off the floor: not our concern
        dd = d[window]
        strong = float(np.percentile(dd[loose], 90))
        core = loose & (dd >= params.core_fraction * strong)
        nc, cl, cs, cc = cv2.connectedComponentsWithStats(core.astype(np.uint8), connectivity=8)
        if nc <= 1:
            continue
        if pieces:
            out.extend(_pieces(x0, y0, loose, cl, cs, cc, dd, region & area.edge[window], params, min_piece,
                               None if signed is None else signed[window].copy()))
            continue
        k = 1 + int(np.argmax(cs[1:, cv2.CC_STAT_AREA]))  # the largest piece of the core
        # What counts as silhouette scales with the animal's own contrast: a strongly contrasting
        # animal sheds its faint shadow, a faint animal keeps everything above the noise.
        if params.loose_fraction > 0:
            keep = loose & (dd >= params.loose_fraction * strong)
            nl, ll, _, _ = cv2.connectedComponentsWithStats(keep.astype(np.uint8), connectivity=8)
            ids = np.unique(ll[cl == k])
            loose = np.isin(ll, ids[ids > 0])
        out.append(
            Candidate(
                x0=x0, y0=y0, loose=loose, core=cl == k, difference=dd.copy(),
                area=int(loose.sum()), core_area=int(cs[k, cv2.CC_STAT_AREA]),
                strength=float(np.median(dd[cl == k])),
                centroid=(float(cc[k, 0]) + x0, float(cc[k, 1]) + y0),
                boundary=region & area.edge[window],
                signed=None if signed is None else signed[window].copy(),
            )
        )
    out.sort(key=lambda c: c.area, reverse=True)
    return FrameScan(candidates=out, outside_area=outside_area, outside_beside_animal=beside, outside_parts=parts)


def _pieces(x0: int, y0: int, loose: np.ndarray, cl: np.ndarray, cs: np.ndarray, cc: np.ndarray,
            dd: np.ndarray, boundary: np.ndarray, params: SegmentParams, min_piece: float,
            signed: np.ndarray | None = None) -> list[Candidate]:
    """One candidate per sizeable piece of a region's strong part (see ``scan_frame``)."""
    keep_ids = [j for j in range(1, len(cs)) if cs[j, cv2.CC_STAT_AREA] >= max(min_piece, 1)]
    if not keep_ids:
        keep_ids = [1 + int(np.argmax(cs[1:, cv2.CC_STAT_AREA]))]
    strong = float(np.percentile(dd[loose], 90))
    if params.loose_fraction > 0:
        keep = loose & (dd >= params.loose_fraction * strong)
    else:
        keep = loose
    # nearest piece for every pixel: distance to each kept piece's pixels
    if len(keep_ids) == 1:
        owner = np.full(cl.shape, keep_ids[0])
    else:
        dist = np.stack([cv2.distanceTransform((cl != j).astype(np.uint8), cv2.DIST_L2, 3) for j in keep_ids])
        owner = np.asarray(keep_ids)[dist.argmin(0)]
    nl, ll = cv2.connectedComponents(keep.astype(np.uint8), connectivity=8)
    out = []
    for j in keep_ids:
        core = cl == j
        mine = keep & (owner == j)
        ids = np.unique(ll[core & mine])
        part = mine & np.isin(ll, ids[ids > 0]) | core
        out.append(Candidate(
            x0=x0, y0=y0, loose=part, core=core, difference=dd.copy(), area=int(part.sum()),
            core_area=int(cs[j, cv2.CC_STAT_AREA]), strength=float(np.median(dd[core])),
            centroid=(float(cc[j, 0]) + x0, float(cc[j, 1]) + y0), boundary=boundary, signed=signed,
        ))
    return out


def find_candidates(
    frame: np.ndarray,
    background: BackgroundModel,
    params: SegmentParams | None = None,
    area: SearchArea | np.ndarray | None = None,
) -> list[Candidate]:
    """The animal-like regions in ``frame``, largest first (see :func:`scan_frame`)."""
    return scan_frame(frame, background, params, area).candidates
