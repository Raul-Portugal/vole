"""Movement inside the animal's own picture, by body region: the ``picture`` tier of behaviour features
(docs/PARITY.md section 12, D4).

Grooming seen from above barely moves the outline or the pose points (classifiers on them plateau at kappa
0.58-0.60 in Sturman's open field, against 0.68 between people): the paws stroke the face and the head bobs inside
the body's outline. So the picture itself is used. Each frame, the animal is cut out in its own frame of reference
(centred on the body centre, turned so the heading points right, 1.4 body lengths long and 0.8 wide, drawn at 48 x
32 pixels); that cut-out is compared with the one ``LAG_S`` earlier (travel and turning removed by the cut-out
itself), and the mean grey-level change is taken in six regions: front, middle and rear thirds, left and right
halves. Each region's series is divided by the video's median overall change while the animal is found, so the
numbers mean "times this animal's usual movement in this video" whatever the lighting or camera.

Signals ``motion_<region>`` on the track (``Tracks.signals``, frames x animals); the tracker's output is not
changed: :func:`with_picture_signals` returns a copy. No positions use them.
"""

from __future__ import annotations

import os
from collections import deque
from collections.abc import Callable
from dataclasses import replace

import cv2
import numpy as np

from vole.tracks import FrameState, Tracks

LAG_S = 0.1
SIZE = (48, 32)  # width (along the body), height (across)
EXTENT = (1.4, 0.8)  # body lengths along and across
REGIONS = [f"{a}_{b}" for a in ("front", "middle", "rear") for b in ("left", "right")]
SIGNALS = [f"motion_{r}" for r in REGIONS]


def _matrix(centre: np.ndarray, heading: float, length: float) -> np.ndarray:
    """Image pixels to cut-out pixels: the body centre at the middle, the heading along +x."""
    w, h = SIZE
    s = w / (EXTENT[0] * length)
    c, si = np.cos(heading), np.sin(heading)
    r = np.array([[c, si], [-si, c]]) * s  # turn by -heading, scale
    t = np.array([w / 2, h / 2]) - r @ centre
    return np.hstack([r, t[:, None]]).astype(np.float32)


def regional_motion(video_path: str | os.PathLike, tracks: Tracks,
                    progress: Callable[[int, int], None] | None = None) -> dict[str, np.ndarray]:
    """``motion_<region>`` (frames x animals, float32, NaN where not found) for every animal of ``tracks``."""
    from vole.video.reader import VideoReader

    n_t, n_i = tracks.n_frames, tracks.n_individuals
    out = {k: np.full((n_t, n_i), np.nan, np.float32) for k in SIGNALS}
    centre = tracks.position[:, :, tracks.keypoint_index("body_centre")]
    lengths = []
    for i in range(n_i):
        ln = tracks.length[:, i]
        lengths.append(float(np.nanmedian(ln)) if np.isfinite(ln).any() else np.nan)
    found = (tracks.state != FrameState.NOT_FOUND) & np.isfinite(centre).all(-1) & np.isfinite(tracks.orientation)
    rows_of = {int(f): t for t, f in enumerate(tracks.frame)}
    wanted = [int(tracks.frame[t]) for t in range(n_t) if found[t].any()]
    if not wanted:
        return out
    step = float(np.median(np.diff(tracks.time_s))) if n_t > 1 else 1.0
    keep = max(2, int(np.ceil(LAG_S / step)) + 2)
    recent: list[deque] = [deque(maxlen=keep) for _ in range(n_i)]
    w, h = SIZE
    # region masks on the cut-out: thirds along, halves across (y down in the cut-out = the animal's right)
    thirds = [slice(2 * w // 3, w), slice(w // 3, 2 * w // 3), slice(0, w // 3)]  # front is +x
    halves = [slice(0, h // 2), slice(h // 2, h)]  # left, right
    done = 0
    with VideoReader(video_path) as reader:
        for fno, img in reader.frames(wanted[0], wanted[-1] + 1):
            t = rows_of.get(fno)
            if t is None:
                continue
            for i in range(n_i):
                if not found[t, i] or not np.isfinite(lengths[i]):
                    recent[i].clear()
                    continue
                m = _matrix(centre[t, i], float(tracks.orientation[t, i]), lengths[i])
                cut = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
                cut = cut.astype(np.float32)
                now = float(tracks.time_s[t])
                earlier = [c for c in recent[i] if now - c[0] >= LAG_S - 0.25 * step]
                if earlier:
                    then_t, then = earlier[-1]
                    diff = np.abs(cut - then) / max(now - then_t, 1e-6) * LAG_S  # per LAG_S, whatever the frame rate
                    k = 0
                    for a in thirds:
                        for b in halves:
                            out[SIGNALS[k]][t, i] = float(diff[b, a].mean())
                            k += 1
                recent[i].append((now, cut))
            done += 1
            if progress and done % 500 == 0:
                progress(done, len(wanted))
    for i in range(n_i):  # in units of this animal's usual movement in this video
        total = np.stack([out[k][:, i] for k in SIGNALS], 1).mean(1)  # NaN where any region is unknown
        scale = float(np.nanmedian(total)) if np.isfinite(total).any() else np.nan
        for k in SIGNALS:
            out[k][:, i] = out[k][:, i] / scale if scale and np.isfinite(scale) and scale > 0 else np.nan
    return out


def with_picture_signals(tracks: Tracks, video_path: str | os.PathLike,
                         progress: Callable[[int, int], None] | None = None) -> Tracks:
    """A copy of ``tracks`` with the ``motion_<region>`` signals added (the given tracks are not changed)."""
    sig = dict(tracks.signals)
    sig.update(regional_motion(video_path, tracks, progress))
    return replace(tracks, signals=sig)
