"""A copy of a video with the analysis drawn on it: each animal's outline, body centre, nose and pose points in its
own colour with its name, the zones with the one the animal is in filled, and named behaviours or patterns written
while they last (second review, 2026-11-24: for talks, for colleagues, and for seeing behaviours in context). No Qt.

Written with the operating system's own H.264 encoder where there is one (Windows: ``h264_mf``), otherwise FFmpeg's
MPEG-4 Part 2 encoder; never libx264 or libx265 (``docs/notes/licence-boundaries.md``). Each frame keeps its own
timestamp, so a video with dropped frames stays in time.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

from vole.tracks import Tracks

ENCODERS = ("h264_mf", "mpeg4")  # tried in this order
# animals (Okabe-Ito, colour-blind safe), as BGR for OpenCV
ANIMAL_BGR = [(0, 159, 230), (233, 180, 86), (115, 158, 0), (66, 228, 240), (178, 114, 0), (0, 94, 213),
              (167, 121, 204)]
POINT_BGR = [(0, 159, 230), (233, 180, 86), (115, 158, 0), (66, 228, 240), (178, 114, 0), (0, 94, 213),
             (167, 121, 204), (255, 255, 255)]
NOSE_BGR = (109, 77, 255)


@dataclass
class Label:
    """Text written on the picture from ``start_s`` to ``stop_s`` (a behaviour or a pattern), for ``animal`` (an
    index) or the whole picture (None)."""

    start_s: float
    stop_s: float
    text: str
    animal: int | None = None


def _hex_to_bgr(hex_colour: str) -> tuple[int, int, int]:
    h = hex_colour.lstrip("#")
    return int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)


def _draw_text(img: np.ndarray, text: str, org: tuple[int, int], colour: tuple[int, int, int], scale: float) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    th = max(1, round(scale * 2))
    (w, h), base = cv2.getTextSize(text, font, scale, th)
    x, y = int(org[0]), int(org[1])
    x = min(max(x, 2), img.shape[1] - w - 4)
    y = min(max(y, h + 4), img.shape[0] - 4)
    cv2.rectangle(img, (x - 3, y - h - 4), (x + w + 3, y + base), (26, 22, 20), -1)
    cv2.putText(img, text, (x, y), font, scale, colour, th, cv2.LINE_AA)


def draw_frame(img: np.ndarray, tracks: Tracks, row: int, *, zones: dict[str, np.ndarray] | None = None,
               filled: Sequence[str] = (), zone_bgr: dict[str, tuple[int, int, int]] | None = None,
               point_names: Sequence[str] = (), labels: Sequence[Label] = (), t: float | None = None) -> np.ndarray:
    """Draw one frame's analysis on a BGR picture (changed in place and returned)."""
    scale = max(img.shape[1] / 1280.0, 0.5)
    lw = max(1, round(2 * scale))
    if zones:
        overlay = img.copy()
        for name in filled:
            if name in zones:
                cv2.fillPoly(overlay, [np.round(zones[name]).astype(np.int32)], (zone_bgr or {}).get(name, (200, 200, 200)))
        cv2.addWeighted(overlay, 0.3, img, 0.7, 0, dst=img)
        for name, poly in zones.items():
            cv2.polylines(img, [np.round(poly).astype(np.int32)], True, (zone_bgr or {}).get(name, (220, 220, 220)),
                          lw, cv2.LINE_AA)
    names = list(tracks.individuals)
    several = tracks.n_individuals > 1
    for i in range(tracks.n_individuals):
        if not tracks.found(i)[row]:
            continue
        colour = ANIMAL_BGR[i % len(ANIMAL_BGR)]
        outline = tracks.outlines.get(row, i) if tracks.outlines is not None else None
        if outline is not None and len(outline) >= 3:
            cv2.polylines(img, [np.round(outline).astype(np.int32)], True, colour, lw, cv2.LINE_AA)
        centre = tracks.point("body_centre", i)[row] if "body_centre" in tracks.keypoints else None
        others = [p for p in point_names if p in tracks.keypoints]
        for k, p in enumerate(others):
            xy = tracks.point(p, i)[row]
            if not np.all(np.isfinite(xy)):
                continue
            if centre is not None and np.all(np.isfinite(centre)):
                cv2.line(img, tuple(np.round(centre).astype(int)), tuple(np.round(xy).astype(int)), colour, 1, cv2.LINE_AA)
            fill = NOSE_BGR if p == "nose" else POINT_BGR[k % len(POINT_BGR)]
            cv2.circle(img, tuple(np.round(xy).astype(int)), max(3, round(4 * scale)), fill, -1, cv2.LINE_AA)
            cv2.circle(img, tuple(np.round(xy).astype(int)), max(3, round(4 * scale)), colour, lw, cv2.LINE_AA)
        if "nose" in tracks.keypoints and "nose" not in others:
            nose = tracks.point("nose", i)[row]
            if np.all(np.isfinite(nose)):
                cv2.circle(img, tuple(np.round(nose).astype(int)), max(3, round(4 * scale)), NOSE_BGR, -1, cv2.LINE_AA)
        if centre is not None and np.all(np.isfinite(centre)):
            c = tuple(np.round(centre).astype(int))
            cv2.circle(img, c, max(4, round(5 * scale)), colour, -1, cv2.LINE_AA)
            cv2.circle(img, c, max(4, round(5 * scale)), (255, 255, 255), 1, cv2.LINE_AA)
            texts = [names[i]] if several else []
            texts += [lab.text for lab in labels if lab.animal == i and t is not None and lab.start_s <= t < lab.stop_s]
            if texts:
                _draw_text(img, "  ".join(texts), (c[0] + round(14 * scale), c[1] - round(10 * scale)), colour,
                           0.55 * scale)
    if t is not None:
        whole = [lab.text for lab in labels if lab.animal is None and lab.start_s <= t < lab.stop_s]
        stamp = f"{int(t // 60):d}:{t % 60:05.2f}"
        _draw_text(img, stamp + ("   " + "  ".join(whole) if whole else ""), (8, round(28 * scale)), (255, 255, 255),
                   0.7 * scale)
    return img


def write_labelled_video(video: str | os.PathLike, tracks: Tracks, out_path: str | os.PathLike, *,
                         zones: dict[str, np.ndarray] | None = None,
                         filled_per_row: Sequence[Sequence[str]] | None = None,
                         zone_colours: dict[str, str] | None = None, point_names: Sequence[str] = (),
                         labels: Sequence[Label] = (), start_s: float | None = None, stop_s: float | None = None,
                         progress: Callable[[float], None] | None = None,
                         should_stop: Callable[[], bool] | None = None) -> Path | None:
    """Write ``out_path`` (.mp4): the frames of ``video`` from ``start_s`` to ``stop_s`` (all when None) with the
    analysis drawn. ``filled_per_row[r]``: the zones to fill on tracks row ``r`` (the zone the animal is in). None
    when stopped part-way (nothing is kept)."""
    import av

    from vole.video import VideoReader

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    zone_bgr = {k: _hex_to_bgr(v) for k, v in (zone_colours or {}).items()}
    with VideoReader(video) as reader:
        index = reader.index
        t0 = float(index.time_s[0]) if start_s is None else float(start_s)
        t1 = float(index.time_s[-1]) + 1e-6 if stop_s is None else float(stop_s)
        first = index.frame_at_time(t0)
        last = index.frame_at_time(t1)
        rate = Fraction(index.nominal_fps).limit_denominator(1001) if index.nominal_fps else Fraction(30)
        tmp = out_path.with_name(out_path.stem + ".writing" + out_path.suffix)
        used = None
        for enc in ENCODERS:
            if not _encoder_works(enc, index.width - index.width % 2, index.height - index.height % 2, tmp):
                continue  # opens, but fails on a real frame (a Media Foundation encoder that is not there)
            try:
                container = av.open(str(tmp), "w")
                stream = container.add_stream(enc, rate=rate)
                stream.width, stream.height = index.width - index.width % 2, index.height - index.height % 2
                stream.pix_fmt = "yuv420p"
                stream.codec_context.time_base = Fraction(1, 1000)
                if enc == "mpeg4":
                    stream.codec_context.bit_rate = 8_000_000
                stream.codec_context.open()
                used = enc
                break
            except Exception:  # noqa: BLE001 - this encoder is not usable here: the next one
                try:
                    container.close()
                except Exception:  # noqa: BLE001
                    pass
        if used is None:
            raise RuntimeError("no video encoder could be used on this computer")
        w, h = stream.width, stream.height
        rows = {int(f): r for r, f in enumerate(tracks.frame)}
        n = max(last - first + 1, 1)
        last_pts = -1
        stopped = False
        try:
            for fno, img in reader.frames(first, last + 1, fmt="bgr"):
                if should_stop is not None and should_stop():
                    stopped = True
                    break
                t = float(index.time_s[fno])
                r = rows.get(fno)
                img = np.ascontiguousarray(img[:h, :w])
                if r is not None:
                    draw_frame(img, tracks, r, zones=zones,
                               filled=filled_per_row[r] if filled_per_row is not None else (), zone_bgr=zone_bgr,
                               point_names=point_names, labels=labels, t=t)
                frame = av.VideoFrame.from_ndarray(img, format="bgr24")
                pts = max(int(round((t - t0) * 1000)), last_pts + 1)
                frame.pts, frame.time_base = pts, Fraction(1, 1000)
                last_pts = pts
                for packet in stream.encode(frame):
                    container.mux(packet)
                if progress is not None and (fno - first) % 50 == 0:
                    progress((fno - first) / n)
            for packet in stream.encode():
                container.mux(packet)
        except BaseException:
            container.close()
            tmp.unlink(missing_ok=True)  # nothing half-written is left behind
            raise
        container.close()
    if stopped:  # stopped part-way: not a finished video
        tmp.unlink(missing_ok=True)
        return None
    os.replace(tmp, out_path)
    return out_path


def _encoder_works(name: str, width: int, height: int, beside: Path) -> bool:
    """Whether ``name`` can really encode a frame here (an encoder can open and still fail on the first frame)."""
    import av

    probe = beside.with_name(beside.stem + ".probe.mp4")
    try:
        with av.open(str(probe), "w") as c:
            s = c.add_stream(name, rate=30)
            s.width, s.height, s.pix_fmt = max(width, 16), max(height, 16), "yuv420p"
            frame = av.VideoFrame.from_ndarray(np.zeros((s.height, s.width, 3), np.uint8), format="bgr24")
            for packet in s.encode(frame):
                c.mux(packet)
            for packet in s.encode():
                c.mux(packet)
        return True
    except Exception:  # noqa: BLE001 - not usable on this computer
        return False
    finally:
        probe.unlink(missing_ok=True)


def bouts_as_labels(bouts: dict[str, list[tuple[float, float]]], animal: int | None = None) -> list[Label]:
    """``{name: [(start, stop), ...]}`` (behaviours or patterns) as labels to write on the picture."""
    return [Label(float(a), float(b), name, animal) for name, spans in bouts.items() for a, b in spans]
