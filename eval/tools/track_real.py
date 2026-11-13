"""Run the fast tracker on a real video and produce numbers and pictures for inspection.

    uv run python eval/tools/track_real.py VIDEO --floor FLOOR.json --px-per-cm 9.3 \
        --out tracks.h5 --sheet sheet.jpg

``FLOOR.json`` holds a list of polygons (each a list of [x, y] in picture pixels) that together
make up the arena floor. There is no ground truth here: the output is for looking at.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from vole.tracking.classical.tracker import ClassicalParams, track_video
from vole.tracking.context import TrackerContext
from vole.tracks import FrameState, Tracks, save_tracks
from vole.video import VideoReader, build_index


def floor_mask(polygons: list, width: int, height: int) -> np.ndarray:
    mask = np.zeros((height, width), np.uint8)
    for poly in polygons:
        cv2.fillPoly(mask, [np.round(np.asarray(poly, float)).astype(np.int32)], 1)
    return mask > 0


def draw(img: np.ndarray, tracks: Tracks, i: int, zoom: float = 1.0) -> np.ndarray:
    """Overlay the result for frame ``i`` on a colour picture."""

    def at(p):
        return int(round((p[0] + 0.5) * zoom)), int(round((p[1] + 0.5) * zoom))

    if zoom != 1.0:
        img = cv2.resize(img, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_LINEAR)
    state = FrameState(int(tracks.state[i, 0]))
    if tracks.found(0)[i]:
        colour = (0, 200, 255) if state == FrameState.DOUBTFUL else (80, 255, 80)
        poly = tracks.outlines.get(i)
        if len(poly):
            cv2.polylines(img, [np.array([at(p) for p in poly], np.int32)], True, colour, 1, cv2.LINE_AA)
        cv2.circle(img, at(tracks.point("body_centre")[i]), 3, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.drawMarker(img, at(tracks.point("nose")[i]), (255, 255, 0), cv2.MARKER_CROSS, 10, 2)
        cv2.drawMarker(img, at(tracks.point("tail_base")[i]), (255, 0, 255), cv2.MARKER_TILTED_CROSS, 8, 1)
    return img


def tile(reader: VideoReader, tracks: Tracks, i: int, half: int = 110, zoom: float = 2.0) -> np.ndarray:
    img = reader.read(int(i), "bgr")
    c = tracks.point("body_centre")[i]
    if not np.isfinite(c[0]):
        found = np.flatnonzero(tracks.found(0))
        c = tracks.point("body_centre")[found[np.argmin(np.abs(found - i))]] if len(found) else (img.shape[1] / 2, img.shape[0] / 2)
    x0 = int(np.clip(c[0] - half, 0, img.shape[1] - 2 * half))
    y0 = int(np.clip(c[1] - half, 0, img.shape[0] - 2 * half))
    crop = np.ascontiguousarray(img[y0 : y0 + 2 * half, x0 : x0 + 2 * half])
    shifted = _shift(tracks, i, x0, y0)
    out = draw(crop, shifted, 0, zoom)
    label = f"{tracks.time_s[i]:.1f}s {FrameState(int(tracks.state[i, 0])).name.lower()}"
    if np.isfinite(tracks.frame_confidence[i, 0]):
        label += f" c={tracks.frame_confidence[i, 0]:.2f}"
    cv2.putText(out, label, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
    return out


def _shift(tracks: Tracks, i: int, x0: int, y0: int) -> Tracks:
    """A one-frame copy of ``tracks`` in the coordinates of a crop."""
    from vole.tracks import Outlines

    one = Tracks.empty(tracks.time_s[i : i + 1], keypoints=tracks.keypoints)
    one.position[0] = tracks.position[i] - np.array([x0, y0], np.float32)
    one.state[0] = tracks.state[i]
    poly = tracks.outlines.get(i)
    one.outlines = Outlines.from_polygons([[poly - np.array([x0, y0], np.float32) if len(poly) else None]])
    return one


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--floor", required=True)
    ap.add_argument("--px-per-cm", type=float, default=None)
    ap.add_argument("--polarity", default="dark")
    ap.add_argument("--animal-cm", type=float, default=9.0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--sheet", default=None)
    args = ap.parse_args()

    index = build_index(args.video)
    polygons = json.loads(Path(args.floor).read_text())
    context = TrackerContext(
        arena_mask=floor_mask(polygons, index.width, index.height), px_per_cm=args.px_per_cm,
        polarity=args.polarity, animal_length_cm=args.animal_cm,
    )
    t0 = time.perf_counter()
    tracks = track_video(args.video, context, ClassicalParams())
    elapsed = time.perf_counter() - t0
    duration = float(index.time_s[-1])
    state = tracks.state[:, 0]
    found = tracks.found(0)
    fo = tracks.layers["foreign_object"]
    report = {
        "video": Path(args.video).name,
        "frames": index.n_frames,
        "duration_s": round(duration, 1),
        "seconds_to_track": round(elapsed, 1),
        "frames_per_second": round(index.n_frames / elapsed, 1),
        "times_real_time": round(duration / elapsed, 1),
        "working_scale": round(tracks.attrs["working_scale"], 3),
        "found_share": round(float(found.mean()), 4),
        "not_found_frames": int((state == FrameState.NOT_FOUND).sum()),
        "doubtful_share_of_found": round(float((state == FrameState.DOUBTFUL).sum() / max(found.sum(), 1)), 4),
        "trial_start_s": tracks.attrs["trial_start_s"],
        "foreign_object_intervals_s": [[round(float(a), 2), round(float(b), 2)] for a, b in zip(fo.start_s, fo.stop_s, strict=True)][:12],
        "median_body_length_px": round(float(np.nanmedian(tracks.length)), 1),
        "median_area_px2": round(float(np.nanmedian(tracks.area)), 0),
    }
    print(json.dumps(report, indent=1))
    if args.out:
        save_tracks(tracks, args.out)
    if args.sheet:
        with VideoReader(args.video) as reader:
            even = np.linspace(0, index.n_frames - 1, 12).astype(int)
            odd = np.flatnonzero((state == FrameState.DOUBTFUL) | (state == FrameState.NOT_FOUND))
            if len(odd) > 12:
                odd = odd[np.linspace(0, len(odd) - 1, 12).astype(int)]
            for name, picks in (("even", even), ("flagged", odd)):
                tiles = [tile(reader, tracks, int(i)) for i in picks]
                tiles = tiles[: len(tiles) - len(tiles) % 4] or tiles
                if tiles:
                    sheet = np.vstack([np.hstack(tiles[k : k + 4]) for k in range(0, len(tiles), 4)])
                    cv2.imwrite(args.sheet.replace(".jpg", f"_{name}.jpg"), sheet)
            # the whole path over one frame
            base = reader.read(int(index.n_frames // 2), "bgr")
            pts = tracks.point("body_centre")
            ok = np.isfinite(pts[:, 0])
            for a, b in zip(np.flatnonzero(ok)[:-1], np.flatnonzero(ok)[1:], strict=True):
                if b - a <= 3:
                    cv2.line(base, tuple(np.round(pts[a]).astype(int)), tuple(np.round(pts[b]).astype(int)), (0, 80, 255), 1, cv2.LINE_AA)
            for poly in polygons:
                cv2.polylines(base, [np.round(np.asarray(poly, float)).astype(np.int32)], True, (255, 200, 0), 1, cv2.LINE_AA)
            cv2.imwrite(args.sheet.replace(".jpg", "_path.jpg"), base)


if __name__ == "__main__":
    main()
