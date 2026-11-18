"""Make a long test video by repeating a real one, optionally enlarged (for memory and timing at
one hour and 1080p, which no sample video reaches).

    uv run python eval/tools/long_video.py SOURCE.mp4 OUT.mp4 --minutes 60 --width 1920 --height 1080

Encoded with FFmpeg's own MPEG-4 Part 2 encoder (``mpeg4``), never libx264/libx265 (see
docs/notes/licence-boundaries.md). Timestamps run on without a break from one copy to the next.
The animal jumps where one copy ends and the next starts; that is fine for memory and timing,
not for accuracy.
"""

from __future__ import annotations

import argparse
import time
from fractions import Fraction
from pathlib import Path

import av
import cv2


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("out")
    ap.add_argument("--minutes", type=float, default=60.0)
    ap.add_argument("--width", type=int, default=0, help="enlarge to this width (0: as the source)")
    ap.add_argument("--height", type=int, default=0)
    ap.add_argument("--bitrate", type=int, default=6_000_000)
    args = ap.parse_args()

    with av.open(args.source) as src:
        stream = src.streams.video[0]
        rate = stream.average_rate or Fraction(30, 1)
        w, h = stream.codec_context.width, stream.codec_context.height
    width, height = (args.width or w), (args.height or h)
    total = int(round(args.minutes * 60 * float(rate)))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    written = 0
    with av.open(args.out, "w") as out:
        vs = out.add_stream("mpeg4", rate=rate)
        vs.width, vs.height, vs.pix_fmt, vs.bit_rate = width, height, "yuv420p", args.bitrate
        vs.time_base = Fraction(1, int(round(float(rate) * 1000)))
        step = int(round(1000))  # ticks per frame at that time base
        while written < total:
            with av.open(args.source) as src:
                for frame in src.decode(video=0):
                    if written >= total:
                        break
                    img = frame.to_ndarray(format="bgr24")
                    if (width, height) != (w, h):
                        img = cv2.resize(img, (width, height), interpolation=cv2.INTER_LINEAR)
                    f = av.VideoFrame.from_ndarray(img, format="bgr24")
                    f.pts = written * step
                    f.time_base = vs.time_base
                    for packet in vs.encode(f):
                        out.mux(packet)
                    written += 1
                    if written % 9000 == 0:
                        print(f"{written}/{total} frames, {time.perf_counter() - started:.0f} s", flush=True)
        for packet in vs.encode():
            out.mux(packet)
    print(f"wrote {args.out}: {written} frames {width}x{height} in {time.perf_counter() - started:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
