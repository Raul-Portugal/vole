"""Overlay videos of every approach on the owner's social videos, and a side-by-side video of all of them.

    uv run python eval/tools/si_compare/render.py FOLDER [--only STEM] [--frames A-B]

Writes FOLDER/output/videos/<approach>/<video>__<approach>.mp4 (full size) and
FOLDER/output/videos/side_by_side/<video>__all_approaches.mp4 (3 x 2 grid, half size per panel), with Windows' own
H.264 encoder: the graphics card's (h264_nvenc) or Windows' (h264_mf), never libx264; one pass over each video. Every point an approach gives is drawn in its
animal's colour (hollow when its own confidence is under 0.5); nose, ears and tail base larger, joined by a line.
SuperAnimal gives no identities over time: its colours are detection order, not names.
"""

from __future__ import annotations

import argparse
import sys
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).parent))
from analyse import APPROACHES, COMMON, POINTS  # noqa: E402

ANIMAL = [(0, 159, 230), (233, 180, 86)]  # orange, sky blue (Okabe-Ito), BGR
FOLDERS = {"vole_general": "vole_general_model", "vole_taught": "vole_taught_model",
           "dlc_superanimal": "deeplabcut_superanimal", "dlc_trained": "deeplabcut_trained",
           "sleap_trained": "sleap_trained"}
UNTRACKED = {"dlc_superanimal"}


def load_all(key: str, stem: str) -> dict | None:
    p = COMMON / f"{key}__{stem}.npz"
    if not p.exists():
        return None
    z = np.load(p)
    names = [str(n) for n in z["names"]]
    return {"pos": z["pos"], "conf": z["conf"], "names": names,
            "main": [names.index(k) if k in names else None for k in POINTS]}


def draw(img: np.ndarray, d: dict, t: int, s: float, untracked: bool) -> None:
    if d is None or t >= len(d["pos"]):
        return
    pos, conf = d["pos"][t], d["conf"][t]
    r_small, r_big = max(2, round(3 * s)), max(3, round(5 * s))
    for a in range(min(pos.shape[0], 2)):
        col = ANIMAL[a]
        m = d["main"]
        pts = [pos[a, i] * s if i is not None and np.isfinite(pos[a, i]).all() else None for i in m]
        # spine: nose - between the ears - tail base
        ears = [p for p in pts[1:3] if p is not None]
        chain = [pts[0], np.mean(ears, 0) if ears else None, pts[3]]
        chain = [tuple(int(v) for v in p) for p in chain if p is not None]
        for p, q in zip(chain, chain[1:], strict=False):
            cv2.line(img, p, q, col, max(1, round(2 * s)), cv2.LINE_AA)
        for i in range(pos.shape[1]):
            if i in m or not np.isfinite(pos[a, i]).all():
                continue
            p = tuple(int(v) for v in pos[a, i] * s)
            weak = np.isfinite(conf[a, i]) and conf[a, i] < 0.5
            cv2.circle(img, p, r_small, col, 1 if weak else -1, cv2.LINE_AA)
        for k, i in enumerate(m):
            if i is None or not np.isfinite(pos[a, i]).all():
                continue
            p = tuple(int(v) for v in pos[a, i] * s)
            weak = np.isfinite(conf[a, i]) and conf[a, i] < 0.5
            r = r_big + (1 if k == 0 else 0)
            cv2.circle(img, p, r + 1, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.circle(img, p, r, col, 1 if weak else -1, cv2.LINE_AA)
            if k == 0:
                cv2.circle(img, p, max(1, r // 3), (255, 255, 255), -1, cv2.LINE_AA)


def banner(img: np.ndarray, text: str, sub: str, s: float) -> None:
    h = max(22, round(34 * s))
    cv2.rectangle(img, (0, 0), (img.shape[1], h), (30, 30, 30), -1)
    fs = 0.5 * max(s, 0.6) / 0.6 if s < 1 else 0.6
    cv2.putText(img, text, (8, int(h * 0.72)), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 1, cv2.LINE_AA)
    if sub:
        (w, _), _ = cv2.getTextSize(sub, cv2.FONT_HERSHEY_SIMPLEX, fs * 0.85, 1)
        cv2.putText(img, sub, (img.shape[1] - w - 8, int(h * 0.72)), cv2.FONT_HERSHEY_SIMPLEX, fs * 0.85,
                    (200, 200, 200), 1, cv2.LINE_AA)


class Writer:
    def __init__(self, path: Path, w: int, h: int, rate: int, bit_rate: int) -> None:
        import av

        from vole.labelled_video import _encoder_works

        path.parent.mkdir(parents=True, exist_ok=True)
        self.tmp = path.with_name(path.stem + ".writing.mp4")
        self.path = path
        # the card's H.264 encoder first: Windows' own (h264_mf) refused to open here on 2026-12-03
        enc = next(e for e in ("h264_nvenc", "h264_mf", "mpeg4") if _encoder_works(e, w, h, self.tmp))
        self.c = av.open(str(self.tmp), "w")
        self.s = self.c.add_stream(enc, rate=rate)
        self.s.width, self.s.height, self.s.pix_fmt = w, h, "yuv420p"
        self.s.codec_context.bit_rate = bit_rate
        self.n = 0
        self.enc = enc

    def write(self, img: np.ndarray) -> None:
        import av

        f = av.VideoFrame.from_ndarray(np.ascontiguousarray(img), format="bgr24")
        f.pts, f.time_base = self.n, Fraction(1, 30)
        self.n += 1
        for p in self.s.encode(f):
            self.c.mux(p)

    def close(self) -> None:
        for p in self.s.encode():
            self.c.mux(p)
        self.c.close()
        self.tmp.replace(self.path)


def render(video: Path, out: Path, frames: tuple[int, int] | None) -> None:
    from vole.video import VideoReader

    stem = video.stem
    data = {k: load_all(k, stem) for k, _, _ in APPROACHES}
    keys = [k for k, _, _ in APPROACHES if data[k] is not None]
    names = {k: f"{tool} - {name}" for k, tool, name in APPROACHES}
    suffix = "" if frames is None else f"_{frames[0]}-{frames[1]}"
    with VideoReader(video) as r:
        n = r.n_frames
        a, b = frames or (0, n)
        w, h = r.index.width, r.index.height
        singles = {k: Writer(out / FOLDERS[k] / f"{stem}__{k}{suffix}.mp4", w, h, 30, 2_500_000) for k in keys}
        gw, gh = w // 2, h // 2
        grid = Writer(out / "side_by_side" / f"{stem}__all_approaches{suffix}.mp4", gw * 3, gh * 2, 30, 4_500_000)
        for t, img in r.frames(a, b, fmt="bgr"):
            ts = f"{t / 30:6.1f} s  frame {t}"
            small = cv2.resize(img, (gw, gh), interpolation=cv2.INTER_AREA)
            tiles = []
            for k, _, _ in APPROACHES:
                if k not in keys:
                    tile = small.copy()
                    banner(tile, names[k] + " (not run)", "", 0.5)
                    tiles.append(tile)
                    continue
                full = img.copy()
                draw(full, data[k], t, 1.0, k in UNTRACKED)
                banner(full, names[k] + ("  (colours = detection order, no identities)" if k in UNTRACKED else ""),
                       ts, 1.0)
                singles[k].write(full)
                tile = small.copy()
                draw(tile, data[k], t, 0.5, k in UNTRACKED)
                banner(tile, names[k], "", 0.5)
                tiles.append(tile)
            legend = small.copy()
            banner(legend, f"Video  {stem[:15]}", ts.strip(), 0.5)
            y = gh - 80
            cv2.rectangle(legend, (0, y - 18), (gw, gh), (30, 30, 30), -1)
            for i, txt in enumerate(["mouse 1", "mouse 2"]):
                cv2.circle(legend, (16 + i * 110, y), 6, ANIMAL[i], -1, cv2.LINE_AA)
                cv2.putText(legend, txt, (28 + i * 110, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1,
                            cv2.LINE_AA)
            cv2.putText(legend, "large: nose (white centre), ears, tail base; small: other points",
                        (10, y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (230, 230, 230), 1, cv2.LINE_AA)
            cv2.putText(legend, "hollow: the tool's own confidence under 0.5", (10, y + 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (230, 230, 230), 1, cv2.LINE_AA)
            cv2.putText(legend, "SuperAnimal: colours are detection order, not identities", (10, y + 58),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (230, 230, 230), 1, cv2.LINE_AA)
            tiles.append(legend)
            row1, row2 = np.hstack(tiles[:3]), np.hstack(tiles[3:6])
            grid.write(np.vstack([row1, row2]))
            if (t - a) % 1500 == 0:
                print(stem, t, flush=True)
        for wtr in [*singles.values(), grid]:
            wtr.close()
        print(stem, "written with", grid.enc, flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--only")
    ap.add_argument("--frames")
    ap.add_argument("--out", type=Path, help="write here instead of FOLDER/output/videos")
    a = ap.parse_args()
    fr = tuple(int(x) for x in a.frames.split("-")) if a.frames else None
    out = a.out or a.folder / "output" / "videos"
    for v in sorted(a.folder.glob("SI_Test_*.mp4")):
        if a.only and a.only not in v.stem:
            continue
        render(v, out, fr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
