"""Side-by-side videos of the immobility rules, one video per mouse, to compare by eye how each classifies.

    uv run python eval/tools/immobility_videos.py imoss [--mice M05,M06]     # iMOSS TST2, with the person's scoring
    uv run python eval/tools/immobility_videos.py owner [--video 1] [--mice MIR357]   # the owner's videos

Each video shows the mouse's compartment once per rule, side by side, framed in the rule's verdict on that frame
(blue: immobile, orange: moving, grey: not found), with its immobile time so far; on iMOSS's scored mice the
person's scoring is the first panel and a rule's panel says "differs from person" where it does. Under the
pictures, a strip per rule over the whole window (and the person's and the load cell's on iMOSS), with a cursor.
Rules: the outline on consecutive frames at 3.5 (tail suspension versions 1-2), the outline on frames about 1/30 s
apart at 3.5 (version 3), and the motion inside the mouse with its swing taken out at 0.30 (versions 4-5, now).

Reads the track files of `tst_imoss.py track` (eval/out/tst_imoss/) and `tst_real.py --out eval/out/tst_t4`.
Writes eval/out/immobility_videos/ (not in git: the owner's videos never go in the repository).
"""

from __future__ import annotations

import argparse
import json
import sys
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval/tools"))

from vole.labelled_video import ENCODERS, _encoder_works  # noqa: E402
from vole.measures import ImmobilityRule, immobility  # noqa: E402
from vole.tracks import load_tracks  # noqa: E402
from vole.video import VideoReader  # noqa: E402

OUT = ROOT / "eval/out/immobility_videos"
RULES = [  # (short name, longer name, signal, threshold)
    ("Outline v1-2", "outline, consecutive frames, 3.5", "changed_share", 3.5),
    ("Outline v3", "outline, frames 1/30 s apart, 3.5", "changed_share_30", 3.5),
    ("Flow v4-5 (now)", "motion inside the mouse, swing removed, 0.30", "flow_residual", 0.30),
]
IMMOBILE = (190, 110, 20)  # BGR: blue
MOVING = (30, 140, 245)  # orange
LOST = (140, 140, 140)
OUTSIDE = (60, 60, 60)
PANEL_H = 560
BORDER = 10
LANE_H = 18
LABEL_W = 150
LIMIT_S = 0.0  # --limit: only this many seconds of each video (a quick look)


class Writer:
    """An .mp4 with Windows' own H.264 encoder where it works, else MPEG-4 (never libx264)."""

    def __init__(self, path: Path, width: int, height: int, rate: Fraction) -> None:
        import av

        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.w, self.h = width - width % 2, height - height % 2
        for enc in ENCODERS:
            if not _encoder_works(enc, self.w, self.h, path):
                continue
            self.container = av.open(str(path), "w")
            self.stream = self.container.add_stream(enc, rate=rate)
            self.stream.width, self.stream.height, self.stream.pix_fmt = self.w, self.h, "yuv420p"
            self.stream.codec_context.time_base = Fraction(1, 1000)
            self.stream.codec_context.bit_rate = 3_000_000
            self.stream.codec_context.open()
            self.encoder = enc
            break
        else:
            raise RuntimeError("no video encoder could be used")
        self.last = -1

    def add(self, img: np.ndarray, t: float) -> None:
        import av

        frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(img[:self.h, :self.w]), format="bgr24")
        pts = max(int(round(t * 1000)), self.last + 1)
        frame.pts, frame.time_base, self.last = pts, Fraction(1, 1000), pts
        for p in self.stream.encode(frame):
            self.container.mux(p)

    def close(self) -> None:
        for p in self.stream.encode():
            self.container.mux(p)
        self.container.close()


def _text(img, text, org, scale=0.6, colour=(255, 255, 255), thick=1, outline=True):  # noqa: ANN001, ANN202
    if outline:  # (over the picture; not on the dark background)
        cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thick, cv2.LINE_AA)


def states(tracks, k: int) -> dict[str, np.ndarray]:  # noqa: ANN001
    """Per rule, per tracks row: 1 immobile, 0 moving, -1 not found."""
    out = {}
    for short, _, signal, thr in RULES:
        imm = immobility(tracks, ImmobilityRule(signal=signal, threshold=thr), k)
        if imm.rule.signal != signal:
            raise SystemExit(f"these tracks lack {signal!r}: track again")
        out[short] = np.where(imm.known, imm.immobile.astype(int), -1)
    return out


def colour(v: int) -> tuple[int, int, int]:
    return IMMOBILE if v == 1 else MOVING if v == 0 else LOST


def render(video: Path, tracks, k: int, box: np.ndarray, window: tuple[float, float], name: str, out_path: Path,  # noqa: ANN001
           title: str, references: dict[str, np.ndarray] | None = None, panel_refs: tuple[str, ...] = (),
           lead_s: float = 2.0) -> dict:
    """One mouse: its compartment once per reference panel and rule, framed in each verdict, with strips."""
    references = references or {}
    rules = states(tracks, k)
    t = tracks.time_s
    w0, w1 = window
    inside = (t >= w0) & (t < w1)
    dt = np.diff(t, append=t[-1] + np.median(np.diff(t)))
    lanes = {**{r: references[r] for r in references}, **rules}
    panels = [*panel_refs, *rules]
    x0, y0 = int(max(box[:, 0].min(), 0)), int(max(box[:, 1].min(), 0))
    x1, y1 = int(box[:, 0].max()), int(box[:, 1].max())
    pw = int(round((x1 - x0) * PANEL_H / (y1 - y0)))
    pw = max(pw, 210)
    width = len(panels) * (pw + 2 * BORDER) + (len(panels) + 1) * 8
    head = 70
    strip_top = head + PANEL_H + 2 * BORDER + 34
    height = strip_top + len(lanes) * (LANE_H + 4) + 40
    width = max(width, 760)
    # the strips' background: each lane coloured over the window, computed once
    sx0, sx1 = LABEL_W, width - 12
    span = np.linspace(w0, w1, sx1 - sx0)
    strips = np.full((height - strip_top, width, 3), 30, np.uint8)
    for j, (lane, vals) in enumerate(lanes.items()):
        rows = np.clip(np.searchsorted(t, span, side="right") - 1, 0, len(t) - 1)
        y = j * (LANE_H + 4) + 4
        for xi, r in enumerate(rows):
            strips[y:y + LANE_H, sx0 + xi] = colour(int(vals[r])) if vals[r] != -2 else OUTSIDE
        _text(strips, lane, (6, y + 14), 0.45, outline=False)
    totals = {lane: float(dt[inside & (vals == 1)].sum()) for lane, vals in lanes.items()}
    so_far = {lane: np.cumsum(np.where(inside & (vals == 1), dt, 0.0)) for lane, vals in lanes.items()}
    first = max(0, int(np.searchsorted(t, w0 - lead_s)))
    last = min(len(t) - 1, int(np.searchsorted(t, w1)))
    if LIMIT_S:
        last = min(last, int(np.searchsorted(t, t[first] + LIMIT_S)))
    with VideoReader(video) as reader:
        index = reader.index
        rate = Fraction(index.nominal_fps).limit_denominator(1001) if index.nominal_fps else Fraction(30)
        writer = Writer(out_path, width, height, rate)
        row_of = {int(f): r for r, f in enumerate(tracks.frame)}
        f_first, f_last = int(tracks.frame[first]), int(tracks.frame[last])
        for fno, img in reader.frames(f_first, f_last + 1, fmt="bgr"):
            r = row_of.get(fno)
            if r is None:
                continue
            canvas = np.full((height, width, 3), 24, np.uint8)
            crop = cv2.resize(img[y0:y1, x0:x1], (pw, PANEL_H), interpolation=cv2.INTER_AREA)
            now_in = w0 <= t[r] < w1
            _text(canvas, title, (10, 24), 0.6, outline=False)
            _text(canvas, f"{name}   video time {t[r]:.1f} s   window {w0:.1f}-{w1:.1f} s"
                  + ("" if now_in else "   (outside the window)"), (10, 50), 0.5, (210, 210, 210), outline=False)
            for j, lane in enumerate(panels):
                v = int(lanes[lane][r])
                px = 8 + j * (pw + 2 * BORDER + 8)
                c = colour(v) if (now_in and v != -2) else OUTSIDE
                canvas[head:head + PANEL_H + 2 * BORDER, px:px + pw + 2 * BORDER] = c
                canvas[head + BORDER:head + BORDER + PANEL_H, px + BORDER:px + BORDER + pw] = crop
                word = "" if not now_in else "IMMOBILE" if v == 1 else "MOVING" if v == 0 else "not found"
                _text(canvas, lane, (px + 4, head + PANEL_H + 2 * BORDER + 16), 0.48, outline=False)
                _text(canvas, word, (px + BORDER + 6, head + BORDER + 22), 0.6, c if now_in else (200, 200, 200), 2)
                _text(canvas, f"{so_far[lane][r]:.0f} / {totals[lane]:.0f} s", (px + BORDER + 6,
                      head + BORDER + PANEL_H - 10), 0.5)
                if panel_refs and lane not in panel_refs and now_in:
                    ref = int(lanes[panel_refs[0]][r])
                    if ref in (0, 1) and v in (0, 1) and v != ref:
                        _text(canvas, "differs from person", (px + BORDER + 6, head + BORDER + 46), 0.48,
                              (80, 80, 255), 1)
            canvas[strip_top:] = strips
            if now_in:
                cx = sx0 + int((t[r] - w0) / (w1 - w0) * (sx1 - sx0))
                canvas[strip_top:height - 30, max(cx - 1, 0):cx + 1] = (255, 255, 255)
            _text(canvas, "blue: immobile   orange: moving   grey: not found   (immobile so far / in the whole window)",
                  (10, height - 12), 0.45, (200, 200, 200), outline=False)
            writer.add(canvas, float(t[r] - t[first]))
        writer.close()
    return {"video": out_path.name, "encoder": writer.encoder, "immobile_s": {k_: round(v, 1) for k_, v in totals.items()}}


def run_imoss(mice: list[str] | None) -> list[dict]:
    import tst_imoss as im

    session = "TST2"
    tracks = load_tracks(im.OUT / f"{session}_tracks.h5")
    labels = json.loads((im.DATA / "labels.json").read_text())
    cam = im.camera_times(session)
    arena = im.compartments()
    done = []
    for k, m in enumerate(im.mice(session)):
        if mice and m not in mice:
            continue
        lf = labels["frames"][m]
        person = np.full(tracks.n_frames, -2)
        frames = np.asarray(lf["frame"])
        ok = frames < tracks.n_frames
        person[frames[ok]] = np.asarray(lf["immobile"], int)[ok]
        rows = frames[ok]
        window = (float(tracks.time_s[rows[0]]), float(tracks.time_s[rows[-1]]) + 1 / 30)
        tg, g = im.load_cell(session, m)
        st, simm = im.sensor_immobile(tg, g, im.sensor_start(tg, g))
        c = cam[:tracks.n_frames]
        j = np.clip(np.searchsorted(st, c, side="right") - 1, 0, len(st) - 1)
        sensor = np.where((c >= st[0]) & (c <= st[-1]), simm[j].astype(int), -2)
        if len(sensor) < tracks.n_frames:
            sensor = np.r_[sensor, np.full(tracks.n_frames - len(sensor), -2)]
        box = arena.zones[f"compartment_{k + 1}"]
        info = render(im.video(session), tracks, k, box, window, f"iMOSS {session} {m}",
                      OUT / f"imoss_{session}_{m}.mp4",
                      "iMOSS (another lab), scored frame by frame by a person; a load cell under the mouse",
                      references={"Person": person, "Load cell": sensor}, panel_refs=("Person",))
        print(info, flush=True)
        done.append(info)
    return done


def run_owner(videos: list[int] | None, mice: list[str] | None) -> list[dict]:
    import tst_real as tr

    done = []
    for n, video in enumerate(tr.VIDEOS, start=1):
        if videos and n not in videos:
            continue
        tracks = load_tracks(ROOT / "eval/out/tst_t4" / f"{video.stem}_tracks.h5")
        arena = tr.owner_compartments(video)
        names = tr.animals(video)
        for k, name in enumerate(names):
            if mice and name not in mice:
                continue
            start = tracks.attrs["trial_starts_s"][k]
            if start is None:
                continue
            window = (float(start), min(float(start) + 360.0, float(tracks.time_s[-1])))
            presence = (tracks.attrs.get("presence_starts_s") or tracks.attrs["trial_starts_s"])[k]
            lead = max(2.0, float(start) - float(presence) + 2.0)
            box = arena.zones[f"compartment_{k + 1}"]
            info = render(video, tracks, k, box, window, name, OUT / f"owner_{name}.mp4",
                          "Owner's tail suspension: the three rules (no person's scoring)", lead_s=lead)
            print(info, flush=True)
            done.append(info)
    return done


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["imoss", "owner"])
    ap.add_argument("--mice", default="", help="comma-separated names (all when empty)")
    ap.add_argument("--video", default="", help="owner: comma-separated video numbers 1-3 (all when empty)")
    ap.add_argument("--limit", type=float, default=0.0, help="only this many seconds per video (a quick look)")
    args = ap.parse_args()
    global LIMIT_S
    LIMIT_S = args.limit
    mice = [m for m in args.mice.split(",") if m] or None
    if args.which == "imoss":
        done = run_imoss(mice)
    else:
        done = run_owner([int(v) for v in args.video.split(",") if v] or None, mice)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"made_{args.which}.json").write_text(json.dumps(done, indent=1))


if __name__ == "__main__":
    main()
