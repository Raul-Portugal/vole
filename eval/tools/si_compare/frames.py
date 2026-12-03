"""Choose the frames to label on the owner's social videos and draw the labelling sheets.

    uv run python eval/tools/si_compare/frames.py choose FOLDER     # writes eval/results/si_compare/frames.json
    uv run python eval/tools/si_compare/frames.py sheets FOLDER     # crops with a pixel grid, eval/out/si_compare/sheets/
    uv run python eval/tools/si_compare/frames.py check FOLDER      # the same crops with the labels drawn on

Frames: per video 20 for training and 8 held out for scoring every tool, about a third with the two mice within
1.2 body lengths of each other (touching or nearly), the rest spread over the test; held-out frames at least 5 s
from any training frame. Positions for the crops come from a Vole run of the same videos (session 30's track files,
``--tracks``); they only place the crop, nothing is labelled from them.

Labels (``eval/results/si_compare/labels.txt``) are typed by eye from the sheets, in crop pixels (the grid's
numbers), one line per animal:  ``CROP_ID  nose x,y  le x,y  re x,y  tb x,y`` with ``-`` for a point not seen.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
RES = REPO / "eval" / "results" / "si_compare"
OUT = REPO / "eval" / "out" / "si_compare"
TRACKS = REPO / "eval" / "out" / "si_app_gpu3" / "results" / "vole_files" / "tracks"
POINTS = ["nose", "left_ear", "right_ear", "tail_base"]
SHORT = {"nose": "nose", "le": "left_ear", "re": "right_ear", "tb": "tail_base"}
N_TRAIN, N_TEST, CLOSE_SHARE, CLOSE_L = 27, 8, 0.35, 1.2


def videos(folder: Path) -> list[Path]:
    return sorted(folder.glob("SI_Test_*.mp4"))


def vole_tracks(video: Path):
    from vole.tracks.io import load_tracks

    p = next(TRACKS.glob(f"*_{video.stem}/run_*/{video.stem}_tracks.h5"))
    return load_tracks(p)


def choose(folder: Path, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    out = {"seed": seed, "videos": {}}
    for v in videos(folder):
        t = vole_tracks(v)
        c = t.position[:, :, t.keypoint_index("body_centre")]
        both = np.isfinite(c).all((1, 2))
        start = int(np.searchsorted(t.time_s, float(t.attrs.get("trial_start_s", 0)) + 1.0))
        both[:start] = False
        d = np.linalg.norm(c[:, 0] - c[:, 1], axis=1)
        length = float(np.nanmedian(t.length))
        close = both & (d < CLOSE_L * length)
        apart = both & ~close
        picked: dict[str, list[int]] = {"train": [], "test": []}

        def pick(mask: np.ndarray, n: int, taken: list[int], away: list[int]) -> list[int]:
            idx = np.flatnonzero(mask)
            # spread over time: one per equal stretch of the candidates
            chosen = []
            for part in np.array_split(idx, n):
                part = [i for i in part if all(abs(i - j) > 150 for j in away + taken + chosen)]
                if part:
                    chosen.append(int(rng.choice(part)))
            return chosen

        n_close_te = round(N_TEST * CLOSE_SHARE)
        picked["test"] = pick(close, n_close_te, [], []) + pick(apart, N_TEST - n_close_te, [], [])
        n_close_tr = round(N_TRAIN * CLOSE_SHARE)
        tr = pick(close, n_close_tr, [], [])
        tr += pick(apart, N_TRAIN - n_close_tr, tr, [])
        picked["train"] = [i for i in tr if all(abs(i - j) > 150 for j in picked["test"])]
        out["videos"][v.name] = {
            "length_px": length,
            "frames": {s: sorted(int(t.frame[i]) for i in picked[s]) for s in picked},
            "close": sorted(int(t.frame[i]) for i in np.flatnonzero(close) if i in picked["train"] + picked["test"]),
            "centres": {int(t.frame[i]): c[i].round(1).tolist() for i in picked["train"] + picked["test"]},
        }
        print(v.name, {s: len(x) for s, x in picked.items()}, "close", len(out["videos"][v.name]["close"]))
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "frames.json").write_text(json.dumps(out, indent=1))
    return out


def read_frame(video: Path, frame: int) -> np.ndarray:
    from vole.video import VideoReader

    with VideoReader(video) as r:
        return r.read(frame, fmt="bgr")


def crops(sel: dict) -> list[dict]:
    """Every crop to label: id, video, frame, split, origin (x0, y0), side in pixels."""
    out = []
    for vi, (name, v) in enumerate(sel["videos"].items()):
        for split in ("train", "test"):
            for f in v["frames"][split]:
                c = np.array(v["centres"][str(f)] if str(f) in v["centres"] else v["centres"][f])
                if f in v["close"]:
                    mid = c.mean(0)
                    side = int(max(210, np.linalg.norm(c[0] - c[1]) + 170))
                    out.append({"id": f"{vi + 1}-{f}-p", "video": name, "frame": f, "split": split,
                                "x0": int(mid[0] - side / 2), "y0": int(mid[1] - side / 2), "side": side, "n": 2})
                else:
                    for a in range(2):
                        side = 190
                        out.append({"id": f"{vi + 1}-{f}-{'ab'[a]}", "video": name, "frame": f, "split": split,
                                    "x0": int(c[a][0] - side / 2), "y0": int(c[a][1] - side / 2), "side": side,
                                    "n": 1})
    return out


PAD = 30


def draw_crop(img: np.ndarray, cr: dict, marks: list[dict] | None = None) -> np.ndarray:
    """The crop at 2.6x (pairs: up to 900 px), a line every 10 crop pixels, red every 50, numbered every 10."""
    h, w = img.shape[:2]
    s, x0, y0 = cr["side"], cr["x0"], cr["y0"]
    canvas = np.full((s, s, 3), 255, np.uint8)
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x0 + s, w), min(y0 + s, h)
    canvas[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    k = min(2.6, 900 / s)
    disp = int(round(s * k))
    big = cv2.resize(canvas, (disp, disp), interpolation=cv2.INTER_CUBIC)
    # stretch contrast so dark ears and nose stand out on a black mouse
    big = cv2.convertScaleAbs(big, alpha=1.4, beta=-25)
    out = np.full((disp + 2 * PAD, disp + 2 * PAD, 3), 255, np.uint8)
    out[PAD:PAD + disp, PAD:PAD + disp] = big
    for g in range(0, s + 1, 10):
        p = int(round(g * k)) + PAD
        red = g % 50 == 0
        col = (0, 0, 230) if red else (170, 170, 170)
        if red:
            cv2.line(out, (p, PAD), (p, PAD + disp), col, 1, cv2.LINE_AA)
            cv2.line(out, (PAD, p), (PAD + disp, p), col, 1, cv2.LINE_AA)
        else:
            out[PAD:PAD + disp:3, p] = col
            out[p, PAD:PAD + disp:3] = col
        fs = 0.32
        cv2.putText(out, str(g), (p - 7, PAD - 8), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(out, str(g), (p - 7, PAD + disp + 18), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(out, str(g), (1, p + 4), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(out, str(g), (PAD + disp + 3, p + 4), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 1, cv2.LINE_AA)
    cols = {"nose": (0, 0, 255), "left_ear": (0, 200, 0), "right_ear": (255, 0, 255), "tail_base": (255, 128, 0)}
    for j, m in enumerate(marks or []):
        for name, xy in m["points"].items():
            if xy is None:
                continue
            p = (int(round(xy[0] * k)) + PAD, int(round(xy[1] * k)) + PAD)
            cv2.circle(out, p, 4, cols[name], 1, cv2.LINE_AA)
            tag = {"nose": "n", "left_ear": "L", "right_ear": "R", "tail_base": "t"}[name] + str(j + 1)
            cv2.putText(out, tag, (p[0] + 5, p[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, cols[name], 1, cv2.LINE_AA)
    cv2.putText(out, cr["id"], (PAD + 4, PAD + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return out


def parse_labels(path: Path) -> dict[str, list[dict]]:
    """{crop id: [{points: {name: (x, y) | None}}]} from the typed file (crop pixels)."""
    out: dict[str, list[dict]] = {}
    for line in path.read_text().splitlines():
        line = line.split("#")[0].strip()
        if not line:
            continue
        parts = line.split()
        cid, rest = parts[0], parts[1:]
        pts: dict[str, tuple[float, float] | None] = {}
        for i in range(0, len(rest), 2):
            key, val = rest[i], rest[i + 1]
            pts[SHORT[key]] = None if val == "-" else tuple(float(x) for x in val.split(","))
        out.setdefault(cid, []).append({"points": {p: pts.get(p) for p in POINTS}})
    return out


def sheets(folder: Path, check: bool = False, only: str | None = None) -> None:
    sel = json.loads((RES / "frames.json").read_text())
    labels = parse_labels(RES / "labels.txt") if check and (RES / "labels.txt").exists() else {}
    cs = crops(sel)
    if only:
        cs = [c for c in cs if c["id"].startswith(only)]
    d = OUT / ("check" if check else "sheets")
    d.mkdir(parents=True, exist_ok=True)
    cache: dict = {}
    tiles = []
    for cr in cs:
        key = (cr["video"], cr["frame"])
        if key not in cache:
            cache.clear()
            cache[key] = read_frame(folder / cr["video"], cr["frame"])
        tiles.append(draw_crop(cache[key], cr, labels.get(cr["id"]) if check else None))
    # a pair crop alone; single crops two per sheet
    sheet, n = [], 0
    def flush() -> None:
        nonlocal sheet, n
        if not sheet:
            return
        hh = max(t.shape[0] for t in sheet)
        row = [np.pad(t, ((0, hh - t.shape[0]), (0, 0), (0, 0)), constant_values=255) for t in sheet]
        cv2.imwrite(str(d / f"sheet_{n:03d}.png"), np.hstack(row))
        names.append([c["id"] for c in sheet_ids])
        sheet, n = [], n + 1
    names: list = []
    sheet_ids: list = []
    for cr, tile in zip(cs, tiles, strict=False):
        if cr["n"] == 2 or len(sheet) == 2:
            flush()
            sheet_ids = []
        sheet.append(tile)
        sheet_ids.append(cr)
        if cr["n"] == 2:
            flush()
            sheet_ids = []
    flush()
    (d / "sheets.json").write_text(json.dumps(names, indent=0))
    (d / "index.json").write_text(json.dumps([c["id"] for c in cs]))
    print(len(cs), "crops,", len(names), "sheets in", d)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["choose", "sheets", "check"])
    ap.add_argument("folder", type=Path)
    ap.add_argument("--only")
    a = ap.parse_args()
    if a.what == "choose":
        choose(a.folder)
    else:
        sheets(a.folder, a.what == "check", a.only)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
