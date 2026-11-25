"""Pseudo-labelled frames from the Bohacek lab's own DeepLabCut output (docs/PARITY.md, P1).

    uv run python eval/tools/parity/pseudo.py --set 11235068 [--per-video 12] [--limit N]

The Bohacek lab (ETH Zurich) released, under CC BY 4.0, top-view videos of hundreds of mice in several apparatus
together with the 13 points their own DeepLabCut networks (trained on their hand labels) found in every frame
(Zenodo 11235068: light/dark box, fear-conditioning box, marble burying; 8186065: open field, stress models;
8188683: open field, yohimbine). Their points become training labels where their network was sure:

* a frame qualifies when every body point (nose to tail base, ears, sides, hips) has likelihood >= ``--min-like``
  and the nose-to-tail-base length is within 25% of the recording's median (no stretched or folded mistakes);
* from those, ``--per-video`` frames are chosen far apart in posture (farthest-point sampling on the pose
  aligned to the body axis) and at least 2 s apart in time;
* the tail centre and tip are kept only where their own likelihood passes;
* frames are read with Vole's exact video reader (frame numbers in presentation order, as DeepLabCut's
  sequential reading counts them) and saved as grey PNG under ``eval/data/pseudo/bohacek_<set>/``, with a
  ``labels.json`` (Vole label-store format, ``corpus.POINTS``) and a check sheet of the first frames.

Videos are taken out of the set's ``Videos.zip`` one at a time and deleted after use.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from corpus import MAPS, POINTS, SKELETON  # noqa: E402

BODY = ["nose", "headcentre", "neck", "earl", "earr", "bodycentre", "bcl", "bcr", "hipl", "hipr", "tailbase"]
TAIL = ["tailcentre", "tailtip"]


def read_dlc_output(text: str) -> tuple[dict[str, np.ndarray], int]:
    """{point: (frames, 3) x, y, likelihood} from a DeepLabCut results CSV."""
    rows = list(csv.reader(io.StringIO(text)))
    head = {r[0].strip(): r for r in rows[:4] if r}
    parts, coords = head["bodyparts"], head["coords"]
    data = np.array([[float(v) if v else np.nan for v in r[1:]] for r in rows[3:] if len(r) > 1], np.float64)
    out: dict[str, np.ndarray] = {}
    for c in range(1, len(parts)):
        out.setdefault(parts[c], np.zeros((len(data), 3)))[:, "x y likelihood".split().index(coords[c])] = data[:, c - 1]
    return out, len(data)


def choose_frames(pts: dict[str, np.ndarray], n: int, fps: float, min_like: float, seed: int = 0) -> list[int]:
    like = np.stack([pts[p][:, 2] for p in BODY], 1)
    nose, tail = pts["nose"][:, :2], pts["tailbase"][:, :2]
    length = np.linalg.norm(nose - tail, axis=1)
    ok = (like >= min_like).all(1)
    if ok.sum() < n:
        return []
    med = np.median(length[ok])
    ok &= np.abs(length / med - 1) < 0.25
    cand = np.flatnonzero(ok)
    if len(cand) < n:
        return []
    # pose aligned to the body axis, in body lengths
    axis = (nose - tail)[cand] / length[cand, None]
    centre = (nose + tail)[cand] / 2
    feats = []
    for p in BODY:
        d = pts[p][cand, :2] - centre
        feats.append(np.stack([(d * axis).sum(1), d[:, 0] * -axis[:, 1] + d[:, 1] * axis[:, 0]], 1) / length[cand, None])
    f = np.concatenate(feats, 1)
    rng = np.random.default_rng(seed)
    chosen = [int(rng.integers(len(cand)))]
    dist = np.linalg.norm(f - f[chosen[0]], axis=1)
    gap = 2.0 * fps
    while len(chosen) < n:
        far = np.abs(cand[:, None] - cand[chosen][None]).min(1) >= gap
        score = np.where(far, dist, -1)
        j = int(score.argmax())
        if score[j] < 0:
            break
        chosen.append(j)
        dist = np.minimum(dist, np.linalg.norm(f - f[j], axis=1))
    return sorted(int(cand[j]) for j in chosen)


def labels_for(pts: dict[str, np.ndarray], i: int, min_like: float) -> np.ndarray:
    m = MAPS["bohacek"]
    xy = np.full((len(POINTS), 2), np.nan, np.float32)
    for p in BODY + TAIL:
        if p in pts and pts[p][i, 2] >= min_like:
            xy[POINTS.index(m[p])] = pts[p][i, :2]
    return xy


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, help="Zenodo record: 11235068, 8186065 or 8188683")
    ap.add_argument("--per-video", type=int, default=12)
    ap.add_argument("--min-like", type=float, default=0.95)
    ap.add_argument("--limit", type=int, default=0, help="first N recordings only (a trial)")
    a = ap.parse_args()
    import cv2

    from vole.pose.labels import LabelledFrame, LabelStore
    from vole.video.reader import VideoReader

    src = REPO / "eval" / "data" / f"bohacek_{a.set}"
    out = REPO / "eval" / "data" / "pseudo" / f"bohacek_{a.set}"
    out.mkdir(parents=True, exist_ok=True)
    data = zipfile.ZipFile(src / "data.zip")
    videos = zipfile.ZipFile(src / "Videos.zip")
    vids = {Path(n).name.lower(): n for n in videos.namelist() if n.lower().endswith((".mp4", ".avi", ".mpg", ".mov"))}
    csvs = [n for n in data.namelist() if n.lower().endswith(".csv")]
    done = out / "labels.json"
    store = LabelStore.load(done) if done.exists() else LabelStore(SKELETON, [])
    seen = {f.group for f in store.frames}
    report = {"set": a.set, "recordings": 0, "no_video": [], "too_few_sure_frames": [], "frames": 0}
    for k, name in enumerate(sorted(csvs)):
        if a.limit and k >= a.limit:
            break
        stem = Path(name).name.split("DLC_")[0].split("DeepCut_")[0]
        group = f"bohacek_{a.set}:{stem}"
        if group in seen:
            continue
        vid = next((vids[v] for v in vids if Path(v).stem.lower() == stem.lower()), None)
        if vid is None:
            report["no_video"].append(stem)
            continue
        pts, n_rows = read_dlc_output(data.read(name).decode("utf-8", errors="replace"))
        with tempfile.TemporaryDirectory() as td:
            vpath = Path(td) / Path(vid).name
            with videos.open(vid) as fin, open(vpath, "wb") as fout:
                while chunk := fin.read(1 << 22):
                    fout.write(chunk)
            with VideoReader(str(vpath)) as r:
                ts = r.index.time_s
                fps = (r.n_frames - 1) / max(float(ts[-1]), 1e-6) if r.n_frames > 1 else 25.0
                if abs(r.n_frames - n_rows) > 2:
                    report.setdefault("frame_count_mismatch", []).append([stem, r.n_frames, n_rows])
                    continue
                frames = choose_frames(pts, a.per_video, fps, a.min_like, seed=k)
                if not frames:
                    report["too_few_sure_frames"].append(stem)
                    continue
                for i in frames:
                    img = r.read(i, fmt="gray")
                    png = out / f"{stem}_{i:06d}.png"
                    cv2.imwrite(str(png), img)
                    store.frames.append(LabelledFrame(labels_for(pts, i, a.min_like), image=str(png), group=group,
                                                      animal="mouse"))
        report["recordings"] += 1
        report["frames"] = len(store.frames)
        if report["recordings"] % 10 == 0:
            store.save(done)
            print(f"{report['recordings']} recordings, {len(store.frames)} frames", flush=True)
    store.save(done)
    (out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({k: (v if not isinstance(v, list) else len(v)) for k, v in report.items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
