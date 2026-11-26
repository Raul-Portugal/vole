"""D-bar 3: do syllable changes fall where the movement changes? (docs/PARITY.md)

    uv run python eval/tools/parity/syllable_boundaries.py DIR [DIR ...]

Each DIR holds per-video syllable files as ``kpms_sturman.py score --dir`` reads them (Vole's syllables, one row per
video frame; keypoint-MoSeq's, one row per DeepLabCut row). keypoint-MoSeq's own check used accelerometers; with
only points, the movement-change score per frame is (each part z-scored per video, then summed):

* how much the body-aligned pose's velocity changes (second difference of the 11 points after removing position
  and heading, smoothed over 3 frames), and
* how much the turning speed changes (second difference of the heading).

Reported per DIR: the score averaged around syllable changes (from -1 s to +1 s), its peak near the change
(within 0.12 s) minus the level 0.5-1 s away (z units), and the same for changes moved to random places in the same video
(as many changes, same lengths between them shuffled): a boundary that knows nothing gives a difference near 0.
Also the share of changes within 0.12 s of a local peak of the score, against the shuffled changes. Frames
where any point's likelihood is under 0.5 are left out. Writes ``eval/results/parity/syllable_boundaries.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "eval" / "tools"))
sys.path.insert(0, str(HERE))

from kpms_sturman import BODY  # noqa: E402
from pseudo import read_dlc_output  # noqa: E402
from syllables_sturman import frame_rows  # noqa: E402

FPS = 25.0
WIN = 25  # frames each side (1 s)
NEAR = 3  # frames (0.12 s)


def _smooth(x: np.ndarray, k: int = 3) -> np.ndarray:
    w = np.ones(k) / k
    return np.apply_along_axis(lambda v: np.convolve(v, w, mode="same"), 0, x)


def _z(x: np.ndarray, ok: np.ndarray) -> np.ndarray:
    m, s = np.nanmean(x[ok]), np.nanstd(x[ok])
    return (x - m) / (s if s > 0 else 1.0)


def change_score(vid: str) -> tuple[np.ndarray, np.ndarray]:
    """Per video frame: movement-change score and whether the frame is usable."""
    names = BODY.split(",")
    pts, n = read_dlc_output((REPO / "eval" / "data" / "sturman_dlc" / "OFT" / f"{vid}.csv")
                             .read_text(encoding="utf-8", errors="replace"))
    _, rows = frame_rows(vid)
    rows = np.clip(rows, 0, n - 1)
    p = np.stack([pts[q][rows, :2] for q in names], 1)  # (T, K, 2)
    like = np.stack([pts[q][rows, 2] for q in names], 1)
    ok = (like >= 0.5).all(1)
    front = p[:, [names.index("nose"), names.index("headcentre")]].mean(1)
    back = p[:, names.index("tailbase")]
    ax = front - back
    heading = np.unwrap(np.arctan2(ax[:, 1], ax[:, 0]))
    c, s = np.cos(-heading), np.sin(-heading)
    centred = p - p.mean(1, keepdims=True)
    ego = np.stack([centred[..., 0] * c[:, None] - centred[..., 1] * s[:, None],
                    centred[..., 0] * s[:, None] + centred[..., 1] * c[:, None]], -1).reshape(len(p), -1)
    ego = _smooth(ego)
    acc = np.zeros(len(p))
    acc[1:-1] = np.linalg.norm(ego[2:] - 2 * ego[1:-1] + ego[:-2], axis=1)
    turn = np.zeros(len(p))
    hs = _smooth(heading[:, None])[:, 0]
    turn[1:-1] = np.abs(hs[2:] - 2 * hs[1:-1] + hs[:-2])
    bad = ~ok
    bad = bad | np.r_[False, bad[:-1]] | np.r_[bad[1:], False]  # differences touching a bad frame
    score = _z(acc, ~bad) + _z(turn, ~bad)
    score[bad] = np.nan
    return score, ~bad


def labels_per_frame(d: Path, vid: str, n_frames: int) -> np.ndarray:
    z = np.loadtxt(d / f"{vid}.csv", delimiter=",", skiprows=1, dtype=int)[:, 1]
    if len(z) != n_frames:
        _, rows = frame_rows(vid)
        z = np.where((rows >= 0) & (rows < len(z)), z[np.clip(rows, 0, len(z) - 1)], -1)
    return z


def changes(z: np.ndarray, usable: np.ndarray) -> np.ndarray:
    t = np.flatnonzero(np.diff(z) != 0) + 1
    t = t[(z[t] >= 0) & (z[t - 1] >= 0)]
    return t[(t > WIN) & (t < len(z) - WIN - 1) & usable[t]]


def shuffled(z: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Same syllable lengths in a random order: as many changes, nothing to do with the movement."""
    t = np.flatnonzero(np.diff(z) != 0) + 1
    lens = np.diff(np.r_[0, t, len(z)])
    rng.shuffle(lens)
    return np.cumsum(lens)[:-1]


def triggered(score: np.ndarray, ts: np.ndarray) -> np.ndarray:
    return np.array([score[t - WIN:t + WIN + 1] for t in ts]) if len(ts) else np.zeros((0, 2 * WIN + 1))


def summary(stack: np.ndarray, peaks: np.ndarray, ts_all: list[tuple[np.ndarray, np.ndarray]]) -> dict:
    m = np.nanmean(stack, 0)
    lag = np.arange(-WIN, WIN + 1)
    near = np.abs(lag) <= NEAR
    far = np.abs(lag) >= 12
    hit = []
    for ts, pk in ts_all:
        if len(ts) and len(pk):
            d = np.abs(ts[:, None] - pk[None]).min(1)
            hit.append(d <= NEAR)
    hit = np.concatenate(hit) if hit else np.zeros(0, bool)
    return {"changes": int(len(stack)), "peak_over_far": round(float(np.nanmax(m[near]) - np.nanmean(m[far])), 3),
            "near_a_peak_share": round(float(hit.mean()), 3) if len(hit) else None,
            "mean_curve": [round(float(v), 3) for v in m]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from behaviour_sturman import load_labels

    vids = sorted(load_labels("oft"))
    scores = {v: change_score(v) for v in vids}
    out = {"fps": FPS, "window_s": WIN / FPS, "near_s": NEAR / FPS,
           "score": "z(change of body-aligned pose velocity) + z(change of turning speed), 3-frame smoothing",
           "results": {}}
    for d in map(Path, a.dirs):
        rng = np.random.default_rng(a.seed)
        real, fake, real_ts, fake_ts = [], [], [], []
        for v in vids:
            score, usable = scores[v]
            sc = np.nan_to_num(score, nan=-np.inf)
            peaks = np.flatnonzero((sc[1:-1] > sc[:-2]) & (sc[1:-1] >= sc[2:]) & (sc[1:-1] > 0.5)) + 1
            z = labels_per_frame(d, v, len(score))
            t = changes(z, usable)
            f = shuffled(z, rng)
            f = f[(f > WIN) & (f < len(z) - WIN - 1) & usable[f]]
            real.append(triggered(score, t))
            fake.append(triggered(score, f))
            real_ts.append((t, peaks))
            fake_ts.append((f, peaks))
        summ = json.loads((d / "summary.json").read_text(encoding="utf-8"))
        r = {"tool": summ.get("tool"), "median_duration_s": summ.get("median_duration_s"),
             "syllable_changes": summary(np.concatenate(real), None, real_ts),
             "shuffled_changes": summary(np.concatenate(fake), None, fake_ts)}
        out["results"][d.name] = r
        print(f"{d.name:28s} {r['tool']:26s} median {r['median_duration_s']} s  "
              f"peak-far {r['syllable_changes']['peak_over_far']} (shuffled {r['shuffled_changes']['peak_over_far']})  "
              f"near a peak {r['syllable_changes']['near_a_peak_share']} "
              f"(shuffled {r['shuffled_changes']['near_a_peak_share']})", flush=True)
    dest = REPO / "eval" / "results" / "parity" / "syllable_boundaries.json"
    dest.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
