"""Head and tail on real consecutive frames: Vole's nose and tail base against DeepLabCut's, every frame of
Sturman et al. (2020)'s 20 open-field and 24 plus-maze videos (CC BY 4.0; DeepLabCut trained by that lab on
these set-ups: a strong reference, not ground truth).

    uv run python eval/tools/head_tail_sturman.py --tracks-oft DIR --tracks-epm DIR [--out FILE]

The track files are those `eval/tools/sturman_dlc.py` writes (``<video>.vole-tracks.nc``). Counted on frames
where DeepLabCut is sure (likelihood > 0.9) of both its nose and tail base, they are at least a third of a
body length apart (not a mouse seen end-on), and Vole has both ends:

* ``swapped_share``: frames where Vole's two ends lie nearer DeepLabCut's the other way round.
* ``episodes_per_min``: stretches of swapped frames per minute of video; ``short_per_min`` those under 1 s
  (the quick back-and-forth the owner saw), ``long_per_min`` those of 1 s or more.
* ``flicker_per_min``: Vole's own heading reversing (by more than 150 degrees) between neighbouring frames and
  back within 1 s, per minute; needs no reference.
* the same swapped share where Vole's outline was round (length under 1.6 widths: rearing, grooming, curled)
  and elongated.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sturman_dlc import DLC, best_shift, read_dlc  # noqa: E402

from vole.app.stretches import runs  # noqa: E402
from vole.tracks import load_tracks  # noqa: E402


def one(track_file: Path, dlc_file: Path) -> dict:
    vole = load_tracks(track_file)
    dlc = read_dlc(dlc_file)
    shift, _ = best_shift(vole, dlc)
    rows = vole.frame - shift
    ok_row = (rows >= 0) & (rows < len(dlc["nose"]))
    dn = np.full((len(rows), 3), np.nan)
    dt = np.full((len(rows), 3), np.nan)
    dn[ok_row], dt[ok_row] = dlc["nose"][rows[ok_row]], dlc["tailbase"][rows[ok_row]]
    vn, vt = vole.point("nose"), vole.point("tail_base")
    length = np.nanmedian(np.hypot(*(dn[:, :2] - dt[:, :2]).T)[(dn[:, 2] > 0.9) & (dt[:, 2] > 0.9)])
    sure = (dn[:, 2] > 0.9) & (dt[:, 2] > 0.9) & (np.hypot(*(dn[:, :2] - dt[:, :2]).T) > length / 3)
    have = np.isfinite(vn[:, 0]) & np.isfinite(vt[:, 0])
    use = sure & have
    straight = np.hypot(*(vn - dn[:, :2]).T) + np.hypot(*(vt - dt[:, :2]).T)
    crossed = np.hypot(*(vn - dt[:, :2]).T) + np.hypot(*(vt - dn[:, :2]).T)
    swapped = use & (crossed < straight)
    t = vole.time_s
    minutes = float(t[-1] - t[0]) / 60.0
    eps = [(a, b) for a, b in runs(swapped)]
    dur = np.array([t[b] - t[a] + (t[1] - t[0]) for a, b in eps]) if eps else np.zeros(0)
    # flicker from Vole alone: the heading turns round between neighbouring frames and back within 1 s
    heading = np.arctan2(*(vn - vt).T[::-1])
    turn = np.abs(np.angle(np.exp(1j * np.diff(heading))))
    flips = np.flatnonzero(np.isfinite(turn) & (turn > np.radians(150)))
    flick = 0
    k = 0
    while k < len(flips) - 1:
        if t[flips[k + 1] + 1] - t[flips[k] + 1] < 1.0:
            flick += 1
            k += 2
        else:
            k += 1
    ratio = vole.length[:, 0] / np.maximum(vole.width[:, 0], 1e-9)
    round_ = use & (ratio < 1.6)
    long_ = use & (ratio >= 1.6)
    return {
        "video": track_file.name.split(".")[0], "frames_compared": int(use.sum()),
        "swapped_share": round(float(swapped.sum() / max(use.sum(), 1)), 5),
        "episodes_per_min": round(len(eps) / minutes, 3),
        "short_per_min": round(float(np.sum(dur < 1.0)) / minutes, 3),
        "long_per_min": round(float(np.sum(dur >= 1.0)) / minutes, 3),
        "longest_s": round(float(dur.max()), 2) if len(dur) else 0.0,
        "flicker_per_min": round(flick / minutes, 3),
        "swapped_share_round": round(float((swapped & round_).sum() / max(round_.sum(), 1)), 5),
        "swapped_share_elongated": round(float((swapped & long_).sum() / max(long_.sum(), 1)), 5),
        "round_share": round(float(round_.sum() / max(use.sum(), 1)), 4),
    }


def summarise(rows: list[dict]) -> dict:
    def pooled(key: str) -> float:
        w = np.array([r["frames_compared"] for r in rows], float)
        return round(float(np.sum([r[key] * n for r, n in zip(rows, w, strict=True)]) / w.sum()), 5)

    return {"videos": len(rows), "frames": int(sum(r["frames_compared"] for r in rows)),
            "swapped_share": pooled("swapped_share"),
            "swapped_share_round": pooled("swapped_share_round"),
            "swapped_share_elongated": pooled("swapped_share_elongated"),
            **{k: round(float(np.mean([r[k] for r in rows])), 3)
               for k in ("episodes_per_min", "short_per_min", "long_per_min", "flicker_per_min")},
            "worst_video_swapped_share": max(r["swapped_share"] for r in rows)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks-oft", default="eval/out/sturman_oft_b1")
    ap.add_argument("--tracks-epm", default="eval/out/sturman_epm_b1")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    result = {}
    for test, folder in (("oft", a.tracks_oft), ("epm", a.tracks_epm)):
        rows = []
        for f in sorted(Path(folder).glob("*.vole-tracks.nc")):
            dlc_file = DLC / test.upper() / f"{f.name.split('.')[0]}.csv"
            if dlc_file.exists():
                rows.append(one(f, dlc_file))
        result[test] = {"summary": summarise(rows), "videos": rows}
        print(test, json.dumps(result[test]["summary"], indent=1))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(result, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
