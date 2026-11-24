"""Deciding head and tail over the whole video, tried offline: each frame's shape before the decision (dumped by the
tracker with VOLE_SHAPE_DUMP) re-decided by candidate rules and scored against DeepLabCut's nose and tail base on
Sturman et al.'s videos. Not product code.

    uv run python eval/spikes/head_tail/run.py [--rules current,points,...] [--test oft|epm|both]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "eval" / "tools"))
from sturman_dlc import DLC, read_dlc  # noqa: E402

from vole.app.stretches import runs  # noqa: E402


def load(npz: Path) -> dict:
    d = dict(np.load(npz))
    return d


def full(p: np.ndarray, sx: float, sy: float) -> np.ndarray:
    return np.stack([(p[:, 0] + 0.5) / sx - 0.5, (p[:, 1] + 0.5) / sy - 0.5], axis=1)


# ----------------------------------------------------------------------------- rules
def _dp(unary: np.ndarray, link: np.ndarray) -> np.ndarray:
    """Two states per frame (0 keep, 1 exchange); ``unary[a]`` rewards keeping; ``link[a]`` (a >= 1) rewards frame
    a having the same state as a-1 when positive, the opposite when negative."""
    n = len(unary)
    cost = np.zeros((n, 2))
    back = np.zeros((n, 2), np.int8)
    cost[0] = [-unary[0], unary[0]]
    sign = np.array([1.0, -1.0])
    for a in range(1, n):
        for s in (0, 1):
            trans = cost[a - 1] - link[a] * sign * sign[s]
            back[a, s] = int(np.argmin(trans))
            cost[a, s] = trans[back[a, s]] - sign[s] * unary[a]
    out = np.zeros(n, bool)
    s = int(np.argmin(cost[-1]))
    for a in range(n - 1, -1, -1):
        out[a] = bool(s)
        s = int(back[a, s])
    return out


def _motion_unary(t, centre, head, evidence, body_px, w_ev=2.0, w_mov=2.0):
    unary = w_ev * evidence.copy()
    n = len(t)
    for a in range(n):
        lo, hi = max(a - 3, 0), min(a + 3, n - 1)
        dt = t[hi] - t[lo]
        if dt <= 0 or dt > 1.0:
            continue
        v = (centre[hi] - centre[lo]) / dt
        speed = float(np.hypot(*v))
        moving = min(1.0, speed / (1.0 * body_px))
        if speed > 1e-6:
            unary[a] += w_mov * moving * float(head[a] @ v) / speed
    return unary


def rule_current(d: dict) -> np.ndarray:
    ok = np.isfinite(d["centre"][:, 0])
    idx = np.flatnonzero(ok)
    t = d["time_s"][idx]
    ori = d["orientation"][idx]
    head = np.stack([np.cos(ori), np.sin(ori)], 1)
    unary = _motion_unary(t, d["centre"][idx], head, d["evidence"][idx], float(d["body_px"]))
    link = np.zeros(len(idx))
    for a in range(1, len(idx)):
        if t[a] - t[a - 1] < 0.5:
            link[a] = 4.0 * float(head[a] @ head[a - 1])
    flip = np.zeros(len(d["time_s"]), bool)
    flip[idx] = _dp(unary, link)
    return flip


def _point_link(n0, t0, n1, t1, scale):
    """Positive when frame 1's nose lies near frame 0's nose (and tail near tail), negative when crossed."""
    straight = np.hypot(*(n1 - n0)) + np.hypot(*(t1 - t0))
    crossed = np.hypot(*(n1 - t0)) + np.hypot(*(t1 - n0))
    return float(np.clip((crossed - straight) / scale, -1.0, 1.0))


def rule_points(d: dict, w_link: float = 4.0, gap_s: float = 0.5, scale_body: float = 0.5,
                w_ev: float = 2.0, w_mov: float = 2.0, axis_too: bool = True) -> np.ndarray:
    """The link between neighbouring frames from where the two ends are (a nose tip barely moves between frames even
    when a round outline's axis spins), the stronger of that and the axes' agreement."""
    ok = np.isfinite(d["centre"][:, 0])
    idx = np.flatnonzero(ok)
    t = d["time_s"][idx]
    ori = d["orientation"][idx]
    head = np.stack([np.cos(ori), np.sin(ori)], 1)
    nose, tail = d["nose"][idx], d["tail_base"][idx]
    body = float(d["body_px"])
    unary = _motion_unary(t, d["centre"][idx], head, d["evidence"][idx], body, w_ev, w_mov)
    link = np.zeros(len(idx))
    for a in range(1, len(idx)):
        if t[a] - t[a - 1] >= gap_s:
            continue
        pl = _point_link(nose[a - 1], tail[a - 1], nose[a], tail[a], scale_body * body)
        al = float(head[a] @ head[a - 1]) if axis_too else 0.0
        link[a] = w_link * (pl if abs(pl) >= abs(al) else al)
    flip = np.zeros(len(d["time_s"]), bool)
    flip[idx] = _dp(unary, link)
    return flip


def rule_points_carry(d: dict, round_ratio: float = 1.5, **kw) -> np.ndarray:
    """``rule_points`` decided on the elongated frames only; each run of round frames between them takes, frame by
    frame, the ends nearest the decided ends of the frame before (forward), so a round stretch cannot flicker."""
    ratio = d["length"] / np.maximum(d["width"], 1e-9)
    long_ = np.isfinite(d["centre"][:, 0]) & (ratio >= round_ratio)
    sub = {k: (v[long_] if isinstance(v, np.ndarray) and v.shape[:1] == d["time_s"].shape else v) for k, v in d.items()}
    flip = np.zeros(len(d["time_s"]), bool)
    flip[long_] = rule_points(sub, **kw)
    nose, tail = d["nose"].copy(), d["tail_base"].copy()
    ok = np.isfinite(d["centre"][:, 0])
    last = None  # (nose, tail, t) of the last decided frame
    for i in range(len(flip)):
        if not ok[i]:
            continue
        n_i, t_i = (tail[i], nose[i]) if flip[i] else (nose[i], tail[i])
        if long_[i]:
            last = (n_i, t_i, d["time_s"][i])
            continue
        if last is not None and d["time_s"][i] - last[2] < 1.0:
            keep = np.hypot(*(nose[i] - last[0])) + np.hypot(*(tail[i] - last[1]))
            swap = np.hypot(*(tail[i] - last[0])) + np.hypot(*(nose[i] - last[1]))
            flip[i] = swap < keep
            n_i, t_i = (tail[i], nose[i]) if flip[i] else (nose[i], tail[i])
            last = (n_i, t_i, d["time_s"][i])
    return flip


RULES = {"current": rule_current, "points": rule_points, "points_carry": rule_points_carry,
         "points_noaxis": lambda d: rule_points(d, axis_too=False),
         "points_w8": lambda d: rule_points(d, w_link=8.0),
         "points_carry13": lambda d: rule_points_carry(d, round_ratio=1.3)}


# ----------------------------------------------------------------------------- scoring
def score(d: dict, flip: np.ndarray, dlc: dict, shift: int) -> dict:
    sx, sy = float(d["sx"]), float(d["sy"])
    nose = np.where(flip[:, None], d["tail_base"], d["nose"])
    tail = np.where(flip[:, None], d["nose"], d["tail_base"])
    vn, vt = full(nose, sx, sy), full(tail, sx, sy)
    n = len(vn)
    rows = np.arange(n) - shift
    ok = (rows >= 0) & (rows < len(dlc["nose"]))
    dn = np.full((n, 3), np.nan)
    dt = np.full((n, 3), np.nan)
    dn[ok], dt[ok] = dlc["nose"][rows[ok]], dlc["tailbase"][rows[ok]]
    sep = np.hypot(*(dn[:, :2] - dt[:, :2]).T)
    good = (dn[:, 2] > 0.9) & (dt[:, 2] > 0.9)
    length = np.nanmedian(sep[good])
    use = good & (sep > length / 3) & np.isfinite(vn[:, 0])
    straight = np.hypot(*(vn - dn[:, :2]).T) + np.hypot(*(vt - dt[:, :2]).T)
    crossed = np.hypot(*(vn - dt[:, :2]).T) + np.hypot(*(vt - dn[:, :2]).T)
    sw = use & (crossed < straight)
    t = d["time_s"]
    eps = runs(sw)
    dur = np.array([t[b] - t[a] for a, b in eps]) if eps else np.zeros(0)
    minutes = float(t[-1] - t[0]) / 60
    return {"n": int(use.sum()), "sw": int(sw.sum()), "eps_min": len(eps) / minutes,
            "short_min": float(np.sum(dur < 1.0)) / minutes}


def best_shift(d: dict, dlc: dict) -> int:
    c = full(d["centre"], float(d["sx"]), float(d["sy"]))
    scores = {}
    for s in range(-10, 11):
        rows = np.arange(len(c)) - s
        ok = (rows >= 0) & (rows < len(dlc["bodycentre"])) & np.isfinite(c[:, 0])
        b = dlc["bodycentre"][rows[ok]]
        g = b[:, 2] > 0.9
        scores[s] = float(np.median(np.hypot(*(c[ok][g] - b[g, :2]).T)))
    return min(scores, key=scores.get)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rules", default=",".join(RULES))
    ap.add_argument("--test", default="both")
    ap.add_argument("--dumps", default=str(ROOT / "eval/out/head_tail"))
    a = ap.parse_args()
    tests = ["oft", "epm"] if a.test == "both" else [a.test]
    for test in tests:
        files = sorted(Path(a.dumps, f"shapes_{test}").glob("*.shapes.npz"))
        if not files:
            continue
        tot = {r: {"n": 0, "sw": 0, "eps": [], "short": []} for r in a.rules.split(",")}
        for f in files:
            d = load(f)
            vid = f.name.split(".")[0]
            dlc = read_dlc(DLC / test.upper() / f"{vid}.csv")
            shift = best_shift(d, dlc)
            for r in tot:
                s = score(d, RULES[r](d), dlc, shift)
                tot[r]["n"] += s["n"]
                tot[r]["sw"] += s["sw"]
                tot[r]["eps"].append(s["eps_min"])
                tot[r]["short"].append(s["short_min"])
        print(f"{test}: {len(files)} videos")
        for r, v in tot.items():
            print(f"  {r:16s} swapped {100 * v['sw'] / max(v['n'], 1):5.2f}%  episodes/min {np.mean(v['eps']):5.2f}  "
                  f"short/min {np.mean(v['short']):5.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
