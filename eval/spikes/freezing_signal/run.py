"""Spike: which movement signal separates a person's freezing from moving best?

    uv run python eval/spikes/freezing_signal/run.py

On BehaviorDEPOT's two demo videos (see eval/tools/bd_freezing.py). For each frame, the animal mask
(same rule as the compartment tracker) is compared with the mask a fixed time earlier (lag), and
grey levels are compared too. Each signal is turned into a rate (per second of lag), smoothed over 1 s,
and scored by AUC (freezing frames lower than moving frames) against the person's scoring.
"""

from __future__ import annotations

import json
import sys
from collections import deque
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval/tools"))

import bd_freezing as bd  # noqa: E402

from vole.tracking.compartments import (  # noqa: E402
    CompartmentParams,
    _boxes,
    _brightness_u8,
    animal_limit,
    animal_mask,
    even_compartments,
    learn_background,
)
from vole.video import VideoReader  # noqa: E402

LAGS_S = [0.0, 0.1, 0.2, 0.4]  # 0 = consecutive frames
GREY_STEP = 20  # grey-level change that counts as a changed pixel


def auc(low: np.ndarray, high: np.ndarray) -> float:
    """P(a moving frame's value > a freezing frame's value)."""
    low, high = low[np.isfinite(low)], high[np.isfinite(high)]
    allv = np.concatenate([low, high])
    ranks = allv.argsort().argsort().astype(float) + 1
    r_high = ranks[len(low):].sum()
    return float((r_high - len(high) * (len(high) + 1) / 2) / (len(low) * len(high)))


def smooth(x: np.ndarray, n: int) -> np.ndarray:
    ok = np.isfinite(x)
    k = np.ones(n)
    s = np.convolve(np.where(ok, x, 0), k, "same")
    c = np.convolve(ok.astype(float), k, "same")
    with np.errstate(invalid="ignore"):
        return np.where(c > 0, s / c, np.nan)


def main() -> None:
    params = CompartmentParams(polarity="dark")
    report = {}
    for name, (video, scoring, box) in bd.VIDEOS.items():
        person = bd.read_scoring(bd.DATA / scoring)
        arena = even_compartments(*box, 1)
        with VideoReader(bd.DATA / video) as reader:
            fps = reader.index.n_frames / float(reader.index.time_s[-1] - reader.index.time_s[0])
            limit = animal_limit(learn_background(reader, params), params)
            x0, y0, x1, y1, region = _boxes(arena, reader.index.width, reader.index.height)[0]
            lim = limit[y0:y1, x0:x1]
            lag_frames = [max(1, int(round(lag * fps))) for lag in LAGS_S]
            hist: deque = deque(maxlen=max(lag_frames) + 1)
            sig = {f"{kind}_{lag}": np.full(reader.index.n_frames, np.nan) for lag in LAGS_S
                   for kind in ("mask", "grey")}
            for i, frame in reader.frames(fmt="bgr"):
                bright = _brightness_u8(frame[y0:y1, x0:x1], params.polarity)
                grey = cv2.GaussianBlur(cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY), (5, 5), 0)
                mask = animal_mask(bright, lim, region, params)
                hist.append((mask, grey))
                for lag, lf in zip(LAGS_S, lag_frames, strict=True):
                    if len(hist) <= lf:
                        continue
                    m0, g0 = hist[-1 - lf]
                    larger = max(int(mask.sum()), int(m0.sum()), 1)
                    sig[f"mask_{lag}"][i] = np.count_nonzero(mask ^ m0) / larger / (lf / fps)
                    near = cv2.dilate((mask | m0).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
                    diff = cv2.absdiff(grey, g0) > GREY_STEP
                    sig[f"grey_{lag}"][i] = np.count_nonzero(diff & near) / larger / (lf / fps)
        n = min(len(person), len(next(iter(sig.values()))))
        p = person[:n]
        rep = {}
        for k, v in sig.items():
            s = smooth(v[:n], int(round(fps)))
            rep[k] = {"auc": round(auc(s[p], s[~p]), 3),
                      "freezing_p50_p90": np.nanpercentile(s[p], [50, 90]).round(3).tolist(),
                      "moving_p10_p50": np.nanpercentile(s[~p], [10, 50]).round(3).tolist()}
            np.save(ROOT / f"eval/out/bd_freezing/{name}_{k}.npy", v)
        report[name] = rep
        print(name, json.dumps(rep, indent=0), flush=True)
    (ROOT / "eval/out/bd_freezing/signal_spike.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
