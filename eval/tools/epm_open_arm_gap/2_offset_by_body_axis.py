# ruff: noqa: E701, E702, B905, UP031, E402, I001
"""Decompose Vole-minus-DLC body-centre offset along the body axis (DLC tail base->nose) and the direction of travel."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "eval/tools"); sys.path.insert(0, "src")
import sturman_dlc as S

from vole.tracks import load_tracks

res = {"open": [], "closed": [], "centre": []}
for i in range(1, 25):
    vid = f"EPM_{i}"
    dlc = S.read_dlc(S.DLC / "EPM" / f"{vid}.csv")
    arena = S.arena_for("epm", dlc); ppc = arena.px_per_cm
    vole = load_tracks(Path("eval/out/sturman_epm") / f"{vid}.vole-tracks.nc")
    shift, _ = S.best_shift(vole, dlc)
    ref = S.dlc_tracks(vole, dlc, shift)
    pv, pr = vole.point("body_centre"), ref.point("body_centre")
    nose, tb = ref.point("nose"), ref.point("tail_base")
    ax = nose - tb; L = np.hypot(*ax.T); ax = ax / L[:, None]
    vel = np.gradient(pr, axis=0) * 25; sp = np.hypot(*vel.T); vu = vel / np.maximum(sp, 1e-9)[:, None]
    p = {k: S.median_point(dlc, k) for k in ("lt", "lb", "rt", "rb", "ctl", "ctr", "cbl", "cbr")}
    c = np.mean([p["ctl"], p["ctr"], p["cbl"], p["cbr"]], axis=0)
    u = (p["rt"] + p["rb"]) / 2 - (p["lt"] + p["lb"]) / 2; u /= np.linalg.norm(u); v = np.array([-u[1], u[0]])
    half = np.mean([np.linalg.norm(p["lt"] - p["lb"]), np.linalg.norm(p["rt"] - p["rb"])]) / 2
    d = pr - c; a, b = d @ u, d @ v
    diff = (pv - pr) / ppc
    ok = np.isfinite(diff[:, 0]) & np.isfinite(ax[:, 0])
    zones = {"open": ok & (np.abs(a) > half) & (np.abs(b) < half), "closed": ok & (np.abs(b) > half) & (np.abs(a) < half),
             "centre": ok & (np.abs(a) < half) & (np.abs(b) < half)}
    outward = np.where((np.abs(a) > np.abs(b))[:, None], np.sign(a)[:, None] * u, np.sign(b)[:, None] * v)
    for z, m in zones.items():
        along_body = np.sum(diff * ax, axis=1)
        moving = m & (sp / ppc > 5)
        facing_out = np.sum(ax * outward, axis=1) > 0.7
        facing_in = np.sum(ax * outward, axis=1) < -0.7
        res[z].append([np.median(along_body[m]), np.median(np.sum(diff * vu, axis=1)[moving]) if moving.sum() > 50 else np.nan,
                       np.median(np.sum(diff * outward, axis=1)[m & facing_out]) if (m & facing_out).sum() > 50 else np.nan,
                       np.median(np.sum(diff * outward, axis=1)[m & facing_in]) if (m & facing_in).sum() > 50 else np.nan,
                       np.median(L[m]) / ppc])
for z, r in res.items():
    r = np.array(r, float)
    print(z, "along body (+=toward nose) %+.2f | along travel (moving>5cm/s) %+.2f | outward when facing out %+.2f, facing in %+.2f | DLC nose-tailbase %.1f cm"
          % tuple(np.nanmedian(r, axis=0)))
