# ruff: noqa: E701, E702, B905, UP031, E402, I001
"""Gap 18: where does Vole put the body centre relative to DeepLabCut's, by zone and along the arm axis."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "eval/tools"); sys.path.insert(0, "src")
import sturman_dlc as S

from vole.tracks import load_tracks

rows = []
for i in range(1, 25):
    vid = f"EPM_{i}"
    dlc = S.read_dlc(S.DLC / "EPM" / f"{vid}.csv")
    arena = S.arena_for("epm", dlc)
    vole = load_tracks(Path("eval/out/sturman_epm") / f"{vid}.vole-tracks.nc")
    shift, _ = S.best_shift(vole, dlc)
    ref = S.dlc_tracks(vole, dlc, shift)
    pv, pr = vole.point("body_centre"), ref.point("body_centre")
    ok = np.isfinite(pv[:, 0]) & np.isfinite(pr[:, 0])
    # maze centre and axes from DLC arena points
    p = {k: S.median_point(dlc, k) for k in ("lt", "lb", "rt", "rb", "ctl", "ctr", "cbl", "cbr")}
    c = np.mean([p["ctl"], p["ctr"], p["cbl"], p["cbr"]], axis=0)
    u = (p["rt"] + p["rb"]) / 2 - (p["lt"] + p["lb"]) / 2; u /= np.linalg.norm(u)  # open axis (horizontal)
    v = np.array([-u[1], u[0]])
    half = np.mean([np.linalg.norm(p["lt"] - p["lb"]), np.linalg.norm(p["rt"] - p["rb"])]) / 2
    d = pr - c
    a, b = d @ u, d @ v  # along open axis, along closed axis
    ppc = arena.px_per_cm
    on_open = ok & (np.abs(a) > half) & (np.abs(b) < half)
    on_closed = ok & (np.abs(b) > half) & (np.abs(a) < half)
    diff = pv - pr
    out_open = (diff @ u) * np.sign(a)  # + = Vole further out along the open arm
    out_closed = (diff @ v) * np.sign(b)
    lat_open = (diff @ v)
    # by distance out along the open arm
    dist_out = (np.abs(a) - half) / ppc
    bins = [0, 1, 2, 3, 5, 10, 40]
    byb = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = on_open & (dist_out >= lo) & (dist_out < hi)
        byb.append((np.median(out_open[m]) / ppc) if m.sum() > 20 else np.nan)
    rows.append((vid, np.median(out_open[on_open]) / ppc, np.median(out_closed[on_closed]) / ppc,
                 np.median(np.abs(lat_open[on_open])) / ppc, byb))
    print(vid, f"open out {rows[-1][1]:+.2f} cm  closed out {rows[-1][2]:+.2f} cm  open |lat| {rows[-1][3]:.2f}",
          " by depth:", " ".join(f"{x:+.2f}" for x in byb), flush=True)
print("median over videos: open out %+.2f, closed out %+.2f" % (np.median([r[1] for r in rows]), np.median([r[2] for r in rows])))
print("by depth 0-1,1-2,2-3,3-5,5-10,10+ cm:", " ".join(f"{np.nanmedian([r[4][k] for r in rows]):+.2f}" for k in range(6)))
