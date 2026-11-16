# ruff: noqa: E701, E702, B905, UP031, E402, I001
"""On the 5 rater-labelled videos: is the time DLC calls 'open arm' and Vole does not spent in labelled stretches/head dips?"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "eval/tools"); sys.path.insert(0, "src")
import sturman_dlc as S

from vole.measures import compute_assay
from vole.pipeline import measure
from vole.tracks import load_tracks

lab = pd.read_csv("eval/data/sturman_labels/AllEPMLables.csv", sep=";")
defn = S.definition_for("epm")
tot = {}
for vid in sorted(lab.ID.unique()):
    dlc = S.read_dlc(S.DLC / "EPM" / f"{vid}.csv"); arena = S.arena_for("epm", dlc)
    vt = load_tracks(Path("eval/out/sturman_epm") / f"{vid}.vole-tracks.nc")
    a = measure(S.VIDEOS / f"{vid}.mp4", vt, arena, defn); w0, w1 = a.result.window_s
    shift, _ = S.best_shift(vt, dlc); ref = S.dlc_tracks(vt, dlc, shift)
    r = compute_assay(ref, arena, defn, start_s=w0)
    t = vt.time_s; dt = r.occupancy.dt
    openi = [arena.zone_names.index(z) for z in arena.groups["open"]]
    zv = np.where(np.isin(a.result.occupancy.zone, openi), "open", "x"); zd = np.where(np.isin(r.occupancy.zone, openi), "open", "x")
    inside = (t >= w0) & (t < w1)
    if vid == sorted(lab.ID.unique())[0]: print("zones:", set(map(str, np.unique(zd))))
    L = lab[lab.ID == vid]
    for typ in ("Unprotected Stretch", "Protected Stretch", "Head Dip", "ANY"):
        rows = L[L.type.isin(["Unprotected Stretch", "Protected Stretch", "Head Dip"])] if typ == "ANY" else L[L.type == typ]
        m = np.zeros(len(t), bool)
        for f, to in zip(rows["from"], rows["to"]): m |= (t >= f) & (t < to)
        dis = inside & (zd == "open") & (zv != "open")
        opn = inside & (zd == "open")
        k = tot.setdefault(typ, [0, 0, 0, 0])
        k[0] += dt[dis & m].sum(); k[1] += dt[dis].sum(); k[2] += dt[opn & m].sum(); k[3] += dt[opn].sum()
    print(vid, "DLC-open-not-Vole s:", round(dt[inside & (zd == 'open') & (zv != 'open')].sum(), 1),
          " Vole-open-not-DLC s:", round(dt[inside & (zv == 'open') & (zd != 'open')].sum(), 1), flush=True)
for typ, k in tot.items():
    print(f"{typ:20s}: {k[0]/k[1]:.0%} of the DLC-only open time vs {k[2]/k[3]:.0%} of all DLC open time is under this label (any rater)")
