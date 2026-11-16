# ruff: noqa: E701, E702, B905, UP031, E402, I001
"""Move DeepLabCut's body centre toward its tail base by a share of nose-tailbase length; does the open-arm gap close?"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "eval/tools"); sys.path.insert(0, "src")
import sturman_dlc as S

from vole.measures import compute_assay
from vole.pipeline import measure
from vole.tracks import load_tracks

defn = S.definition_for("epm")
out = {k: [] for k in (0.0, 0.04, 0.06)}
vole_vals = []
for i in range(1, 25):
    vid = f"EPM_{i}"
    dlc = S.read_dlc(S.DLC / "EPM" / f"{vid}.csv")
    arena = S.arena_for("epm", dlc)
    vt = load_tracks(Path("eval/out/sturman_epm") / f"{vid}.vole-tracks.nc")
    a = measure(S.VIDEOS / f"{vid}.mp4", vt, arena, defn)
    w0 = a.result.window_s[0]
    vole_vals.append([a.result.values[m] for m in ("open_time", "open_entries", "centre_time", "closed_time")])
    shift, _ = S.best_shift(vt, dlc)
    for k in out:
        ref = S.dlc_tracks(vt, dlc, shift)
        bc, nose, tb = ref.point("body_centre"), ref.point("nose"), ref.point("tail_base")
        moved = bc - k * (nose - tb)
        moved = np.where(np.isfinite(moved), moved, bc)
        ki = ref.keypoints.index("body_centre")
        ref.position[:, 0, ki] = moved
        r = compute_assay(ref, arena, defn, start_s=w0)
        out[k].append([r.values[m] for m in ("open_time", "open_entries", "centre_time", "closed_time")])
    print(vid, flush=True, end=" ")
print()
V = np.array(vole_vals)
for k, rows in out.items():
    D = np.array(rows); diff = V - D
    print(f"DLC moved {k:.2f} of body length tailward: Vole-DLC mean open_time {diff[:,0].mean():+.2f} s, open_entries {diff[:,1].mean():+.2f},"
          f" centre_time {diff[:,2].mean():+.2f} s, closed_time {diff[:,3].mean():+.2f} s; mean |open_time diff| {np.abs(diff[:,0]).mean():.2f}")
