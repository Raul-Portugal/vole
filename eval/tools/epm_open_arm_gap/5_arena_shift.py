"""Gap 2 on Sturman's 24 plus-maze videos: how much do the measures move when the arena outline (built from
DeepLabCut's arena points) is moved 0.3 cm each way, compared with how far Vole and DeepLabCut are apart?"""
# ruff: noqa: E402, I001
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "eval/tools")
sys.path.insert(0, "src")
import sturman_dlc as S
from vole.measures import compute_assay
from vole.measures.sensitivity import shift_sensitivity
from vole.pipeline import measure
from vole.tracks import load_tracks

MEASURES = ("open_time", "centre_time", "closed_time", "open_entries", "closed_entries")
defn = S.definition_for("epm")
spread = {m: [] for m in MEASURES}
gap = {m: [] for m in MEASURES}
ppcs = []
for i in range(1, 25):
    vid = f"EPM_{i}"
    dlc = S.read_dlc(S.DLC / "EPM" / f"{vid}.csv")
    arena = S.arena_for("epm", dlc)
    ppcs.append(arena.px_per_cm)
    vt = load_tracks(Path("eval/out/sturman_epm") / f"{vid}.vole-tracks.nc")
    vole = measure(S.VIDEOS / f"{vid}.mp4", vt, arena, defn).result
    w0 = vole.window_s[0]
    sens = shift_sensitivity(vt, arena, defn, start_s=w0, shift_px=0.3 * arena.px_per_cm, measures=MEASURES)
    shift, _ = S.best_shift(vt, dlc)
    ref = compute_assay(S.dlc_tracks(vt, dlc, shift), arena, defn, start_s=w0)
    for m in MEASURES:
        spread[m].append(sens[m]["max"] - sens[m]["min"])
        gap[m].append(abs(vole.values[m] - ref.values[m]))
    print(vid, " ".join(f"{m} {sens[m]['min']:.1f}-{sens[m]['max']:.1f} (DLC {ref.values[m]:.1f})" for m in MEASURES), flush=True)
print(f"pixels per cm: {np.min(ppcs):.2f}-{np.max(ppcs):.2f}; outline moved 0.3 cm = {0.3*np.mean(ppcs):.1f} px")
for m in MEASURES:
    print(f"{m:15s}: range with the outline moved 0.3 cm each way: median {np.median(spread[m]):.2f}, max {np.max(spread[m]):.2f};"
          f"  |Vole - DLC|: median {np.median(gap[m]):.2f}, max {np.max(gap[m]):.2f}")
