"""Home-cage step H5 (docs/HOMECAGE.md): the daily quality line of a cage, on the drawn week of H3.

    uv run python eval/tools/homecage_quality.py [--data DIR]

Reads the week's file series and tracked files (``eval/tools/homecage_names.py track``) and the names of H3
(``eval/results/homecage/h3_names.json``: the share of found mouse-frames with a sure name per file), and writes one
line per day of the light cycle with its calendar of recorded hours to ``eval/results/homecage/h5_quality.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "eval" / "tools"))

from homecage_names import SPEC, data_dir  # noqa: E402

from vole.homecage import LightSchedule, scan_folder  # noqa: E402
from vole.homecage.quality import day_quality, file_quality  # noqa: E402
from vole.tracks import load_tracks  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    a = ap.parse_args()
    d = data_dir(a.data)
    tl = scan_folder(d, now=time.time() + 1e6)
    names = json.loads((REPO / "eval" / "results" / "homecage" / "h3_names.json").read_text())
    sure = {r["file"]: r["sure_share_found"] for r in names["files"]}
    qs = {}
    for f in tl.files:
        p = d / f"{f.path.stem}_tracked.h5"
        if p.exists():
            q = file_quality(load_tracks(p))
            q["names_sure"] = sure.get(f.path.stem)
            qs[f.path.name] = q
    days = day_quality(tl, qs, LightSchedule(SPEC.lights_on), cage=SPEC.cage)
    for r in days:
        print(r["line"])
    out = REPO / "eval" / "results" / "homecage" / "h5_quality.json"
    out.write_text(json.dumps({"files": qs, "days": days}, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
