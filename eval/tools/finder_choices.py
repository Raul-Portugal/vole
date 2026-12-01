"""Which way of finding the animal each tracked video used, and whether its watched band was narrowed (P6, F-bar 3).

    uv run python eval/tools/finder_choices.py DIR [DIR ...] [--out FILE.json]

Reads every track file (``*.nc``) under the folders given and lists, per file, the tracker's ``finder`` record (the
way chosen and why, with the share of animals each way found on the 30 sampled frames) and ``band_narrowed``.
Files from before the learned finder have neither.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from vole.tracks import load_tracks  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    rows = []
    for d in a.dirs:
        for f in sorted(d.rglob("*.nc")):
            try:
                tr = load_tracks(f)
            except Exception as exc:  # noqa: BLE001
                print(f"{f}: not read ({exc})")
                continue
            if "tracker" not in tr.attrs:
                continue
            row = {"file": str(f.relative_to(REPO)) if f.is_relative_to(REPO) else str(f),
                   "finder": tr.attrs.get("finder"), "band_narrowed": tr.attrs.get("band_narrowed")}
            rows.append(row)
            ch = row["finder"] or {}
            print(f"{row['file']}: {ch.get('chosen', '?')} ({ch.get('why', 'no record')}; found brightness "
                  f"{ch.get('found_brightness')}, learned {ch.get('found_learned')}, part seen {ch.get('part_seen')})"
                  f"{'; band narrowed' if row['band_narrowed'] else ''}")
    learned = [r for r in rows if (r["finder"] or {}).get("chosen") == "learned"]
    narrowed = [r for r in rows if r["band_narrowed"]]
    print(f"{len(rows)} files: learned finder chosen on {len(learned)}, band narrowed on {len(narrowed)}")
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(rows, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
