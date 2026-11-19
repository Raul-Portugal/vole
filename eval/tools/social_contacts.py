"""Every contact of the drawn social videos with the evidence the tracker had and whether the names
it kept were right: for setting and checking the contact rules.

    uv run python eval/tools/social_contacts.py [--group tune|test] [--reuse]

Writes eval/out/social_contacts/<group>.json and prints one line per contact.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from vole.evaluation.harness import context_for, prepare_case  # noqa: E402
from vole.evaluation.identity import _match  # noqa: E402
from vole.synth import social_scenarios  # noqa: E402
from vole.tracking.classical.multi import track_video_multi  # noqa: E402
from vole.tracks import load_tracks, save_tracks  # noqa: E402


def judge(tr, truth, body_px):
    """For each contact: were the names right just after it, given they were right just before?"""
    m = _match(tr, truth, body_px)
    t = tr.time_s
    out = []
    for c in tr.attrs["contacts"]:
        who = c["animals"]
        ok = (m[:, who] >= 0).all(1)
        b = np.flatnonzero(ok & (t < c["start_s"]))
        a = np.flatnonzero(ok & (t > c["stop_s"]))
        good = None if not len(b) or not len(a) else bool((m[b[-1], who] == m[a[0], who]).all())
        out.append({**c, "right": good})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="tune")
    ap.add_argument("--reuse", action="store_true")
    args = ap.parse_args()
    out_dir = REPO / "eval" / "out" / "social_contacts"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, sc in social_scenarios(args.group).items():
        res = prepare_case(sc)
        path = out_dir / f"{name}.nc"
        if args.reuse and path.exists():
            tr = load_tracks(path)
        else:
            tr = track_video_multi(res.video_path, context_for(res, n_animals=len(sc.animals)))
            save_tracks(tr, path)
        body_px = sc.animals[0].length_cm * res.px_per_cm
        for c in judge(tr, res.truth, body_px):
            c["video"] = name
            rows.append(c)
            print(f"{name:28s} {c['start_s']:6.1f}-{c['stop_s']:6.1f} {c['kind']:7s} n={len(c['animals'])} "
                  f"om={c['online_margin']:5.2f} mm={c['margin']:5.2f} am={c['appearance_margin'] if c['appearance_margin'] is None else round(c['appearance_margin'], 1)} by={c['decided_by'] or '-':10s} "
                  f"bw={c.get('backward', '')} listed={int(c['listed'])} right={c['right']}")
    (out_dir / f"{args.group}.json").write_text(json.dumps(rows, indent=1))
    judged = [r for r in rows if r["right"] is not None]
    wrong = [r for r in judged if not r["right"]]
    print(f"contacts {len(rows)}, judged {len(judged)}, wrong {len(wrong)}, wrong and not listed "
          f"{sum(not r['listed'] for r in wrong)}, listed {sum(r['listed'] for r in rows)}")


if __name__ == "__main__":
    main()
