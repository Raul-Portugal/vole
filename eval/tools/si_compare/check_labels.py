"""Checks of the owner-validated labels: shapes that cannot be a mouse, points on the other mouse, ears the wrong
way round, and points far from where every approach puts them.

    uv run python eval/tools/si_compare/check_labels.py      # prints one line per doubt
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from analyse import POINTS, RES, load  # noqa: E402


def side(a: dict) -> float | None:
    """Positive when the left ear is on the animal's left (image y down), from the nose-tail axis."""
    if not (a["nose"] or a["tail_base"]) or not (a["left_ear"] and a["right_ear"]):
        return None
    ears = (np.array(a["left_ear"]) + np.array(a["right_ear"])) / 2
    back = np.array(a["tail_base"]) if a["tail_base"] else None
    front = np.array(a["nose"]) if a["nose"] else ears
    if back is None:
        back = ears
        front = np.array(a["nose"])
    fwd = front - back
    v = np.array(a["left_ear"]) - np.array(a["right_ear"])
    return float(fwd[0] * v[1] - fwd[1] * v[0])


def main() -> int:
    d = json.loads((RES / "labels.json").read_text())
    frames = [f for f in d["frames"] if f.get("checked")]
    doubts = []
    signs = [s for f in frames for a in f["animals"] if (s := side(a)) is not None]
    usual = np.sign(np.median(signs))
    preds = {}
    for f in frames:
        stem = Path(f["video"]).stem
        tag = f"{stem[8:15]} {f['frame']:5d} {f['split']:5s}"
        an = f["animals"]
        if len(an) != 2:
            doubts.append(f"{tag} {len(an)} animals labelled")
        cen = []
        for i, a in enumerate(an):
            q = {p: np.array(a[p], float) for p in POINTS if a[p]}
            missing = [p for p in POINTS if not a[p]]
            if missing:
                doubts.append(f"{tag} mouse {i + 1}: not labelled {', '.join(missing)}")
            if not q:
                cen.append(None)
                continue
            cen.append(np.mean(list(q.values()), 0))
            for p, v in q.items():
                if not (0 <= v[0] < 1280 and 0 <= v[1] < 720):
                    doubts.append(f"{tag} mouse {i + 1}: {p} outside the picture {v}")
            if "nose" in q and "tail_base" in q:
                L = np.linalg.norm(q["nose"] - q["tail_base"])
                if not 55 <= L <= 150:
                    doubts.append(f"{tag} mouse {i + 1}: nose to tail base {L:.0f} px")
            for e in ("left_ear", "right_ear"):
                if e in q and "nose" in q and np.linalg.norm(q[e] - q["nose"]) > 45:
                    doubts.append(f"{tag} mouse {i + 1}: {e} {np.linalg.norm(q[e] - q['nose']):.0f} px from the nose")
                if e in q and "nose" in q and "tail_base" in q and \
                        np.linalg.norm(q[e] - q["tail_base"]) < np.linalg.norm(q[e] - q["nose"]):
                    doubts.append(f"{tag} mouse {i + 1}: {e} nearer the tail base than the nose")
            if "left_ear" in q and "right_ear" in q:
                g = np.linalg.norm(q["left_ear"] - q["right_ear"])
                if not 6 <= g <= 40:
                    doubts.append(f"{tag} mouse {i + 1}: ears {g:.0f} px apart")
            s = side(a)
            if s is not None and np.sign(s) != usual and abs(s) > 50:
                doubts.append(f"{tag} mouse {i + 1}: left and right ears look swapped")
            ks = list(q)
            for x in range(len(ks)):
                for y in range(x + 1, len(ks)):
                    if np.linalg.norm(q[ks[x]] - q[ks[y]]) < 3:
                        doubts.append(f"{tag} mouse {i + 1}: {ks[x]} and {ks[y]} on the same spot")
        # a point nearer the other mouse's points than its own
        if len(an) == 2 and all(c is not None for c in cen):
            for i in (0, 1):
                for p in POINTS:
                    if an[i][p]:
                        v = np.array(an[i][p])
                        own = [np.linalg.norm(v - np.array(an[i][o])) for o in POINTS if o != p and an[i][o]]
                        oth = [np.linalg.norm(v - np.array(an[1 - i][o])) for o in POINTS if an[1 - i][o]]
                        if own and oth and min(oth) < 0.5 * min(own) and min(own) > 25:
                            doubts.append(f"{tag} mouse {i + 1}: {p} sits on the other mouse")
        # against the approaches: a point every approach puts somewhere else
        for key in ("vole_general", "vole_taught", "dlc_superanimal"):
            if (key, stem) not in preds:
                preds[(key, stem)] = load(key, stem)
        for i, a in enumerate(an):
            for k, p in enumerate(POINTS):
                if not a[p]:
                    continue
                v = np.array(a[p])
                near = []
                for key in ("vole_general", "vole_taught", "dlc_superanimal"):
                    z = preds[(key, stem)]
                    if z is None:
                        continue
                    pp = z["pos"][f["frame"], :, k]
                    dd = np.linalg.norm(pp - v, axis=1)
                    near.append(np.nanmin(dd) if np.isfinite(dd).any() else np.inf)
                if near and min(near) > 8:
                    doubts.append(f"{tag} mouse {i + 1}: {p} {min(near):.0f} px from the nearest approach's {p} "
                                  f"({', '.join(f'{x:.0f}' for x in near)})")
    print(f"{len(frames)} validated frames; usual ear side sign {usual:+.0f}")
    for x in doubts:
        print(x)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
