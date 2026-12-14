"""Vole's ready-made rules on Sturman's own DeepLabCut points (question 2 of docs/BH-COMPARE.md).

    uv run python eval/tools/bh_compare/vole_rules_sturman.py   # -> eval/results/bh_compare/vole_rules_dlc_sturman.json

The protocol is `eval/tools/behaviour_rules_eval.py`'s: "default" is the rule as it ships (no labels used);
"left_out" chooses settings on the other videos. Rules that need the body outline (stretch-attend's
eccentricity, grooming's body motion) have nothing to work with on points alone and are reported as such.
The whole-chain row is `eval/results/behaviour_sturman/rules_oft.json` / `rules_epm.json` (Vole's own tracks).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import behaviour_rules_eval  # noqa: E402
import common  # noqa: E402
from behaviour_rules_eval import run_rules  # noqa: E402
from behaviour_sturman import agreement_table  # noqa: E402

from vole.behaviour.features import frame_features  # noqa: E402


def features_for(test: str, vid: str, _tracks_dir: Path):  # noqa: ANN201
    t, pts = common.sturman_points(test, vid)
    tr = common.vole_tracks_from_points(t, pts, common.video_attrs(test, vid))
    arena = common.arena(test, vid)
    return tr, arena, frame_features(tr, 0, arena)


_PLAN = behaviour_rules_eval._plan
OUTLINE_ONLY = {"grooming", "stretch-attend"}  # body motion, eccentricity: from the outline


def _points_plan(test: str) -> list:
    return [p for p in _PLAN(test) if p[1].name not in OUTLINE_ONLY]


def main() -> int:
    behaviour_rules_eval._plan = _points_plan
    out = {"not_run_on_points": sorted(OUTLINE_ONLY)}
    for test in ("oft", "epm"):
        lab = common.labels(test)
        out[test] = run_rules(test, None, lab, agreement_table, features_for)
        for name, e in out[test]["rules"].items():
            print(test, name, "default kappa", e["default"]["kappa_software"]["mean"], "people", e["default"]["kappa_people"]["mean"],
                  "left-out", e.get("left_out", {}).get("kappa_software", {}).get("mean"), flush=True)
    common.RESULTS.mkdir(parents=True, exist_ok=True)
    (common.RESULTS / "vole_rules_dlc_sturman.json").write_text(json.dumps({"tool": "vole rules", "pose": "Sturman et al.'s DeepLabCut points", **out}, indent=1, default=float), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
