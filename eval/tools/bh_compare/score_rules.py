"""Question 2 of docs/BH-COMPARE.md: ready-made rules, no labels used, scored like every other answer.

    uv run python eval/tools/bh_compare/score_rules.py      # -> eval/results/bh_compare/rules.json

The mapping from each tool's rule to the people's behaviour was fixed before any score was seen (session 37):

* DeepOF 0.9.0 (`preds/deepof_rules/`, run by `deepof_rules_run.py` with DeepOF's defaults): open field
  **Supported** (rearing against the wall) <- `climb_arena` (nose beyond the arena outline); plus maze
  **Head Dip** <- `climb_arena` (beyond the maze's edge); CalMS21 **investigation** <- the resident's
  `R_I_nose2nose | R_I_nose2body | R_I_nose2tail` (MARS's investigation is sniffing the other's face, body or
  anogenital region). Its rearing rule is switched off in 0.9.0 by its authors; it has no grooming, head-dip,
  stretch, attack or mount rule. CalMS21 is scored twice: DeepOF's default likelihood cut (0.75) on MARS's
  confidences, and with every likelihood set to 1 (DeepOF's own convention for files without calibrated
  likelihoods).
* Vole: Sturman from `vole_rules_dlc_sturman.json` (the rules' shipped defaults on Sturman's points) and the
  whole chain from `eval/results/behaviour_sturman/rules_*.json`; CalMS21 investigation <- Vole's social rule
  (`vole.measures.social.social_frames`, defaults: nose within 2 cm of the other's nose, tail base or body) on the
  dataset's points. Without an outline, nose-to-body cannot be judged: nose to nose or tail base only. The scale
  is the same estimate DeepOF was given (0.395 mm per pixel, from body length).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

PREDS = common.OUT / "preds" / "deepof_rules"
MM_PER_PX = 0.395  # deepof_rules settings.json: CalMS21 scale estimate given to both tools


def deepof_sturman(test: str, column: str, behaviour: str) -> dict:
    detected = {}
    for vid in json.loads((common.INPUTS / "manifest.json").read_text())["tests"][test]:
        t = np.load(common.INPUTS / f"sturman_{test}_{vid}.npz")["time_s"]
        with np.load(PREDS / f"rules_{test}" / f"{vid}.npz") as z:
            detected[vid] = {behaviour: (t, z[column].astype(bool))}
    return common.score_sturman(test, detected)[behaviour]


def deepof_calms(folder: str) -> dict:
    pred = {}
    for p in (PREDS / folder).glob("*.npz"):
        with np.load(p) as z:
            pred[p.stem] = {"investigation": z["R_I_nose2nose"] | z["R_I_nose2body"] | z["R_I_nose2tail"]}
    out = common.score_calms(pred)
    return {"investigation": out["investigation"], "videos_predicted": len(pred)}


def vole_calms() -> dict:
    sys.path.insert(0, str(common.REPO / "eval" / "tools"))
    from calms21 import tracks_from

    from vole.measures.social import SocialRule, social_frames

    pred = {}
    for p in common.calms_videos("test"):
        tr, _ = tracks_from(p)
        sf = social_frames(tr, 10.0 / MM_PER_PX, SocialRule())
        pred[p.stem] = {"investigation": sf.nose_nose[:, 0, 1] | sf.nose_tail[:, 0, 1] | sf.nose_body[:, 0, 1]}
    out = common.score_calms(pred)
    return {"investigation": out["investigation"], "videos_predicted": len(pred)}


def main() -> int:
    vole_pts = json.loads((common.RESULTS / "vole_rules_dlc_sturman.json").read_text())
    chain = {t: json.loads((common.REPO / f"eval/results/behaviour_sturman/rules_{t}.json").read_text()) for t in ("oft", "epm")}
    res = {
        "mapping": __doc__.split("* DeepOF")[1].split("* Vole")[0].strip(),
        "deepof": {"oft_Supported": deepof_sturman("oft", "climb_arena", "Supported"),
                   "epm_Head Dip": deepof_sturman("epm", "climb_arena", "Head Dip"),
                   "calms21_default": deepof_calms("rules_calms21"),
                   "calms21_likelihood_1": deepof_calms("rules_calms21_lik1")},
        "vole_points": {"oft_Supported": vole_pts["oft"]["rules"]["rearing against the wall"]["default"],
                        "epm_Head Dip": vole_pts["epm"]["rules"]["head dip"]["default"],
                        "calms21": vole_calms()},
        "vole_chain": {"oft_Supported": chain["oft"]["rules"]["rearing against the wall"]["default"],
                       "oft_Grooming": chain["oft"]["rules"]["grooming"]["default"],
                       "epm_Head Dip": chain["epm"]["rules"]["head dip"]["default"],
                       "epm_Stretch": chain["epm"]["rules"]["stretch-attend"]["default"],
                       "epm_Grooming": chain["epm"]["rules"]["grooming"]["default"]},
    }
    (common.RESULTS / "rules.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    for tool in ("deepof", "vole_points", "vole_chain"):
        for k, v in res[tool].items():
            if "kappa_software" in v:
                print(f"{tool:12s} {k:20s} kappa {v['kappa_software']['mean']} (people {v['kappa_people']['mean']})")
            else:
                print(f"{tool:12s} {k:20s} F1 {v['investigation']['frame_f1']} P {v['investigation']['precision']} R {v['investigation']['recall']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
