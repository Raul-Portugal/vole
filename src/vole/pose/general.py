"""The general top-view mouse model that ships with Vole, if it was built.

Since session 24 it is trained by ``eval/tools/parity/train_general.py`` on many laboratories' labelled frames
(TopViewMouse-5K, academic and non-commercial; MARS, CC BY-NC 4.0; the rest CC BY 4.0) and installed by
``eval/tools/parity/ship_general.py`` as ``general_mouse_topview.onnx`` with its card (``.json``), which credits
the data, says it is for non-commercial use only and records the error measured on labs a model trained the
same way never saw. The ``.onnx`` file is not kept in git (it is rebuilt from the downloaded data by those
scripts); the packaged application carries it.
"""

from __future__ import annotations

import sys
from pathlib import Path

NAME = "general_mouse_topview"
CREDIT = ("Trained on labelled frames shared by: Ye et al. (2024, SuperAnimal TopViewMouse-5K, Zenodo 10618947; "
          "academic, non-commercial licence; 13 sources, credited in that dataset); Segalin et al. (2021, MARS pose "
          "annotations, CaltechDATA, CC BY-NC 4.0); and under CC BY 4.0: Mathis et al. (2018, DeepLabCut open-field "
          "labels, Zenodo 4008504), Labouesse, Gershbaum, Greenwald & Kellendonk (2022, Zenodo 6448595), the Chan "
          "lab, Northwestern University (Zenodo 4556331), Lauer et al. (2022, multi-animal DeepLabCut parenting "
          "labels, Zenodo 5851109), and points from the Bohacek lab's own DeepLabCut model on their published "
          "recordings (Zenodo 11235068 and 8186065), chosen where that model was sure. Because of the "
          "non-commercial sources, this model is for non-commercial use only.")


def unseen_lab_words(measured: dict | None) -> str:
    """The nose's error on labs never seen by a model trained the same way (a card's ``measured_error``), in
    words, or "" when the card has none."""
    labs = [v.get("nose") or {} for v in ((measured or {}).get("labs") or {}).values()]
    labs = [v for v in labs if v.get("mean_px") is not None]
    if not labs:
        return ""
    px = " and ".join(f"{float(v['mean_px']):.1f}" for v in labs)
    pct = " and ".join(f"{float(v['mean_pct_length']):.1f}" for v in labs if v.get("mean_pct_length") is not None)
    words = (f"nose error {px} px on {len(labs)} labs that a model trained the same way never saw"
             if len(labs) > 1 else f"nose error {px} px on a lab that a model trained the same way never saw")
    return words + (f" ({pct}% of the animal's length)" if pct else "")


def models_dir() -> Path:
    frozen = getattr(sys, "_MEIPASS", None)
    if frozen:
        return Path(frozen) / "vole_models"
    return Path(__file__).resolve().parent / "models"


def general_model_path() -> Path | None:
    """The general model's ``.onnx`` file, or None when this copy of Vole has none."""
    p = models_dir() / f"{NAME}.onnx"
    return p if p.is_file() and p.with_suffix(".json").is_file() else None


# plain words for the points of the shipped model's skeleton (left and right of a pair become "both ...")
POINT_WORDS = {"nose": "nose", "head_midpoint": "middle of the head", "neck": "neck", "ear": "ears",
               "mouse_center": "body centre", "body_centre": "body centre", "midside": "flanks", "hip": "hips",
               "tail_base": "tail base"}


def points_in_words(points: list[str]) -> str:
    """A skeleton's points in plain words, in order, a left and right pair said once ("both ears"):
    "11 points on each animal: the nose, the middle of the head, ... and the tail base"."""
    said: list[str] = []
    for name in points:
        side = name.startswith(("left_", "right_"))
        base = name.split("_", 1)[1] if side else name
        words = POINT_WORDS.get(base, base.replace("_", " "))
        words = f"both {words}" if side else f"the {words}"
        if words not in said:
            said.append(words)
    if not said:
        return ""
    listed = said[0] if len(said) == 1 else ", ".join(said[:-1]) + " and " + said[-1]
    return f"{len(points)} point{'s' if len(points) != 1 else ''} on each animal: {listed}"


def general_points() -> list[str]:
    """The points the shipped general model finds (from its card), or [] when this copy has none."""
    import json

    path = general_model_path()
    if path is None:
        return []
    try:
        card = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return list((card.get("skeleton") or {}).get("points") or [])


def install(onnx_path: str | Path, card: dict) -> Path:
    """Copy a trained model into place as the general model, its card with the data credit."""
    import json
    import shutil

    dst = models_dir()
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy(onnx_path, dst / f"{NAME}.onnx")
    card = {**card, "name": "General mouse model, top view", "data_credit": CREDIT}
    (dst / f"{NAME}.json").write_text(json.dumps(card, indent=1), encoding="utf-8")
    return dst / f"{NAME}.onnx"
