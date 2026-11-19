"""The general top-view mouse model that ships with Vole, if it was built.

It is trained by ``eval/tools/pose_general.py`` on openly licensed hand-labelled frames of three laboratories
(the DeepLabCut open-field labels, Mathis et al. 2018, Zenodo 4008504; Labouesse et al. 2022, Zenodo 6448595;
the Chan lab's open-field labels, Zenodo 4556331, nose and tail base only; all CC BY 4.0) and installed here as ``general_mouse_topview.onnx`` with its card (``.json``), which credits
the data and records its measured error. The ``.onnx`` file is not kept in git (it is rebuilt from the public
data by that script); the packaged application carries it.
"""

from __future__ import annotations

import sys
from pathlib import Path

NAME = "general_mouse_topview"
CREDIT = ("Trained on hand-labelled frames shared under CC BY 4.0 by Mathis et al. (2018, DeepLabCut open-field "
          "labels, Zenodo 4008504), Labouesse, Gershbaum, Greenwald & Kellendonk (2022, Zenodo 6448595) and the "
          "Chan lab, Northwestern University (DeepLabCut open-field model and labels, Zenodo 4556331).")


def models_dir() -> Path:
    frozen = getattr(sys, "_MEIPASS", None)
    if frozen:
        return Path(frozen) / "vole_models"
    return Path(__file__).resolve().parent / "models"


def general_model_path() -> Path | None:
    """The general model's ``.onnx`` file, or None when this copy of Vole has none."""
    p = models_dir() / f"{NAME}.onnx"
    return p if p.is_file() and p.with_suffix(".json").is_file() else None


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
