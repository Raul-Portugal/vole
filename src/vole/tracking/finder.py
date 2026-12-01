"""Finding the animal by how it looks, with a small learned model (no PyTorch needed to run).

The fast tracker finds an animal by how much it differs from the empty arena. Where the animal is about as bright
as its floor (a white mouse on white bedding, CalMS21's white intruder on light bedding) or where the floor itself
changes, that difference is faint or misleading. This module asks a small network instead, trained by
``vole.tracking.finder_train`` on other labs' pictures with every mouse outlined by a person (DAMM, CC BY 4.0), and
runs it through ONNX Runtime:

* the tracker's working picture (already shrunk so that an animal is about ``LENGTH`` pixels long) is cut to the
  floor's bounding box with a margin, and scaled to its own median and spread, so lighting and coat matter less;
* the network gives, for every pixel, how likely it is to be part of an animal's body (the tail is not part of the
  body: the people who outlined DAMM's mice left it out);
* ``animal_map`` returns that likelihood at the working picture's size, 0 outside the box.

The tracker turns the map into candidates exactly as it does the brightness difference (``segment.scan_frame``
with ``learned``). Which way of finding a video uses is chosen from a few frames before tracking
(``choose_finder``).
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

LENGTH = 40.0  # an animal's length, in pixels of the picture the network sees (the tracker's working size)
OUT_STRIDE = 2  # the network's map is at half the picture's size
MULTIPLE = 32  # the picture's sides are padded to a multiple of this (up to five halvings)
MARGIN_LENGTHS = 1.0  # the floor's bounding box is grown by this many animal lengths
SCORE = 100.0  # the map is scaled to this, so it reads like grey levels in the tracker (a pixel at 0.5 = 50)

MODEL_NAME = "mouse_finder"


THREADS = 4  # processor threads for one finder, as OpenCV's cap in tracking (several videos may run at once)


@lru_cache(maxsize=8)
def _sha256(path: str, size: int, mtime: float) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def model_identity(path: str | Path) -> dict:
    """The finder file's name and checksum, for the run record (a run repeats exactly only with the same network)."""
    p = Path(path)
    st = p.stat()
    return {"file": p.name, "sha256": _sha256(str(p), st.st_size, st.st_mtime)}


def default_model_path() -> Path | None:
    """The finder shipped with Vole, or None when it is not installed (it is not in git)."""
    env = os.environ.get("VOLE_FINDER_MODEL")
    if env:
        return Path(env) if Path(env).exists() else None
    from vole.pose.general import models_dir

    p = models_dir() / f"{MODEL_NAME}.onnx"
    return p if p.is_file() else None


@dataclass(frozen=True)
class FinderBox:
    """The part of the working picture the network looks at: rows y0:y1, columns x0:x1, padded."""

    x0: int
    y0: int
    x1: int
    y1: int

    @classmethod
    def around(cls, floor: np.ndarray | None, shape: tuple[int, int], length_px: float) -> FinderBox:
        h, w = shape
        if floor is None or not floor.any():
            return cls(0, 0, w, h)
        ys, xs = np.nonzero(floor)
        m = int(round(MARGIN_LENGTHS * length_px))
        return cls(max(0, int(xs.min()) - m), max(0, int(ys.min()) - m), min(w, int(xs.max()) + 1 + m),
                   min(h, int(ys.max()) + 1 + m))


class Finder:
    """The learned finder, loaded once per video (ONNX Runtime on the processor)."""

    def __init__(self, path: str | Path | None = None, threads: int | None = None) -> None:
        import onnxruntime as ort

        path = Path(path) if path is not None else default_model_path()
        if path is None:
            raise FileNotFoundError("the learned finder (mouse_finder.onnx) is not installed")
        self.path = path
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(threads or min(THREADS, os.cpu_count() or 1))
        self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.channels = int(inp.shape[1]) if isinstance(inp.shape[1], int) else 1
        card = path.with_suffix(".json")
        self.card = json.loads(card.read_text(encoding="utf-8")) if card.exists() else {}

    def animal_map(self, small: np.ndarray, box: FinderBox, region: np.ndarray | None = None,
                   empty: np.ndarray | None = None) -> np.ndarray:
        """How likely each pixel of the working picture ``small`` is an animal's body, 0..1, float32 (H, W);
        0 outside ``box``. ``region`` (the floor) sets the picture's median and spread. ``empty`` is the empty
        arena at the same size (the tracker's learned background), for a finder that also sees the difference
        from it; without it that channel is zero."""
        h, w = small.shape[:2]
        crop = small[box.y0:box.y1, box.x0:box.x1].astype(np.float32)
        reg = None if region is None else region[box.y0:box.y1, box.x0:box.x1]
        vals = crop[reg] if reg is not None and reg.any() else crop
        med = float(np.median(vals))
        spread = float(np.percentile(np.abs(vals - med), 90)) + 1.0
        chans = [(crop - med) / spread]
        if self.channels == 2:
            if empty is None:
                chans.append(np.zeros_like(crop))
            else:
                e = empty[box.y0:box.y1, box.x0:box.x1].astype(np.float32)
                ev = e[reg] if reg is not None and reg.any() else e
                gain = float(np.median(vals)) / max(float(np.median(ev)), 1.0)  # the room's light may have changed
                chans.append(cv2.GaussianBlur(crop - gain * e, (0, 0), 1.0) / spread)
        x = np.stack(chans)
        ch, cw = crop.shape
        ph, pw = -ch % MULTIPLE, -cw % MULTIPLE
        if ph or pw:
            x = np.stack([cv2.copyMakeBorder(c, 0, ph, 0, pw, cv2.BORDER_REFLECT) for c in x])
        logit = self.session.run(None, {self.input_name: x[None].astype(np.float32)})[0][0, 0]
        p = 1.0 / (1.0 + np.exp(-logit))
        p = cv2.resize(p, (x.shape[2], x.shape[1]), interpolation=cv2.INTER_LINEAR)[:ch, :cw]
        out = np.zeros((h, w), np.float32)
        out[box.y0:box.y1, box.x0:box.x1] = p
        return out
