"""The learned finder (docs/PARITY.md, P6), trained and checked on DAMM's outlined mice (Kaul et al. 2024, CC BY 4.0).

    uv run --extra train python eval/tools/finder_damm.py pictures [--all]   # pictures -> eval/out/finder/ (once)
    uv run --extra train python eval/tools/finder_damm.py train [--steps N] [--out PATH] [--all]
    uv run python eval/tools/finder_damm.py check MODEL.onnx

Data: eval/data/damm/detection_datasets/ (see ``split_damm.py``). Sets left out of training, for checking:
the lab whose videos make DAMM's tracking clips (``golden_*``), ``mars_multi`` (CalMS21's cage), and the white
mice on white bedding seen from above (``top_white_*``: the set-up of DAMM's ``top_white_iphone_3`` tracking
clip); the rat set is left out always. ``--all`` trains on every mouse set (the model that ships).

``check`` runs the network on every held-out picture at the length of its mice and reports, per set: mice found
(a mouse is found when the predicted body covers at least half of its outline), overlap of found mice with
their outlines (IoU of the predicted region joined to the mouse), and false finds per picture (a predicted
region of at least a fifth of a mouse's area that touches no outlined mouse).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "eval" / "tools"))

import split_damm as sd  # noqa: E402

OUT = REPO / "eval" / "out" / "finder"
RESULTS = REPO / "eval" / "results" / "finder"
HELD_OUT = ("golden_", "mars_multi", "top_white_")
LEAVE_OUT = ("mcdannald_rat",)


def held_out(d: Path) -> bool:
    return any(d.name.startswith(h) for h in HELD_OUT)


def empty_arenas(items: list) -> dict:
    """The empty arena behind a set's pictures, per picture size: the median of up to 60 pictures of that size (the
    mice move between pictures taken from one video). Sizes with fewer than 15 pictures get none."""
    by_size: dict = {}
    for path, h, w, _p in items:
        by_size.setdefault((h, w), []).append(path)
    out = {}
    for size, paths in by_size.items():
        if len(paths) < 15:
            continue
        pick = [paths[k] for k in np.linspace(0, len(paths) - 1, min(60, len(paths))).astype(int)]
        stack = [im for im in (cv2.imread(str(q), cv2.IMREAD_GRAYSCALE) for q in pick) if im is not None
                 and im.shape == size]
        if len(stack) >= 15:
            out[size] = np.median(np.stack(stack), 0).astype(np.uint8)
    return out


BACKGROUND_MATCH = 12.0  # grey levels: away from the mice, a picture differs from its empty arena by less than this


def matches(img: np.ndarray, bg: np.ndarray, lab: np.ndarray, length: float) -> bool:
    """Does the empty arena fit this picture (the same camera, still)? Judged away from the mice: the 75th
    percentile of the difference, after matching overall brightness."""
    k = 2 * int(0.3 * length) + 1
    away = cv2.dilate((lab > 0).astype(np.uint8), np.ones((k, k), np.uint8)) == 0
    a, b = img[away].astype(np.float32), bg[away].astype(np.float32)
    gain = np.median(a) / max(np.median(b), 1.0)
    return float(np.percentile(np.abs(a - gain * b), 75)) < BACKGROUND_MATCH


def make_pictures(every_set: bool) -> Path:
    from vole.tracking.finder_train import STORE_LENGTH, Pictures

    OUT.mkdir(parents=True, exist_ok=True)
    pics = Pictures()
    started = time.monotonic()
    for d in sd.sets():
        if any(d.name.startswith(x) for x in LEAVE_OUT) or (held_out(d) and not every_set):
            continue
        gi = len(pics.names)
        pics.names.append(d.name)
        n0 = len(pics)
        items = list(sd.images(d))
        backgrounds = empty_arenas(items)
        with_bg = 0
        for path, _h, _w, polys in items:
            img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            lab = sd.label_map(img.shape[0], img.shape[1], polys)
            L = float(np.median([sd.length_of(p) for p in polys]))
            if L < 12:
                continue
            s = STORE_LENGTH / L
            size = (max(16, round(img.shape[1] * s)), max(16, round(img.shape[0] * s)))
            interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
            g = cv2.resize(img, size, interpolation=interp)
            lb = cv2.resize(lab, size, interpolation=cv2.INTER_NEAREST)
            bg = backgrounds.get(img.shape)
            if bg is not None and not matches(img, bg, lab, L):
                bg = None
            with_bg += bg is not None
            pics.add(g, lb, gi, None if bg is None else cv2.resize(bg, size, interpolation=interp))
        print(f"{d.name}: {len(pics) - n0} pictures, {with_bg} with an empty arena "
              f"({time.monotonic() - started:.0f} s)", flush=True)
    path = OUT / ("pictures_all.npz" if every_set else "pictures.npz")
    pics.save(path)
    print("pictures:", len(pics), "MB:", round(sum(map(len, pics.gray)) / 1e6))
    return path


def train(steps: int, out: Path, every_set: bool, arch: str = "unet", width: int = 24, in_ch: int = 1) -> None:
    import torch

    from vole.tracking.finder import LENGTH, OUT_STRIDE
    from vole.tracking.finder_train import FinderTrainSettings, Pictures, export_onnx, train_finder

    pics = Pictures.load(OUT / ("pictures_all.npz" if every_set else "pictures.npz"))
    print("pictures:", len(pics), "sets:", len(pics.names), flush=True)
    model, info = train_finder(pics, FinderTrainSettings(steps=steps, arch=arch, width=width, in_ch=in_ch))
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out.with_suffix(".pt"))
    export_onnx(model, out)
    card = {"name": "mouse_finder", "length_px": LENGTH, "out_stride": OUT_STRIDE,
            "trained_on": "DAMM detection sets (Kaul et al. 2024, Sci Rep; CC BY 4.0), every mouse outlined by a "
                          "person" + ("" if every_set else f"; held out: {', '.join(HELD_OUT)}"),
            "licence": "weights: part of Vole; training pictures CC BY 4.0 (credit: Kaul et al. 2024, DAMM)",
            "sets": pics.names, "pictures": len(pics), **info}
    out.with_suffix(".json").write_text(json.dumps(card, indent=1), encoding="utf-8")
    print("saved", out)


def check(model_path: Path) -> dict:
    from vole.tracking.finder import LENGTH, Finder, FinderBox

    finder = Finder(model_path)
    per_set: dict[str, dict] = {}
    for d in sd.sets():
        if not held_out(d):
            continue
        found = total = fp = n_pics = with_bg = 0
        ious: list[float] = []
        items = list(sd.images(d))
        backgrounds = empty_arenas(items) if finder.channels == 2 else {}
        for path, _h, _w, polys in items:
            img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            lab = sd.label_map(img.shape[0], img.shape[1], polys)
            L = float(np.median([sd.length_of(p) for p in polys]))
            s = LENGTH / L
            size = (max(16, round(img.shape[1] * s)), max(16, round(img.shape[0] * s)))
            g = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
            lb = cv2.resize(lab, size, interpolation=cv2.INTER_NEAREST)
            bg = backgrounds.get(img.shape)
            if bg is not None and not matches(img, bg, lab, L):
                bg = None
            if bg is not None:
                bg = cv2.resize(bg, size, interpolation=cv2.INTER_AREA)
                with_bg += 1
            p = finder.animal_map(g, FinderBox(0, 0, size[0], size[1]), empty=bg)
            pred = p > 0.5
            n, comp = cv2.connectedComponents(pred.astype(np.uint8), connectivity=8)
            n_pics += 1
            mouse_area = 0.09 * LENGTH**2
            for k in range(1, int(lb.max()) + 1):
                m = lb == k
                if m.sum() < 10:
                    continue
                total += 1
                if (pred & m).sum() >= 0.5 * m.sum():
                    found += 1
                    ids = np.unique(comp[m & pred])
                    region = np.isin(comp, ids[ids > 0])
                    ious.append(float((region & m).sum() / (region | m).sum()))
            for j in range(1, n):
                r = comp == j
                if r.sum() >= 0.2 * mouse_area and not (r & (lb > 0)).any():
                    fp += 1
        per_set[d.name] = {"pictures": n_pics, "mice": total, "found": round(found / max(total, 1), 3),
                           "iou_median": round(float(np.median(ious)), 3) if ious else None,
                           "false_finds_per_picture": round(fp / max(n_pics, 1), 3), "with_empty_arena": with_bg}
        print(d.name, per_set[d.name], flush=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    res = {"model": str(model_path), "held_out_sets": per_set}
    (RESULTS / f"check_{model_path.stem}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["pictures", "train", "check"])
    ap.add_argument("model", nargs="?")
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--out", type=Path, default=OUT / "mouse_finder_heldout.onnx")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--arch", default="unet", choices=["unet", "fast"])
    ap.add_argument("--width", type=int, default=24)
    ap.add_argument("--in-ch", type=int, default=1, choices=[1, 2])
    a = ap.parse_args()
    if a.what == "pictures":
        make_pictures(a.all)
    elif a.what == "train":
        train(a.steps, a.out, a.all, a.arch, a.width, a.in_ch)
    else:
        check(Path(a.model))


if __name__ == "__main__":
    main()
