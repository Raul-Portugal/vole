"""Test sets of hand-labelled pictures for the pose benchmark (docs/PARITY.md, P0).

    uv run python eval/tools/parity/testsets.py

Writes ``eval/out/parity/testsets/<name>.json`` (format in ``score.py``) for each labelled source a model can be
tested on, every animal of a picture included, and a ``<name>_images.txt`` list for the other tools' runners. The
sources and their roles are in ``corpus.py``.
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

OUT = REPO / "eval" / "out" / "parity" / "testsets"


def read_labels(csv: str | Path) -> tuple[list[str], list[tuple[str, dict[str, np.ndarray]]]]:
    """A DeepLabCut ``CollectedData`` CSV, every individual kept (``single`` too: in maDLC projects it is an
    animal with its own points, e.g. the adult of the Parenting set). Returns the point names of the animals
    and per picture ``(image, {individual: (points, 2)})``; one individual's points are the names it labels."""
    import csv as _csv

    with open(csv, newline="", encoding="utf-8") as fh:
        rows = list(_csv.reader(fh))
    head = {}
    for r in rows[:4]:
        key = next((c.strip() for c in r if c.strip()), "")
        if key in ("scorer", "individuals", "bodyparts", "coords"):
            head[key] = r
    n_head = len(head)
    parts, coords = head["bodyparts"], head["coords"]
    inds = head.get("individuals")
    first = next(c for c in range(len(parts)) if coords[c].strip().lower() in ("x", "y"))
    cols: dict[str, dict[str, dict[str, int]]] = {}
    for c in range(first, len(parts)):
        ind = inds[c] if inds else "animal_1"
        cols.setdefault(ind, {}).setdefault(parts[c], {})[coords[c].strip().lower()] = c
    frames = []
    for row in rows[n_head:]:
        if not row or not any(x.strip() for x in row[:first]):
            continue
        image = "/".join(x.strip() for x in row[:first] if x.strip()).replace("\\", "/")
        per = {}
        for ind, pts in cols.items():
            a = np.full((len(pts), 2), np.nan)
            for k, (_, kc) in enumerate(pts.items()):
                for j, ax in enumerate(("x", "y")):
                    v = row[kc[ax]].strip() if kc.get(ax, 10**9) < len(row) else ""
                    a[k, j] = float(v) if v else np.nan
            per[ind] = (list(pts), a)
        frames.append((image, per))
    return frames


def from_dlc_project(name: str, project: Path, groups: list[str] | None = None,
                     drop_points: tuple[str, ...] = (), individuals: tuple[str, ...] | None = None) -> dict:
    """A test set from a DeepLabCut project's ``CollectedData_*.csv`` files (single or multi-animal). Only
    individuals labelling the most common point set are kept (pups with their own points are left out)."""
    images = []
    points: list[str] | None = None
    for csv in sorted(glob.glob(str(project / "labeled-data" / "*" / "CollectedData_*.csv"))):
        group = Path(csv).parent.name
        if groups is not None and group not in groups:
            continue
        frames = read_labels(csv)
        if individuals is not None:
            frames = [(im, {k: v for k, v in per.items() if k in individuals}) for im, per in frames]
        if points is None:  # the animals' point set: the one the most individuals use
            sets: dict[tuple, int] = {}
            for _, per in frames[:1]:
                for pts, _ in per.values():
                    sets[tuple(pts)] = sets.get(tuple(pts), 0) + 1
            points = [p for p in max(sets, key=lambda s: (sets[s], len(s))) if p not in drop_points]
        for image, per in frames:
            animals = []
            for pts, xy in per.values():
                if [p for p in pts if p not in drop_points] != points:
                    continue
                xy = xy[[pts.index(p) for p in points]]
                if np.isfinite(xy).all(1).sum() < 2:
                    continue
                animals.append([None if not np.isfinite(q).all() else [round(float(q[0]), 3), round(float(q[1]), 3)]
                                for q in xy])
            if animals:
                images.append({"image": str((project / image).resolve()), "group": group, "animals": animals})
    return {"name": name, "points": points or [], "images": images}


SLEAP_NAMES = {"snout": "nose", "earL": "left_ear", "earR": "right_ear", "tb": "tail_base", "tt": "tail_end"}


def from_sleap_pkg(name: str, files: list[Path], out_images: Path) -> dict:
    """A test set from SLEAP ``.pkg.slp`` files (labels with the pictures inside). People's labelled instances
    only (``instance_type`` 0; predictions are skipped); the pictures are written to ``out_images`` as PNG.
    Each file's video becomes a group ``<file>_v<video>``; files from a random split share recordings."""
    import h5py

    out_images.mkdir(parents=True, exist_ok=True)
    images, points = [], None
    for path in files:
        tag = Path(path).name.split(".")[0]
        with h5py.File(path, "r") as f:
            md = json.loads(f["metadata"].attrs["json"])
            sk = md["skeletons"][0]
            nodes = [md["nodes"][n["id"] if isinstance(n, dict) else n]["name"] for n in sk["nodes"]]
            names = [SLEAP_NAMES.get(n, n) for n in nodes]
            if points is None:
                points = names
            elif names != points:
                raise ValueError(f"{path}: skeleton {names} differs from {points}")
            inst, pts = f["instances"][:], f["points"][:]
            for fr in f["frames"][:]:
                v, idx = int(fr["video"]), int(fr["frame_idx"])
                numbers = list(f[f"video{v}/frame_numbers"][:])
                img_path = out_images / f"{tag}_v{v}_f{idx}.png"
                if not img_path.exists():
                    img_path.write_bytes(bytes(f[f"video{v}/video"][numbers.index(idx)]))
                animals = []
                for row in inst[int(fr["instance_id_start"]):int(fr["instance_id_end"])]:
                    if int(row["instance_type"]) != 0:
                        continue
                    pp = pts[int(row["point_id_start"]):int(row["point_id_end"])]
                    a = [[round(float(q["x"]), 3), round(float(q["y"]), 3)]
                         if q["visible"] and np.isfinite(q["x"]) and np.isfinite(q["y"]) else None for q in pp]
                    if sum(q is not None for q in a) >= 2:
                        animals.append(a)
                if animals:
                    images.append({"image": str(img_path.resolve()), "group": f"{tag}_v{v}", "animals": animals})
    return {"name": name, "points": points or [], "images": images}


def write(ts: dict) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"{ts['name']}.json"
    p.write_text(json.dumps(ts), encoding="utf-8")
    (OUT / f"{ts['name']}_images.txt").write_text("\n".join(im["image"] for im in ts["images"]) + "\n",
                                                   encoding="utf-8")
    n_a = sum(len(im["animals"]) for im in ts["images"])
    print(f"{ts['name']}: {len(ts['images'])} pictures, {n_a} animals, points {ts['points']}")
    return p


def main() -> int:
    from corpus import TEST_SOURCES

    for name, make in TEST_SOURCES.items():
        write(make(name))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
