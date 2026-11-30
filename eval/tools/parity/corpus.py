"""The labelled sources of the pose benchmark and of the general model, in one skeleton (docs/PARITY.md, P0-P2).

Every source is mapped onto SuperAnimal-TopViewMouse's 27 point names (``POINTS``), so Vole's model, SuperAnimal
and the test sets share names. A source teaches only the points it labels (the others are missing and count for
nothing in training). Ears are where labs disagree most (docs/notes/pose-model-needs-several-labs-labels.md);
a source's ears are kept only where ``EARS_OK`` says they mean the same thing.

Roles (docs/PARITY.md section 3):
* in SuperAnimal's own training data (TopViewMouse-5K): DLC open field, TriMouse, Chan lab ("BlackMice"), the
  Bohacek lab, and six others. Testing SuperAnimal there is not zero-shot, except where the SuperAnimal paper held
  a set out (DLC open field, TriMouse: its published numbers).
* never seen by SuperAnimal: Labouesse 2022, Parenting (the adult mouse). Both models are tested there zero-shot.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))

from vole.pose.labels import Skeleton  # noqa: E402

DATA = REPO / "eval" / "data"

POINTS = ["nose", "left_ear", "right_ear", "left_ear_tip", "right_ear_tip", "left_eye", "right_eye", "neck",
          "mid_back", "mouse_center", "mid_backend", "mid_backend2", "mid_backend3", "tail_base", "tail1", "tail2",
          "tail3", "tail4", "tail5", "left_shoulder", "left_midside", "left_hip", "right_shoulder", "right_midside",
          "right_hip", "tail_end", "head_midpoint"]
PAIRS = [("left_ear", "right_ear"), ("left_ear_tip", "right_ear_tip"), ("left_eye", "right_eye"),
         ("left_shoulder", "right_shoulder"), ("left_midside", "right_midside"), ("left_hip", "right_hip")]
SKELETON = Skeleton("mouse_topview_27", POINTS, PAIRS, ("nose", "tail_base"),
                    {"nose": "nose", "tail_base": "tail_base", "body_centre": "mouse_center"})

# source point names -> ours
MAPS: dict[str, dict[str, str]] = {
    "dlc_openfield": {"snout": "nose", "leftear": "left_ear", "rightear": "right_ear", "tailbase": "tail_base"},
    # Labouesse's sides sit at 0.63 of the length, where TopViewMouse-5K puts the Golden lab's mid-sides
    "labouesse": {"Nose": "nose", "LeftEar": "left_ear", "RightEar": "right_ear", "BodyCenter": "mouse_center",
                  "LeftLateralSide": "left_midside", "RightLateralSide": "right_midside", "TailBase": "tail_base",
                  "TailEnd": "tail_end"},
    # Chan's sides sit at 0.69 of the length: hips, as TopViewMouse-5K has them
    "chan": {"Nose": "nose", "Ear_left": "left_ear", "Ear_right": "right_ear", "Center": "mouse_center",
             "Lateral_left": "left_hip", "Lateral_right": "right_hip", "Tail_base": "tail_base",
             "Tail_end": "tail_end"},
    # maDLC TriMouse and Parenting adults (12 points), as SuperAnimal converted TriMouse in TopViewMouse-5K
    # (checked: the same pictures' points coincide); "shoulder" has no SuperAnimal point
    "trimouse": {"snout": "nose", "leftear": "left_ear", "rightear": "right_ear", "spine1": "neck",
                 "spine2": "mid_back", "spine3": "mouse_center", "spine4": "mid_backend", "tailbase": "tail_base",
                 "tail1": "tail1", "tail2": "tail2", "tailend": "tail_end"},
    # the Bohacek lab's 13 points (Sturman et al. 2020 and their later CC BY sets)
    "bohacek": {"nose": "nose", "headcentre": "head_midpoint", "neck": "neck", "earl": "left_ear",
                "earr": "right_ear", "bodycentre": "mouse_center", "bcl": "left_midside", "bcr": "right_midside",
                "hipl": "left_hip", "hipr": "right_hip", "tailbase": "tail_base", "tailcentre": "tail3",
                "tailtip": "tail_end"},
}
# Ears: the Chan lab's sit near the shoulders (head caps); its other points are used.
EARS_OK = {"dlc_openfield": True, "labouesse": True, "chan": False, "trimouse": True, "bohacek": True}

PROJECTS = {
    "dlc_openfield": DATA / "dlc-openfield" / "openfield-Pranav-2018-08-20",
    "labouesse": DATA / "labouesse_dlc" / "extracted",
    "chan": DATA / "chan_dlc",
    "trimouse": DATA / "trimouse" / "trimice-dlc-2021-06-22",
    "parenting": DATA / "parenting" / "pups-dlc-2021-03-24",
}


def mapping_for(source: str) -> dict[str, str]:
    m = dict(MAPS["trimouse" if source == "parenting" else source])
    if not EARS_OK.get(source, True):
        m = {k: v for k, v in m.items() if v not in ("left_ear", "right_ear")}
    return m


def renamed_testset(name: str, source: str, groups: list[str] | None = None) -> dict:
    """A test set of one DeepLabCut project in our point names (points it lacks are left out)."""
    from testsets import from_dlc_project

    ts = from_dlc_project(name, PROJECTS[source], groups,
                          individuals=("single",) if source == "parenting" else None)
    m = mapping_for(source)
    keep = [(k, m[p]) for k, p in enumerate(ts["points"]) if p in m]
    keep.sort(key=lambda kv: POINTS.index(kv[1]))
    out_images = []
    for im in ts["images"]:
        animals = [[a[k] for k, _ in keep] for a in im["animals"]]
        animals = [a for a in animals if sum(q is not None for q in a) >= 2]  # mouse points, not arena corners
        if animals:
            out_images.append({**im, "animals": animals})
    return {"name": name, "source": source, "points": [n for _, n in keep], "images": out_images}


TEST_SOURCES = {
    "labouesse": lambda n: renamed_testset(n, "labouesse"),
    "parenting_adult": lambda n: renamed_testset(n, "parenting"),
    "dlc_openfield": lambda n: renamed_testset(n, "dlc_openfield"),
    "trimouse": lambda n: renamed_testset(n, "trimouse"),
    "chan": lambda n: renamed_testset(n, "chan"),
    # SLEAP's mice_hc (Pereira et al. 2022): white mice in pairs, home cage; no licence stated; neither model saw it
    "mice_hc": lambda n: _sleap_hc(n, ("val", "test")),
    "mice_hc_train": lambda n: _sleap_hc(n, ("train",)),
}


def _sleap_hc(name: str, splits: tuple[str, ...]) -> dict:
    from testsets import from_sleap_pkg

    d = DATA / "sleap_mice_hc"
    return from_sleap_pkg(name, [d / f"{s}.pkg.slp" for s in splits], REPO / "eval/out/parity/mice_hc_images")


TVM = DATA / "topviewmouse5k" / "TopviewMouse5K"
TVM_SOURCE_NAMES = {"openfield-Pranav-2018-08-20": "dlc_openfield", "TriMouse": "trimouse",
                    "Chan Lab BlackMice": "chan"}  # TopViewMouse-5K's names for sources we also have elsewhere


def tvm_frames(exclude: tuple[str, ...] = (), only: tuple[str, ...] | None = None) -> list:
    """TopViewMouse-5K (train and test splits together) as labelled frames in ``POINTS``, one per mouse.
    ``exclude`` / ``only`` take TopViewMouse-5K's source names or ours (``dlc_openfield``, ``trimouse``, ``chan``).
    A point counts only where its visibility is 2 (-1: the source has no such point; 0: not labelled)."""
    import json

    import numpy as np

    from vole.pose.labels import LabelledFrame

    def ours(src: str) -> str:
        return TVM_SOURCE_NAMES.get(src, src)

    frames = []
    for split in ("train", "test"):
        j = json.loads((TVM / "annotations" / f"{split}.json").read_text(encoding="utf-8"))
        names = j["categories"][0]["keypoints"]
        assert names == POINTS, names
        ims = {im["id"]: im for im in j["images"]}
        for a in j["annotations"]:
            im = ims[a["image_id"]]
            src = im.get("source_dataset", "?")
            if src in exclude or ours(src) in exclude:
                continue
            if only is not None and src not in only and ours(src) not in only:
                continue
            k = np.asarray(a["keypoints"], np.float32).reshape(-1, 3)
            xy = np.where((k[:, 2] == 2)[:, None], k[:, :2], np.nan).astype(np.float32)
            if np.isfinite(xy).all(1).sum() < 2:
                continue
            frames.append(LabelledFrame(xy, image=str(TVM / im["file_name"]), group=f"tvm:{src}",
                                        animal=str(a["id"])))
    return frames


def dlc_frames(source: str) -> list:
    """A DeepLabCut project of ours as labelled frames in ``POINTS`` (every animal; Parenting's adult only)."""
    import glob

    import numpy as np
    from testsets import read_labels

    from vole.pose.labels import LabelledFrame

    m = mapping_for(source)
    project = PROJECTS[source]
    out = []
    for csv in sorted(glob.glob(str(project / "labeled-data" / "*" / "CollectedData_*.csv"))):
        group = f"{source}:{Path(csv).parent.name}"
        for image, per in read_labels(csv):
            for ind, (pts, xy) in per.items():
                if source == "parenting" and ind != "single":
                    continue
                full = np.full((len(POINTS), 2), np.nan, np.float32)
                for k, p in enumerate(pts):
                    if p in m:
                        full[POINTS.index(m[p])] = xy[k]
                if np.isfinite(full).all(1).sum() >= 2:
                    out.append(LabelledFrame(full, image=str((project / image).resolve()), group=group, animal=ind))
    return out


def pseudo_frames(name: str) -> list:
    """Pseudo-labelled frames made by ``pseudo.py`` (``bohacek_11235068`` etc.), in ``POINTS``."""
    from vole.pose.labels import LabelStore

    st = LabelStore.load(DATA / "pseudo" / name / "labels.json")
    assert st.skeleton.points == POINTS
    return st.frames


MARS = DATA / "mars"
MARS_MAP = ["nose", "right_ear", "left_ear", "neck", "right_hip", "left_hip", "tail_base"]  # sides at 0.72: hips


def mars_frames(n_pictures: int = 3000, seed: int = 0) -> list:
    """MARS top-view pose annotations (Segalin et al. 2021; CaltechDATA 10.22002/D1.2011, CC BY-NC 4.0): a black
    and a white mouse per picture, the median of five annotators per point; ``n_pictures`` drawn at random so this
    one source does not swamp the others. Tail middle and end are not given (MARS found them too noisy)."""
    import json

    import numpy as np

    from vole.pose.labels import LabelledFrame

    recs = json.loads((MARS / "MARS_keypoints_top.json").read_text(encoding="utf-8"))
    rng = np.random.default_rng(seed)
    pick = sorted(rng.choice(len(recs), size=min(n_pictures, len(recs)), replace=False))
    img_dir = MARS / "raw_images_top"
    out = []
    for i in pick:
        r = recs[i]
        path = img_dir / r["filename"]
        for mouse, c in r["coords"].items():
            xy = np.full((len(POINTS), 2), np.nan, np.float32)
            for k, name in enumerate(MARS_MAP):
                xy[POINTS.index(name)] = (c["x"][k], c["y"][k])
            out.append(LabelledFrame(xy, image=str(path), group="mars", animal=mouse))
    return out
