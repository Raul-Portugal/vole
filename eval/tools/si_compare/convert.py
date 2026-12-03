"""Every tool's output for one video as the same arrays (run in that tool's environment):

    python convert.py dlc   FILE.h5  OUT.npz   # DeepLabCut (SuperAnimal or a trained project; tracks or not)
    python convert.py sleap FILE.slp OUT.npz   # SLEAP predictions (tracks when tracked)
    python convert.py vole  FILE.h5  OUT.npz   # a Vole track file

OUT.npz: ``names`` (points), ``pos`` (frames, animals, points, 2) video pixels with NaN where not given, ``conf``
(frames, animals, points) the tool's own confidence (NaN where it gives none), ``n_frames``.
Frames are numbered as the video's frames in presentation order (0 = the first).
"""

import sys
from pathlib import Path

import numpy as np


def dlc(path: Path, n_frames: int | None = None) -> dict:
    import pandas as pd

    df = pd.read_hdf(path)
    inds = list(dict.fromkeys(df.columns.get_level_values("individuals")))
    names = list(dict.fromkeys(df.columns.get_level_values("bodyparts")))
    idx = np.asarray(df.index if not isinstance(df.index, pd.MultiIndex) else range(len(df)), int)
    t = int(idx.max()) + 1
    pos = np.full((t, len(inds), len(names), 2), np.nan, np.float32)
    conf = np.full((t, len(inds), len(names)), np.nan, np.float32)
    flat = df.droplevel("scorer", axis=1)
    have = set(flat.columns)
    for i, ind in enumerate(inds):
        for k, nm in enumerate(names):
            if (ind, nm, "x") not in have:
                continue
            pos[idx, i, k, 0] = flat[(ind, nm, "x")].values
            pos[idx, i, k, 1] = flat[(ind, nm, "y")].values
            if (ind, nm, "likelihood") in have:
                conf[idx, i, k] = flat[(ind, nm, "likelihood")].values
    # DeepLabCut writes -1 (position and likelihood) for an animal it did not detect: not given
    gone = conf < 0
    pos[gone] = np.nan
    conf[gone] = np.nan
    return {"names": np.array(names), "pos": pos, "conf": conf, "individuals": np.array(inds)}


def sleap(path: Path) -> dict:
    import sleap_io as sio

    lab = sio.load_slp(str(path))
    names = list(lab.skeletons[0].node_names)
    tracks = lab.tracks
    n_t = max(lab.video.shape[0] if lab.video.shape else 0, max(lf.frame_idx for lf in lab.labeled_frames) + 1)
    n_i = max(len(tracks), 2)
    pos = np.full((n_t, n_i, len(names), 2), np.nan, np.float32)
    conf = np.full((n_t, n_i, len(names)), np.nan, np.float32)
    untracked = 0
    for lf in lab.labeled_frames:
        free = [i for i in range(n_i)]
        for inst in lf.instances:
            if inst.track is not None and inst.track in tracks:
                i = tracks.index(inst.track)
            else:
                untracked += 1
                i = next((j for j in free if np.isnan(pos[lf.frame_idx, j, 0, 0])), None)
                if i is None:
                    continue
            if i in free:
                free.remove(i)
            a = inst.numpy(scores=True) if hasattr(inst, "score") else inst.numpy()
            pos[lf.frame_idx, i] = a[:, :2]
            if a.shape[1] > 2:
                conf[lf.frame_idx, i] = a[:, 2]
    print("sleap tracks", [t.name for t in tracks], "instances without a track", untracked)
    return {"names": np.array(names), "pos": pos, "conf": conf, "individuals": np.array([t.name for t in tracks])}


def vole(path: Path) -> dict:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
    from vole.tracks.io import load_tracks

    t = load_tracks(path)
    n = int(t.frame.max()) + 1
    pos = np.full((n, t.n_individuals, len(t.keypoints), 2), np.nan, np.float32)
    conf = np.full((n, t.n_individuals, len(t.keypoints)), np.nan, np.float32)
    pos[t.frame] = t.position
    conf[t.frame] = t.confidence
    return {"names": np.array(t.keypoints), "pos": pos, "conf": conf, "individuals": np.array(t.individuals)}


if __name__ == "__main__":
    kind, src, dst = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    d = {"dlc": dlc, "sleap": sleap, "vole": vole}[kind](src)
    d["n_frames"] = d["pos"].shape[0]
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst, **d)
    print(dst.name, d["pos"].shape, list(d["names"])[:12])
