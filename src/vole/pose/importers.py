"""Bring other tools' pose results and labels into Vole.

Supported:

* DeepLabCut **results** (``...DLC_resnet50_...csv``): single-animal (3 header rows) and
  multi-animal (4 header rows, with an ``individuals`` row).
* DeepLabCut **labelled frames** (``CollectedData_<scorer>.csv``): for training Vole's own model.
* SLEAP **analysis files** (``.h5`` from SLEAP's "Export Analysis HDF5"): datasets ``tracks``
  ``(animals, 2, points, frames)``, ``node_names``, ``track_names``, optional ``point_scores``.

DeepLabCut's ``.h5`` files are pandas tables whose column names are stored as Python pickles; we
never unpickle files from elsewhere, so for DeepLabCut the ``.csv`` is the file to import (DeepLabCut
writes it with ``save_as_csv=True`` or ``deeplabcut.analyze_videos_converth5_to_csv``).

Neither tool stores time. A result row is the frame number as *their* video reader counted it, and
time comes from Vole's own reading of the video's timestamps (``docs/notes/time-comes-from-frame-
timestamps.md``). On Sturman et al.'s videos DeepLabCut's rows sat 0 to 3 frames after the true frames
(``eval/results/sturman_dlc/``), so ``frame_offset`` exists and is recorded in the tracks.
"""

from __future__ import annotations

import csv
import math
import os
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from vole.tracks.model import BODY_CENTRE, NOSE, TAIL_BASE, FrameState, Tracks

# Names other tools commonly give Vole's three standard points (lower case, no separators).
_STANDARD_ALIASES: dict[str, tuple[str, ...]] = {
    NOSE: ("nose", "snout"),
    TAIL_BASE: ("tailbase", "tail_base", "tail1", "tailstart", "tailroot"),
    BODY_CENTRE: (
        "bodycentre", "bodycenter", "body_centre", "body_center", "mousecenter", "mouse_center", "mousecentre",
        "centroid", "midback", "mid_back",
        "spine2", "backcentre", "backcenter", "torso", "thorax",
    ),
}


def _squash(name: str) -> str:
    return name.lower().replace("_", "").replace("-", "").replace(" ", "")


def guess_standard_points(names: list[str]) -> dict[str, str]:
    """Map Vole's standard points to the given names where the name is unambiguous.

    Returns ``{vole_name: their_name}``. Ambiguous names such as ``centre`` (an arena centre in
    Sturman et al.'s files) are never guessed: the user maps them.
    """
    squashed = {_squash(n): n for n in names}
    out: dict[str, str] = {}
    for vole_name, aliases in _STANDARD_ALIASES.items():
        for a in aliases:
            if _squash(a) in squashed:
                out[vole_name] = squashed[_squash(a)]
                break
    return out


class ImportProblem(ValueError):
    """A file that cannot be imported, with the reason in plain words."""


@dataclass
class PoseTable:
    """Points as read from another tool, before they meet a video.

    ``xy`` is ``(rows, animals, points, 2)`` pixels, ``score`` ``(rows, animals, points)`` (NaN when
    the tool gives none). Row ``r`` is the tool's frame number ``r``.
    """

    source: str
    path: str
    individuals: list[str]
    points: list[str]
    xy: np.ndarray
    score: np.ndarray
    notes: list[str] = field(default_factory=list)

    @property
    def n_rows(self) -> int:
        return self.xy.shape[0]


# ---------------------------------------------------------------------------------- DeepLabCut
def _read_csv_rows(path: Path) -> list[list[str]]:
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return list(csv.reader(fh))


def _header_rows(rows: list[list[str]]) -> dict[str, list[str]]:
    """The header rows of a DeepLabCut CSV, keyed by their first cell."""
    head: dict[str, list[str]] = {}
    for row in rows[:5]:
        if row and row[0].strip().lower() in ("scorer", "individuals", "bodyparts", "coords"):
            head[row[0].strip().lower()] = row
    return head


def _float(s: str) -> float:
    try:
        return float(s)
    except ValueError:
        return math.nan


def read_dlc_results(path: str | os.PathLike) -> PoseTable:
    """Read a DeepLabCut results CSV (single- or multi-animal)."""
    path = Path(path)
    if path.suffix.lower() in (".h5", ".hdf5", ".pickle"):
        raise ImportProblem(
            "DeepLabCut's .h5 file stores its column names as Python pickles, which Vole does not "
            "open from other programs. Import the .csv DeepLabCut writes beside it instead "
            "(analyze_videos with save_as_csv=True)."
        )
    rows = _read_csv_rows(path)
    head = _header_rows(rows)
    if "bodyparts" not in head or "coords" not in head:
        raise ImportProblem(f"{path.name} does not look like a DeepLabCut results file "
                            "(no 'bodyparts' and 'coords' header rows).")
    n_head = len(head)
    parts, coords = head["bodyparts"], head["coords"]
    animals_row = head.get("individuals")
    cols: dict[tuple[str, str], dict[str, int]] = {}
    order_i: list[str] = []
    order_p: list[str] = []
    for c in range(1, len(parts)):
        ind = animals_row[c] if animals_row else "animal_1"
        p, k = parts[c], coords[c].strip().lower()
        if ind == "single":  # multi-animal projects keep unique (non-animal) points here
            continue
        cols.setdefault((ind, p), {})[k] = c
        if ind not in order_i:
            order_i.append(ind)
        if p not in order_p:
            order_p.append(p)
    if not cols:
        raise ImportProblem(f"{path.name} has no point columns.")
    body = [r for r in rows[n_head:] if r and r[0].strip() != ""]
    xy = np.full((len(body), len(order_i), len(order_p), 2), np.nan, np.float32)
    score = np.full((len(body), len(order_i), len(order_p)), np.nan, np.float32)
    rows_idx = []
    for r, row in enumerate(body):
        try:
            rows_idx.append(int(float(row[0])))
        except ValueError:
            # labelled-data style index (a path); keep the order
            rows_idx.append(r)
        for (ind, p), kc in cols.items():
            i, k = order_i.index(ind), order_p.index(p)
            if "x" in kc and kc["x"] < len(row):
                xy[r, i, k, 0] = _float(row[kc["x"]])
            if "y" in kc and kc["y"] < len(row):
                xy[r, i, k, 1] = _float(row[kc["y"]])
            if "likelihood" in kc and kc["likelihood"] < len(row):
                score[r, i, k] = _float(row[kc["likelihood"]])
    idx = np.asarray(rows_idx)
    if len(idx) and not np.array_equal(idx, np.arange(len(idx))):
        if np.all(np.diff(idx) > 0) and idx[0] >= 0:  # rows given with gaps: place by number
            full_xy = np.full((idx[-1] + 1, *xy.shape[1:]), np.nan, np.float32)
            full_sc = np.full((idx[-1] + 1, *score.shape[1:]), np.nan, np.float32)
            full_xy[idx], full_sc[idx] = xy, score
            xy, score = full_xy, full_sc
    return PoseTable("DeepLabCut", str(path), order_i, order_p, xy, score)


@dataclass
class LabelledFrame:
    """One labelled frame: the image file and its points (NaN where not labelled)."""

    image: str  # path to the image, as stored by the tool
    xy: np.ndarray  # (animals, points, 2)


@dataclass
class LabelSet:
    source: str
    individuals: list[str]
    points: list[str]
    frames: list[LabelledFrame]


def read_dlc_labels(path: str | os.PathLike) -> LabelSet:
    """Read a DeepLabCut ``CollectedData_<scorer>.csv``.

    The index is either one column holding ``labeled-data/<video>/imgNNN.png`` (older projects) or
    three columns (``labeled-data``, video, image name; DeepLabCut 2.2 and later). Image paths are
    returned as written, relative to the DeepLabCut project folder.
    """
    path = Path(path)
    rows = _read_csv_rows(path)
    head = _header_rows(rows)
    if "bodyparts" not in head or "coords" not in head:
        raise ImportProblem(f"{path.name} does not look like DeepLabCut labelled data.")
    parts, coords = head["bodyparts"], head["coords"]
    # the first column that holds a point is where the index ends
    first = next(c for c in range(len(parts)) if coords[c].strip().lower() in ("x", "y"))
    animals_row = head.get("individuals")
    cols: dict[tuple[str, str], dict[str, int]] = {}
    order_i: list[str] = []
    order_p: list[str] = []
    for c in range(first, len(parts)):
        ind = animals_row[c] if animals_row else "animal_1"
        if ind == "single":
            continue
        p, k = parts[c], coords[c].strip().lower()
        cols.setdefault((ind, p), {})[k] = c
        if ind not in order_i:
            order_i.append(ind)
        if p not in order_p:
            order_p.append(p)
    frames: list[LabelledFrame] = []
    for row in rows[len(head):]:
        if not row or all(not c.strip() for c in row[:first]):
            continue
        image = "/".join(c.strip() for c in row[:first] if c.strip()).replace("\\", "/")
        a = np.full((len(order_i), len(order_p), 2), np.nan, np.float32)
        for (ind, p), kc in cols.items():
            i, k = order_i.index(ind), order_p.index(p)
            a[i, k, 0] = _float(row[kc["x"]]) if kc.get("x", 10**9) < len(row) else math.nan
            a[i, k, 1] = _float(row[kc["y"]]) if kc.get("y", 10**9) < len(row) else math.nan
        frames.append(LabelledFrame(image, a))
    if not frames:
        raise ImportProblem(f"{path.name} holds no labelled frames.")
    return LabelSet("DeepLabCut", order_i, order_p, frames)


# ---------------------------------------------------------------------------------------- SLEAP
def _h5_strings(ds) -> list[str]:  # noqa: ANN001
    out = []
    for v in np.asarray(ds).ravel():
        out.append(v.decode("utf-8") if isinstance(v, bytes | np.bytes_) else str(v))
    return out


def read_sleap_analysis(path: str | os.PathLike) -> PoseTable:
    """Read a SLEAP analysis HDF5 file (File > Export Analysis HDF5, or ``sleap-convert``)."""
    import h5py

    path = Path(path)
    with h5py.File(path, "r") as f:
        if "tracks" not in f or "node_names" not in f:
            raise ImportProblem(
                f"{path.name} is not a SLEAP analysis file (no 'tracks' and 'node_names'). A .slp "
                "project file has to be exported first: in SLEAP, File > Export Analysis HDF5."
            )
        tracks = np.asarray(f["tracks"], np.float32)  # (animals, 2, points, frames)
        nodes = _h5_strings(f["node_names"])
        names = _h5_strings(f["track_names"]) if "track_names" in f else []
        scores = np.asarray(f["point_scores"], np.float32) if "point_scores" in f else None
    if tracks.ndim != 4 or tracks.shape[1] != 2 or tracks.shape[2] != len(nodes):
        # files written from MATLAB-order tools come transposed: (frames, points, 2, animals)
        if tracks.ndim == 4 and tracks.shape[2] == 2 and tracks.shape[1] == len(nodes):
            tracks = tracks.transpose(3, 2, 1, 0)
            if scores is not None:
                scores = scores.T
        else:
            raise ImportProblem(f"{path.name}: 'tracks' has shape {tracks.shape}, which is not "
                                "(animals, 2, points, frames).")
    n_a = tracks.shape[0]
    if len(names) != n_a or len(set(names)) != n_a or any(not n for n in names):
        names = [f"animal_{i + 1}" for i in range(n_a)]
    xy = tracks.transpose(3, 0, 2, 1).copy()  # (frames, animals, points, 2)
    if scores is not None and scores.shape == (n_a, len(nodes), tracks.shape[3]):
        sc = scores.transpose(2, 0, 1).copy()
    else:
        sc = np.full(xy.shape[:3], np.nan, np.float32)
    return PoseTable("SLEAP", str(path), names, nodes, xy, sc)


def read_pose_file(path: str | os.PathLike) -> PoseTable:
    """Read any supported results file, telling them apart by content."""
    path = Path(path)
    if path.suffix.lower() == ".slp":
        raise ImportProblem("A SLEAP project (.slp) has to be exported first: in SLEAP, "
                            "File > Export Analysis HDF5, then import that .h5 file.")
    if path.suffix.lower() in (".h5", ".hdf5", ".analysis.h5"):
        import h5py

        with h5py.File(path, "r") as f:
            is_sleap = "tracks" in f and "node_names" in f
        if is_sleap:
            return read_sleap_analysis(path)
        return read_dlc_results(path)  # raises the plain-words message for DeepLabCut .h5
    return read_dlc_results(path)


# ------------------------------------------------------------------------- a video stored turned
def table_for_video(table: PoseTable, index) -> PoseTable:  # noqa: ANN001 - vole.video.VideoIndex
    """The table in the picture as Vole reads it. A phone held upright stores its picture lying on its side with
    a note to turn it; DeepLabCut and SLEAP read the turned picture, Vole the stored one, so their points are
    turned back here. Points that lie outside the turned picture but inside the stored one show that the program
    did not turn it, and are left as they are."""
    turn = int(index.rotation) % 360
    if turn not in (90, 180, 270):
        return table
    w, h = index.width, index.height
    x, y = table.xy[..., 0], table.xy[..., 1]
    seen = np.isfinite(x) & np.isfinite(y)
    if turn != 180 and seen.any():
        out_turned = float(((x[seen] > h) | (y[seen] > w)).mean())
        out_stored = float(((x[seen] > w) | (y[seen] > h)).mean())
        if out_turned > 0.01 and out_turned > out_stored:
            return replace(table, notes=[*table.notes, "The video is stored turned; these points were already in the "
                                                       "picture as stored."])
    back = {270: (y, h - 1 - x), 90: (w - 1 - y, x), 180: (w - 1 - x, h - 1 - y)}[turn]
    return replace(table, xy=np.stack(back, axis=-1), notes=[*table.notes, (
        f"The video is stored turned ({360 - turn if turn != 180 else 180}°, as phones do) and {table.source} read it "
        "upright, so its points were turned to match. Check that they lie on the animal.")])


# ------------------------------------------------------------------------- table + video = Tracks
def table_to_tracks(
    table: PoseTable,
    time_s: np.ndarray,
    *,
    mapping: dict[str, str] | None = None,
    min_score: float = 0.6,
    frame_offset: int = 0,
    keep_points: list[str] | None = None,
) -> Tracks:
    """Place a tool's points on the video's own frames and timestamps.

    * ``time_s``: Vole's timestamps of every frame of the video (``VideoIndex.time_s``).
    * ``mapping``: ``{vole_standard_name: their_name}`` for body centre, nose and tail base;
      unambiguous names are guessed (:func:`guess_standard_points`). The body centre is required,
      because every zone measure reads it.
    * ``min_score``: points the tool scored below this are left missing (DeepLabCut's own default
      cut-off is 0.6). Points with no score are kept.
    * ``frame_offset``: the tool's row ``r`` is video frame ``r + frame_offset``.
    * ``keep_points``: the tool's points to keep besides the standard ones (default: all that are
      not arena corners, i.e. every point; arena points are dropped only if the user says so).
    """
    time_s = np.asarray(time_s, np.float64)
    guessed = guess_standard_points(table.points)
    mapping = {**guessed, **(mapping or {})}
    if BODY_CENTRE not in mapping:
        raise ImportProblem(
            "Which of these points is the body centre? " + ", ".join(table.points)
            + ". (Every zone measure reads the body centre; pick the point nearest the middle of "
            "the back.)"
        )
    for v, theirs in mapping.items():
        if theirs not in table.points:
            raise ImportProblem(f"There is no point called {theirs!r} in {Path(table.path).name} "
                                f"(chosen for {v}).")
    keep = list(table.points if keep_points is None else keep_points)
    names: list[str] = []
    src_index: list[int] = []
    for v in (BODY_CENTRE, NOSE, TAIL_BASE):
        if v in mapping:
            names.append(v)
            src_index.append(table.points.index(mapping[v]))
    used = set(mapping.values())
    for p in keep:
        if p in used or p not in table.points:
            continue
        name = p if p not in names else f"{table.source.lower()}_{p}"
        names.append(name)
        src_index.append(table.points.index(p))

    n_t = len(time_s)
    tr = Tracks.empty(time_s, individuals=table.individuals, keypoints=names)
    rows = np.arange(n_t) - frame_offset
    ok = (rows >= 0) & (rows < table.n_rows)
    xy = table.xy[rows[ok]][:, :, src_index, :]
    sc = table.score[rows[ok]][:, :, src_index]
    low = np.isfinite(sc) & (sc < min_score)
    xy = xy.copy()
    xy[low] = np.nan
    tr.position[ok] = xy
    tr.confidence[ok] = np.where(np.isfinite(sc), sc, np.nan)
    tr.confidence[~np.isfinite(tr.position[..., 0])] = np.nan

    have_centre = np.isfinite(tr.position[:, :, 0, 0])
    tr.state[:] = np.where(have_centre, FrameState.GOOD, FrameState.NOT_FOUND)
    # Vole's promise: a frame where the animal is not found carries no position. Without a body
    # centre the zone measures cannot place the animal, so its other points are dropped too.
    dropped = int((~have_centre[:, :, None] & np.isfinite(tr.position[..., 0])).any(axis=2).sum())
    tr.position[~have_centre] = np.nan
    tr.confidence[~have_centre] = np.nan
    if NOSE in names and TAIL_BASE in names:
        n, t = tr.position[:, :, names.index(NOSE)], tr.position[:, :, names.index(TAIL_BASE)]
        d = n - t
        tr.orientation[:] = np.arctan2(d[..., 1], d[..., 0])
        tr.length[:] = np.hypot(d[..., 0], d[..., 1])
    notes = list(table.notes)
    if dropped:
        notes.append(f"{dropped} animal-frames had other points but no confident body centre; "
                     "they count as not found.")
    if table.n_rows != n_t:
        notes.append(
            f"{table.source} has {table.n_rows} frames, the video {n_t}; "
            + ("the extra rows were ignored." if table.n_rows > n_t else
               "the video's last frames have no points.")
        )
    tr.attrs.update(
        {
            "tracker": f"import:{table.source}",
            "import_file": Path(table.path).name,
            "import_mapping": mapping,
            "import_min_score": min_score,
            "import_frame_offset": frame_offset,
            "import_rows": table.n_rows,
            "import_notes": notes,
        }
    )
    tr.validate()
    return tr


def import_pose_results(
    results_path: str | os.PathLike,
    video_path: str | os.PathLike,
    **kwargs,
) -> Tracks:
    """Read a DeepLabCut or SLEAP results file and place it on the video's timestamps."""
    from vole.video.index import load_or_build_index

    table = read_pose_file(results_path)
    index = load_or_build_index(video_path)
    tr = table_to_tracks(table_for_video(table, index), index.time_s, **kwargs)
    tr.attrs["video"] = index.about()
    return tr


def suggest_frame_offset(
    table: PoseTable, reference: Tracks, *, point: str, max_offset: int = 10, min_score: float = 0.9
) -> tuple[int, dict[int, float]]:
    """The offset at which the tool's ``point`` lies closest to another track's body centre.

    ``reference`` is usually the fast tracker on the same video. Returns the best offset and the
    median distance in pixels for each offset tried.
    """
    k = table.points.index(point)
    ref = reference.point(BODY_CENTRE)
    scores: dict[int, float] = {}
    for s in range(-max_offset, max_offset + 1):
        rows = reference.frame - s
        ok = (rows >= 0) & (rows < table.n_rows)
        d = table.xy[rows[ok], 0, k]
        sc = table.score[rows[ok], 0, k]
        good = (~np.isfinite(sc) | (sc > min_score)) & np.isfinite(ref[ok, 0]) & np.isfinite(d[:, 0])
        if good.sum() < 10:
            continue
        scores[s] = float(np.median(np.hypot(*(ref[ok][good] - d[good]).T)))
    if not scores:
        raise ImportProblem("Too few frames where both have the animal to compare.")
    return min(scores, key=scores.get), scores
