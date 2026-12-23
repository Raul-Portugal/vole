"""One video in, tracks and assay measures out. This is what the application and batch runs call."""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from vole import __version__
from vole.arena import Arena
from vole.corrections import Correction, apply_corrections
from vole.export import (
    write_frames_csv,
    write_immobility_frames_csv,
    write_long_csv,
    write_run_record,
    write_wide_csv,
)
from vole.measures import AssayDefinition, AssayResult, compute_assay, frame_durations
from vole.tracking.classical.segment import SegmentParams
from vole.tracking.classical.tracker import (
    ClassicalParams,
    FramePreview,
    preview_frames,
    track_video,
)
from vole.tracking.context import TrackerContext
from vole.tracks import BODY_CENTRE, FrameState, Tracks, save_tracks
from vole.video import build_index


@dataclass
class Analysis:
    video: Path
    tracks: Tracks  # the tracks the measures were computed from (with any corrections applied)
    result: AssayResult
    record: dict[str, Any]  # the run record: everything needed to reproduce the numbers
    raw_tracks: Tracks | None = None  # the tracker's own output; None means ``tracks`` is it
    corrections: list[Correction] = field(default_factory=list)
    # several animals in one video (one per compartment): one result each, in the tracks' order;
    # ``result`` is the first. Empty for the usual one animal.
    animal_results: list[AssayResult] = field(default_factory=list)

    @property
    def results_by_animal(self) -> list[tuple[str, AssayResult]]:
        """``(animal, result)`` for every animal: one pair for a single-animal video."""
        if not self.animal_results:
            return [(self.tracks.individuals[0], self.result)]
        return list(zip(self.tracks.individuals, self.animal_results, strict=True))

    @property
    def tracker_tracks(self) -> Tracks:
        """What the tracker found, before anyone corrected anything."""
        return self.raw_tracks if self.raw_tracks is not None else self.tracks


@lru_cache(maxsize=1)
def code_revision() -> str:
    """The exact revision of the source code, when running from a git checkout (looked up once
    per program run)."""
    if getattr(sys, "frozen", False):  # a packaged copy: the revision was written in at build time
        try:
            return (Path(sys._MEIPASS) / "vole_revision.txt").read_text(encoding="utf-8").strip()
        except (OSError, AttributeError):
            return "unknown"
    try:
        root = Path(__file__).resolve().parents[2]
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root, capture_output=True,
                             text=True, timeout=5)
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True,
                               text=True, timeout=5).stdout.strip()
        if out.returncode == 0:
            return out.stdout.strip() + ("+changes" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        pass
    return "unknown"


def track(
    video: str | Path, arena: Arena, polarity: str = "dark", animal_length_cm: float = 9.0,
    params: ClassicalParams | None = None, progress: Callable[[float], bool | None] | None = None,
    n_animals: int = 1,
) -> Tracks:
    """Track the animal in one video with the fast tracker (``n_animals`` sharing the arena: 1 to 4)."""
    return track_video(video, _context(video, arena, polarity, animal_length_cm, n_animals), params, progress)


def _context(video: str | Path, arena: Arena, polarity: str, animal_length_cm: float,
             n_animals: int = 1) -> TrackerContext:
    from vole.stage import INDEX, set_stage

    set_stage(INDEX)
    index = build_index(video)
    return TrackerContext(
        arena_mask=arena.floor_mask(index.width, index.height), px_per_cm=arena.px_per_cm,
        polarity=polarity, animal_length_cm=animal_length_cm, zones=dict(arena.zones), n_animals=int(n_animals),
    )


def preview(
    video: str | Path, arena: Arena, frame_numbers: list[int], polarity: str = "dark",
    animal_length_cm: float = 9.0, params: ClassicalParams | None = None, n_animals: int = 1,
) -> list[FramePreview]:
    """What the fast tracker finds on a few chosen frames, to check settings before a run (``n_animals``
    sharing the arena: touching animals are not taken for a hand, and every animal-sized region is outlined)."""
    return preview_frames(video, _context(video, arena, polarity, animal_length_cm, n_animals), frame_numbers,
                          params)


def plain_error(exc: BaseException, video_name: str) -> str:
    """A message for the user about why a video could not be analysed."""
    from vole.video import VideoError

    if isinstance(exc, VideoError):
        return f"{exc} Check that the file plays in a video player, then try again."
    if isinstance(exc, MemoryError):
        return (f"The computer ran out of memory while analysing {video_name}. Close other programs "
                "and try this video again.")
    if isinstance(exc, PermissionError):
        return (f"The results for {video_name} could not be written: the output folder is not "
                f"writable ({exc}). Choose another output folder and try again.")
    if isinstance(exc, OSError):
        return (f"A file problem stopped the analysis of {video_name}: {exc}. Check that the video "
                "and the output folder are still available, then try again.")
    return (f"Something went wrong while analysing {video_name} ({type(exc).__name__}: {exc}). "
            "The other videos are not affected. Try this video again; if it fails again, please "
            "report it with the file 'analysis_error.txt' from the output folder.")


def save_analysis(analysis: Analysis, arena: Arena, out_dir: str | Path) -> dict[str, Path]:
    """Write everything about one analysed video into ``out_dir``: the track file, the per-frame
    table, the measures (long and wide tables) and the run record. Returns the paths.

    The track file always holds what the tracker found. If the user corrected anything, the
    corrected tracks go into a second file beside it and the list of corrections into a third;
    the per-frame table then shows the corrected tracks, with each frame's state saying so."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = analysis.video.stem
    if analysis.animal_results:  # one row per animal, named "video animal"
        results = {f"{analysis.video.name} {name}": r for name, r in analysis.results_by_animal}
        frames = write_immobility_frames_csv(out / f"{stem}_frames.csv", analysis.tracks,
                                             analysis.results_by_animal)
    else:
        results = {analysis.video.name: analysis.result}
        frames = write_frames_csv(out / f"{stem}_frames.csv", analysis.tracks, arena, analysis.result)
    paths = {
        "tracks": save_tracks(analysis.tracker_tracks, out / f"{stem}_tracks.h5"),
        "frames": frames,
        "measures_long": write_long_csv(out / f"{stem}_measures_long.csv", results),
        "measures_wide": write_wide_csv(out / f"{stem}_measures_wide.csv", results),
        "run_record": write_run_record(out / f"{stem}_run.json", analysis.record),
    }
    if analysis.corrections:
        paths["tracks_corrected"] = save_tracks(analysis.tracks, out / f"{stem}_tracks_corrected.h5")
        paths["corrections"] = write_run_record(
            out / f"{stem}_corrections.json",
            {"format": "vole-corrections", "format_version": 1, "video": analysis.record["video"],
             "corrections": [c.to_dict() for c in analysis.corrections]})
    return paths


def quality(tracks: Tracks, window_s: tuple[float, float], individual: int = 0) -> dict[str, Any]:
    """How the analysis window divides, by time, between frames where the animal was found,
    found but doubtful, not found, corrected by the user and filled in between corrections."""
    dt = frame_durations(tracks.time_s)
    inside = (tracks.time_s >= window_s[0]) & (tracks.time_s < window_s[1])
    total = float(dt[inside].sum())
    state = tracks.state[:, individual]

    def share(*states: FrameState) -> float | None:
        if total <= 0:
            return None
        return float(dt[inside & np.isin(state, [int(s) for s in states])].sum()) / total

    def frames(s: FrameState) -> int:
        return int((inside & (state == s)).sum())

    # "found" means the body centre has a position, whatever the state says (a frame on which the
    # user set only the nose is corrected, but its body centre is still unknown)
    if tracks.has_keypoint(BODY_CENTRE):
        have = np.isfinite(tracks.point(BODY_CENTRE, individual)).all(axis=1)
    else:
        have = tracks.found(individual)
    found_share = float(dt[inside & have].sum()) / total if total > 0 else None

    return {
        "window_frames": int(inside.sum()),
        "found_share": found_share,
        "doubtful_share": share(FrameState.DOUBTFUL),
        "not_found_share": share(FrameState.NOT_FOUND, FrameState.NOT_ANALYSED),
        "corrected_frames": frames(FrameState.CORRECTED),
        "interpolated_frames": frames(FrameState.INTERPOLATED),
    }


def measure(
    video: str | Path, tracks: Tracks, arena: Arena, definition: AssayDefinition,
    start_s: float | None = None, duration_s: float | None = None,
    corrections: list[Correction] | None = None, validation: dict[str, Any] | None = None,
) -> Analysis:
    """Compute an assay's measures from existing tracks and assemble the run record.

    ``tracks`` is the tracker's output. ``corrections`` made by the user are applied to a copy
    first, and listed in the record. ``validation`` is the summary of the user's check of the
    tracking (``vole.validation.summarise``), stored in the record as it is."""
    corrections = list(corrections or [])
    used = apply_corrections(tracks, corrections) if corrections else tracks
    if used.n_individuals > 1 or definition.arena_kind == "compartments":  # each mouse its own window and record
        return _measure_animals(video, tracks, used, arena, definition, start_s, duration_s, corrections,
                                validation)
    result = compute_assay(used, arena, definition, start_s=start_s, duration_s=duration_s)
    found_start = tracks.attrs.get("trial_start_s")
    start = result.settings["start_s"]
    if found_start is not None and abs(start - found_start) < 1e-6:
        start_source = "found by the software"
    elif start_s is None:
        start_source = "start of the video"
    else:
        start_source = "set by the user"
    record = {
        "software": "vole",
        "version": __version__,
        "code_revision": code_revision(),
        "computed_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "video": {"name": Path(video).name, **tracks.attrs.get("video", {})},
        "tracker": {
            "name": tracks.attrs.get("tracker"),
            "version": tracks.attrs.get("version"),
            "params": tracks.attrs.get("params"),
            "polarity": tracks.attrs.get("polarity"),
            "animal_length_cm": tracks.attrs.get("animal_length_cm"),
            "working_scale": tracks.attrs.get("working_scale"),
            "finder": tracks.attrs.get("finder"),
            "band_narrowed": tracks.attrs.get("band_narrowed"),
            "trial_start_found_s": found_start,
            **_pose_record(tracks),
        },
        "arena": arena.to_dict(),
        "assay": definition.to_dict(),
        "analysis": result.settings | {"window_s": list(result.window_s), "start_source": start_source},
        "quality": quality(used, result.window_s),
        "corrections": [c.to_dict() for c in corrections],
        "validation": validation,
        "warnings": list(result.warnings),
    }
    return Analysis(video=Path(video), tracks=used, result=result, record=record,
                    raw_tracks=tracks if corrections else None, corrections=corrections)


def _base_record(video: str | Path, tracks: Tracks, arena: Arena, definition: AssayDefinition,
                 found_start: Any) -> dict[str, Any]:
    about = tracks.attrs.get("video")
    return {
        "software": "vole",
        "version": __version__,
        "code_revision": code_revision(),
        "computed_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "video": {"name": Path(video).name, **(about if isinstance(about, dict) else {})},
        "tracker": {
            "name": tracks.attrs.get("tracker"),
            "version": tracks.attrs.get("version"),
            "params": tracks.attrs.get("params"),
            "polarity": tracks.attrs.get("polarity"),
            "animal_length_cm": tracks.attrs.get("animal_length_cm"),
            "working_scale": tracks.attrs.get("working_scale"),
            "finder": tracks.attrs.get("finder"),
            "band_narrowed": tracks.attrs.get("band_narrowed"),
            "trial_start_found_s": found_start,
            **({"n_animals": int(tracks.attrs["n_animals"]), "splitter": tracks.attrs.get("splitter")}
               if tracks.attrs.get("n_animals") else {}),
            **_pose_record(tracks),
        },
        "arena": arena.to_dict(),
        "assay": definition.to_dict(),
    }


def _measure_animals(video: str | Path, tracks: Tracks, used: Tracks, arena: Arena, definition: AssayDefinition,
                     start_s: Any, duration_s: float | None, corrections: list[Correction],
                     validation: dict[str, Any] | None) -> Analysis:
    """Several animals in one video, one per compartment: the measures of each over its own
    window (from its own start unless ``start_s`` says otherwise: one number for all, or a
    list with one start or None per animal). The record's ``quality`` is the worst animal's."""
    # one start per compartment (tail suspension), or one for every animal sharing an arena
    found = tracks.attrs.get("trial_starts_s") or [tracks.attrs.get("trial_start_s")] * used.n_individuals
    starts = list(start_s) if isinstance(start_s, (list, tuple)) else [start_s] * used.n_individuals
    results, animals = [], []
    for i, name in enumerate(used.individuals):
        r = compute_assay(used, arena, definition, start_s=starts[i], duration_s=duration_s, individual=i)
        results.append(r)
        source = ("found by the software" if starts[i] is None and found[i] is not None
                  else "start of the video" if starts[i] is None else "set by the user")
        animals.append({"name": name, "window_s": list(r.window_s), "start_source": source,
                        "trial_start_found_s": found[i], "quality": quality(used, r.window_s, i),
                        "warnings": list(r.warnings)})
    if tracks.attrs.get("contacts") is not None:  # animals sharing an arena: which contacts are still unchecked
        from vole.corrections import contacts_to_check

        left = contacts_to_check(used, corrections)
        for r in results:
            if left:
                r.warnings.append(f"{len(left)} contact{'s' if len(left) != 1 else ''} after which the animals' "
                                  "names may have been exchanged still to be checked on the Review step; the "
                                  "measures of each animal depend on its name.")
    qs = [a["quality"] for a in animals]
    worst = {
        "found_share": min((q["found_share"] for q in qs if q["found_share"] is not None), default=None),
        "doubtful_share": max((q["doubtful_share"] for q in qs if q["doubtful_share"] is not None), default=None),
        "window_frames": min(q["window_frames"] for q in qs),
        "corrected_frames": sum(q["corrected_frames"] for q in qs),
        "interpolated_frames": sum(q["interpolated_frames"] for q in qs),
        "of_animals": "worst of the animals in this video (each animal's own is under animals)",
    }
    record = _base_record(video, tracks, arena, definition, None) | {
        "analysis": results[0].settings | {"window_s": list(results[0].window_s), "per_animal_windows": True},
        "animals": animals,
        "quality": worst,
        "corrections": [c.to_dict() for c in corrections],
        "validation": validation,
        "warnings": sorted({w for r in results for w in r.warnings}),
    }
    if tracks.attrs.get("contacts") is not None:
        from vole.corrections import contacts_to_check

        record["contacts"] = {"found": len(tracks.attrs["contacts"]),
                              "listed": int(sum(bool(c.get("listed")) for c in tracks.attrs["contacts"])),
                              "still_to_check": len(contacts_to_check(used, corrections)),
                              "exchanges_made": sum(1 for c in corrections if c.kind == "exchange_names")}
        if tracks.attrs.get("learned_identity") is not None:
            record["learned_identity"] = tracks.attrs["learned_identity"]
    return Analysis(video=Path(video), tracks=used, result=results[0], record=record,
                    raw_tracks=tracks if corrections else None, corrections=corrections,
                    animal_results=results)


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _pose_record(tracks: Tracks) -> dict[str, Any]:
    """What the run record says about a pose model run on the video, or points imported from
    another program (empty for the fast tracker alone)."""
    out: dict[str, Any] = {}
    if "pose_model" in tracks.attrs:
        out["pose_model"] = tracks.attrs["pose_model"]
    if str(tracks.attrs.get("tracker", "")).startswith("import:"):
        out["import"] = {k[len("import_"):]: v for k, v in tracks.attrs.items() if k.startswith("import_")}
    return out


_POSE_MODELS: dict[tuple, Any] = {}  # kept loaded between the videos one worker analyses


def _pose_model(model_path: str | Path, threads: int) -> Any:
    """The pose model, loaded once per process for a given file (reading it, rebuilding it for the
    graphics card and checking it there took seconds for every video)."""
    from vole.pose.run import PoseModel

    p = Path(model_path).resolve()
    st = p.stat()
    key = (str(p), st.st_size, st.st_mtime_ns, threads)
    model = _POSE_MODELS.get(key)
    if model is None:
        _POSE_MODELS.clear()
        model = _POSE_MODELS[key] = PoseModel.load(p, threads=threads)
    return model


def run_pose_model(video: str | Path, tracks: Tracks, model_path: str | Path,
                   progress: Callable[[float], bool | None] | None = None) -> Tracks:
    """The pose model's points added to the fast tracker's tracks (a new ``Tracks``; the
    tracker's are untouched). The model file's path and fingerprint go into the tracks, so the
    run record names the exact model."""
    from vole.pose.run import run_pose
    from vole.stage import POSE, POSE_LOAD, set_stage
    from vole.tracking import OPENCV_THREADS_MAX

    # at most four threads, like the tracker's OpenCV: the application runs up to four videos at
    # once, and three pose runs each taking every core ran 2.3x slower than with four threads each
    # (8-minute Y-maze videos, 16 cores: 390 s against 172 s, 2026-11-21)
    set_stage(POSE_LOAD)
    model = _pose_model(model_path, min(OPENCV_THREADS_MAX, os.cpu_count() or 1))
    set_stage(POSE)
    stop = [False]

    def prog(done: int, total: int) -> None:
        if progress is not None and progress(done / max(total, 1)) is False:
            stop[0] = True

    out = run_pose(model, video, tracks, progress=prog, should_stop=lambda: stop[0])
    out.attrs["pose_model"] = {**out.attrs["pose_model"], "path": str(Path(model_path).resolve()),
                               "sha256": file_sha256(model_path)}
    if stop[0]:
        out.attrs["cancelled"] = True  # stopped part-way: the points are not complete
    return out


POSE_SHARE = 0.5  # of the progress bar, when a pose model runs after the tracker (on the owner's
# Y-maze videos the two take about as long)


def _part(progress: Callable[[float], bool | None] | None, start: float,
          share: float) -> Callable[[float], bool | None] | None:
    """A progress report for one stage, placed on [start, start + share] of the whole."""
    if progress is None:
        return None
    return lambda f: progress(start + share * min(max(f, 0.0), 1.0))


def _track_then_pose(video: str | Path, arena: Arena, polarity: str, animal_length_cm: float,
                     params: ClassicalParams | None, progress: Callable[[float], bool | None] | None,
                     n_animals: int, pose_model: str | Path | None) -> Tracks:
    """The fast tracker, then the pose model if there is one, on one progress bar (a pose model
    reporting nothing looked stuck at the tracker's last report, 96%, for minutes)."""
    if pose_model is None:
        return track(video, arena, polarity, animal_length_cm, params, progress, n_animals=n_animals)
    tracks = track(video, arena, polarity, animal_length_cm, params, _part(progress, 0.0, 1 - POSE_SHARE),
                   n_animals=n_animals)
    if tracks.attrs.get("cancelled"):
        return tracks
    return run_pose_model(video, tracks, pose_model, progress=_part(progress, 1 - POSE_SHARE, POSE_SHARE))


def import_points(video: str | Path, results_file: str | Path, options: dict[str, Any] | None = None) -> Tracks:
    """Points from DeepLabCut or SLEAP placed on the video's frames (``vole.pose.importers``), with
    the file's path and fingerprint kept for the run record."""
    from vole.pose.importers import import_pose_results

    tracks = import_pose_results(results_file, video, **(options or {}))
    tracks.attrs["import_path"] = str(Path(results_file).resolve())
    tracks.attrs["import_sha256"] = file_sha256(results_file)
    tracks.attrs["import_options"] = dict(options or {})
    return tracks


def points_kwargs(points: dict[str, Any] | None) -> dict[str, Any]:
    """``analyse_video``'s keyword arguments for a job's ``points`` setting (see ``vole.app.jobs.Job``).
    A file that has changed since it was chosen is refused: the record would name the wrong one."""
    if not points:
        return {}
    which = "pose_model" if "pose_model" in points else "import"
    info = points[which]
    path = Path(info["path"])
    if not path.is_file():
        raise FileNotFoundError(f"{path.name} is no longer at {path.parent}")
    if info.get("sha256") and file_sha256(path) != info["sha256"]:
        raise ValueError(f"{path.name} has changed since it was chosen; choose it again")
    if which == "pose_model":
        return {"pose_model": path}
    return {"import_file": path, "import_options": info.get("options") or {}}


def analyse_video(
    video: str | Path, arena: Arena, definition: AssayDefinition, polarity: str = "dark",
    animal_length_cm: float = 9.0, params: ClassicalParams | None = None,
    start_s: float | None = None, duration_s: float | None = None,
    progress: Callable[[float], bool | None] | None = None,
    pose_model: str | Path | None = None,
    import_file: str | Path | None = None, import_options: dict[str, Any] | None = None,
    n_animals: int = 1,
) -> Analysis:
    """Track one video and compute an assay's measures. An assay on compartments (tail
    suspension) uses the compartment tracker: one animal per compartment. With ``import_file``
    the points come from DeepLabCut or SLEAP instead of the tracker; with ``pose_model`` a
    trained pose model adds its points to the tracker's."""
    if import_file is not None:
        return measure(video, import_points(video, import_file, import_options), arena, definition,
                       start_s, duration_s)
    if definition.arena_kind == "compartments":
        from vole.tracking.compartments import FLOW_SIGNAL, CompartmentParams, track_compartments

        rule = definition.immobility_rule
        params = CompartmentParams(polarity=polarity, flow=rule is not None and rule.signal == FLOW_SIGNAL,
                                   start_at_release=definition.id == "tail_suspension")  # checked there only
        tracks = track_compartments(video, arena, params, progress=progress)
        return measure(video, tracks, arena, definition, start_s, duration_s)
    tracks = _track_then_pose(video, arena, polarity, animal_length_cm, params, progress, n_animals, pose_model)
    from vole.stage import MEASURING, set_stage

    set_stage(MEASURING)
    return measure(video, tracks, arena, definition, start_s, duration_s)


def default_params_dict() -> dict[str, Any]:
    return asdict(ClassicalParams())


def params_from_dict(data: dict[str, Any]) -> ClassicalParams:
    """Tracker settings as stored in a run record, back as settings."""
    data = dict(data)
    data.setdefault("finder", "brightness")  # records from before the learned finder found by brightness...
    data.setdefault("narrow_band", "off")  # ...and never narrowed the band watched for hands
    segment = SegmentParams(**data.pop("segment", {}))
    return ClassicalParams(segment=segment, **data)


def _reproduce_compartments(video: str | Path, record: dict[str, Any],
                            progress: Callable[[float], bool | None] | None) -> Analysis:
    """``reproduce`` for one animal per compartment: the compartment tracker with the recorded
    settings, then each animal over its own recorded window (found again by the software where
    the software had found it, else the recorded start)."""
    from vole.tracking.compartments import CompartmentParams, track_compartments

    params = record["tracker"].get("params")
    animals = record.get("animals")
    if params is None or not animals:
        raise ReproduceError("this record was written by an older version and does not hold every "
                             "tracker setting, so it cannot be run again exactly")
    arena = Arena.from_dict(record["arena"])
    definition = AssayDefinition.from_dict(record["assay"])
    # records before session 33: specks not scaled to the picture, no flow, starts not moved to the release
    params = {"speck_height": None, "flow": False, "start_at_release": False, **params}
    tracks = track_compartments(video, arena, CompartmentParams(**params), progress=progress)
    starts = [None if a.get("start_source") in ("found by the software", "start of the video") else a["window_s"][0]
              for a in animals]
    corrections = [Correction.from_dict(c) for c in record.get("corrections") or []]
    return measure(video, tracks, arena, definition, start_s=starts,
                   duration_s=record["analysis"].get("duration_s"), corrections=corrections,
                   validation=record.get("validation"))


class ReproduceError(ValueError):
    """A run record that cannot be run again as it stands; the message is for the user."""


def reproduce(video: str | Path, record: dict[str, Any],
              progress: Callable[[float], bool | None] | None = None) -> Analysis:
    """Run the analysis described by a run record again, on the same video.

    Tracks the video with the recorded tracker settings, applies the recorded corrections and
    computes the recorded assay over the recorded window. With the same version of the software
    the measures come out identical. Refuses a different video: the record stores a fingerprint
    of the file it was made from.
    """
    index = build_index(video)
    want = record.get("video", {}).get("fingerprint")
    if want and want != index.fingerprint:
        raise ReproduceError(
            f"{Path(video).name} is not the video this record was made from (the record is for "
            f"{record.get('video', {}).get('name', 'another file')}).")
    tracker = record.get("tracker", {})
    arena = Arena.from_dict(record["arena"])
    definition = AssayDefinition.from_dict(record["assay"])
    settings = record["analysis"]
    if "import" in tracker:
        imp = tracker["import"]
        path = Path(imp.get("path", ""))
        if not path.is_file() or file_sha256(path) != imp.get("sha256"):
            raise ReproduceError(f"the points were imported from {imp.get('file', 'a file')}, which is no longer at "
                                 f"{path} or has changed since, so the run cannot be repeated exactly")
        tracks = import_points(video, path, imp.get("options"))
        corrections = [Correction.from_dict(c) for c in record.get("corrections") or []]
        return measure(video, tracks, arena, definition, start_s=settings["start_s"],
                       duration_s=settings.get("duration_s"), corrections=corrections,
                       validation=record.get("validation"))
    if tracker.get("name") == "compartments":
        return _reproduce_compartments(video, record, progress)
    if tracker.get("name") not in ("classical", "classical_multi"):
        raise ReproduceError(f"this record was made with the tracker {tracker.get('name')!r}, which "
                             "cannot be run again from a record")
    if tracker.get("animal_length_cm") is None or tracker.get("params") is None:
        raise ReproduceError("this record was written by an older version and does not hold every "
                             "tracker setting, so it cannot be run again exactly")
    params = params_from_dict(tracker["params"])
    if params.finder == "learned":
        from vole.tracking.finder import default_model_path, model_identity

        want = (tracker.get("finder") or {}).get("model") or {}
        have = default_model_path()
        if have is None or not want or model_identity(have)["sha256"] != want.get("sha256"):
            raise ReproduceError("the animal was found by the learned finder, which is not installed or has changed "
                                 "since, so the run cannot be repeated exactly")
    tracks = track(video, arena, tracker.get("polarity") or "dark", float(tracker["animal_length_cm"]),
                   params, progress, n_animals=int(tracker.get("n_animals") or 1))
    if "splitter" in tracker and tracks.attrs.get("splitter") != tracker["splitter"]:
        raise ReproduceError("touching animals were divided " + (
            "by the learned splitter, which is not installed" if tracker["splitter"] else
            "without the learned splitter, which this copy uses") + ", so the run cannot be repeated exactly")
    if "finder" in tracker:  # the run repeats the recorded decision; keep how it was first made
        tracks.attrs["finder"] = tracker["finder"]
    names = [a["name"] for a in record.get("animals", [])]
    if tracks.n_individuals > 1 and len(names) == tracks.n_individuals:
        tracks = replace(tracks, individuals=names)  # the names the animals were given
    if "pose_model" in tracker:
        pm = tracker["pose_model"]
        path = Path(pm.get("path", ""))
        if not path.is_file() or file_sha256(path) != pm.get("sha256"):
            raise ReproduceError(f"the pose model {pm.get('file', '')} is no longer at {path} or has changed "
                                 "since, so the run cannot be repeated exactly")
        tracks = run_pose_model(video, tracks, path, progress=progress)
    corrections = [Correction.from_dict(c) for c in record.get("corrections") or []]
    return measure(video, tracks, arena, definition, start_s=settings["start_s"],
                   duration_s=settings.get("duration_s"), corrections=corrections,
                   validation=record.get("validation"))
