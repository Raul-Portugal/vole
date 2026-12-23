"""Saving the guided flow's work to the results folder and opening it again.

Closing the application used to lose everything that was not exported: corrections, the answers
of the check, scoring and tracking by hand. The whole session is now written to
``vole_session.json`` in the results folder (beside the files each analysis already writes) and
can be opened again later. What the tracker found is not stored again: the session points to
the track files the analysis wrote, and the measures are computed afresh from them on opening,
so an opened session shows exactly what was there when it was saved.

Plain data only, no Qt: the session object is passed in.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

SESSION_FILE = "vole_session.json"
EARLIER_FILE = "vole_session_before_{when}.json"  # the saved work as it was before hand work went out of it
KEEP_EARLIER = 5
FORMAT = "vole-session"
FORMAT_VERSION = 2  # 2: the Y-maze default entry rule became 85% of the body


class SessionFileError(ValueError):
    """The file is not a saved session this version can open (the message says why)."""


def _layer_to_dict(layer: Any) -> dict[str, Any] | None:
    if layer is None:
        return None
    return {"name": layer.name, "source": layer.source, "start_s": [float(x) for x in layer.start_s],
            "stop_s": [float(x) for x in layer.stop_s], "label": list(layer.label),
            "individual": list(layer.individual)}


def _layer_from_dict(d: dict[str, Any] | None) -> Any:
    from vole.tracks import IntervalLayer

    if not d:
        return None
    return IntervalLayer(name=d["name"], source=d["source"], start_s=np.asarray(d["start_s"], float),
                         stop_s=np.asarray(d["stop_s"], float), label=list(d["label"]),
                         individual=list(d["individual"]))


def _finite(v: Any) -> Any:
    """JSON has no NaN: missing numbers are written as null."""
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if isinstance(v, dict):
        return {k: _finite(x) for k, x in v.items()}
    if isinstance(v, list | tuple):
        return [_finite(x) for x in v]
    if isinstance(v, np.generic):
        return _finite(v.item())
    return v


def session_path(session: Any) -> Path | None:
    """Where this session is saved: the results folder (None until there is one)."""
    out = session.out_dir or session.default_out_dir()
    return Path(out) / SESSION_FILE if out is not None else None


def to_state(session: Any, folder: Path) -> dict[str, Any]:
    """Everything needed to open the session again. Hand-marked positions are written as track
    files into ``folder``; everything else is in the returned dictionary."""
    from vole.tracks import save_tracks

    results = {}
    for key, r in session.results.items():
        if r.status not in ("done",):
            continue  # an unfinished analysis is run again, not saved
        hand = None
        if r.manual_tracks is not None:
            entry = session.video(key)
            stem = entry.stem if entry is not None else Path(key).stem
            hand = save_tracks(r.manual_tracks, folder / f"{stem}_marked_by_hand.h5").name
        results[key] = {
            "paths": dict(r.paths), "start_s": r.start_s,
            "corrections": [c.to_dict() for c in r.corrections],
            "undone": [c.to_dict() for c in r.undone],
            "check_attempt": r.check_attempt, "check_seed": r.check_seed,
            "check_window": list(r.check_window) if r.check_window else None,
            "check_frames": [{"frame": c.frame, "reason": c.reason} for c in r.check_frames]
            if r.check_frames is not None else None,
            "answers": [a.to_dict() for a in r.answers.values()],
            "validation": r.validation,
            "manual_score": _layer_to_dict(r.manual_score),
            "explore_score": _layer_to_dict(r.explore_score),
            "mouse_scores": {str(k): _layer_to_dict(v) for k, v in sorted(r.mouse_scores.items())},
            "manual_tracks": hand,
        }
    for key, saved in session.not_opened.items():  # their video or track file is away: kept as they were
        if key not in results and session.video(key) is not None:
            results[key] = saved
    return _finite({
        "format": FORMAT, "format_version": FORMAT_VERSION,
        "videos": [str(v.path) for v in session.videos],
        "subjects": {str(v.path): {"animal": v.animal, "group": v.group, "treatment": v.treatment,
                                   **({"paired_side": v.paired_side} if v.paired_side else {}),
                                   **({"columns": dict(v.extra)} if v.extra else {})}
                     for v in session.videos if v.animal or v.group or v.treatment or v.paired_side or v.extra},
        "extra_columns": list(session.extra_columns), "summary_by": session.summary_by,
        "camera_reference": session.camera_reference,
        "assay_id": session.assay_id, "duration_min": session.duration_min,
        **({"custom_test": session.custom_test.to_dict()} if session.custom_test is not None else {}),
        "entry_rule": session.entry_rule, "entry_depth_cm": session.entry_depth_cm,
        "fit": session.fit.to_dict() if session.fit is not None else None,
        **({"video_fits": {k: f.to_dict() for k, f in session.video_fits.items()}} if session.video_fits else {}),
        **({"scale_line": {"a": list(session.scale_line["a"]), "b": list(session.scale_line["b"]),
                           "cm": session.scale_line["cm"]}} if session.scale_line else {}),
        "polarity": session.polarity, "animal_length_cm": session.animal_length_cm,
        **({"shared_animals": session.shared_animals} if session.is_social else {}),
        "pose_model": session.pose_model, "pose_model_sha256": session.pose_model_sha256,
        "points_files": {str(v.path): {"file": v.points_file, "options": v.points_options,
                                        "sha256": v.points_sha256}
                         for v in session.videos if v.points_file},
        "immobility_rule": session.immobility_rule.to_dict(),
        "check_done": session.check_done, "out_dir": str(session.out_dir) if session.out_dir else None,
        "confirmed": sorted(session.confirmed),
        "results": results,
        **({"behaviours": session.behaviours.to_dict(folder / "classifiers")} if _has_behaviours(session) else {}),
        **({"behaviour_checks": session.all_bout_checks()} if session.all_bout_checks() else {}),
        **({"pattern_names": {str(k): v for k, v in session.pattern_names().items()}}
           if session.pattern_names() else {}),
    })


def _has_behaviours(session: Any) -> bool:
    ws = getattr(session, "behaviours", None)
    return ws is not None and bool(ws.sources or ws.scorings)


def save_session(session: Any, path: str | Path | None = None) -> Path | None:
    """Write the session (atomically: a crash while saving leaves the previous file). Returns
    the file, or None if there is no results folder yet."""
    path = Path(path) if path is not None else session_path(session)
    if path is None:
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    state = to_state(session, path.parent)
    _keep_earlier(path, state)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=1, allow_nan=False), encoding="utf-8")
    tmp.replace(path)
    return path


def _hand_work(saved: dict[str, Any]) -> bool:
    """Whether a saved result holds anything a person did."""
    return any(saved.get(k) for k in ("corrections", "answers", "validation", "manual_score", "explore_score",
                                      "mouse_scores", "manual_tracks"))


def _keep_earlier(path: Path, state: dict[str, Any]) -> Path | None:
    """Before saving over work whose corrections, checks or scoring are no longer in the session (results
    cleared by a new setting, a video taken off, a run started again): keep the saved file as it was, under a
    name with the time. Opening it brings that work back. The newest few are kept."""
    if not path.is_file():
        return None
    try:
        text = path.read_text(encoding="utf-8")
        before = json.loads(text).get("results") or {}
    except (OSError, ValueError, AttributeError):
        return None
    now = state.get("results") or {}
    if not any(_hand_work(r) and not _hand_work(now.get(k) or {}) for k, r in before.items()):
        return None
    target = path.with_name(EARLIER_FILE.format(when=time.strftime("%Y-%m-%d_%H%M%S")))
    target.write_text(text, encoding="utf-8")
    for old in sorted(path.parent.glob(EARLIER_FILE.format(when="*")))[:-KEEP_EARLIER]:
        old.unlink(missing_ok=True)
    return target


def read_state(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SessionFileError(f"{path.name} could not be read as a saved session ({exc}).") from exc
    if state.get("format") != FORMAT:
        raise SessionFileError(f"{path.name} is not a saved Vole session.")
    if int(state.get("format_version", 0)) > FORMAT_VERSION:
        raise SessionFileError(f"{path.name} was saved by a newer version of Vole; update Vole to open it.")
    return state


def apply_state(session: Any, state: dict[str, Any], folder: str | Path) -> list[str]:
    """Put a saved session into ``session``, which is emptied first: nothing of the work before may stay (a
    scale line once did, and changed every distance of the work opened after it). If the file cannot be
    applied the session is left empty, so that a half-opened study is never saved over a whole one."""
    session.reset()
    try:
        return _apply(session, state, folder)
    except SessionFileError:
        session.reset()
        raise
    except Exception as exc:
        session.reset()
        raise SessionFileError(f"This saved work could not be opened ({type(exc).__name__}: {exc}). The file was left "
                               "as it is.") from exc


KEPT = " Its corrections, checks and scoring are kept in the saved work."


def _moved(path: Path, folder: Path) -> Path:
    """Where a file of a results folder is now that the folder was moved or renamed: the same place inside
    ``folder``, if it is there; else ``path`` as it was."""
    if path.exists():
        return path
    for i in range(1, len(path.parts)):
        here = Path(folder).joinpath(*path.parts[i:])
        if here.is_file():
            return here
    return path


def _apply(session: Any, state: dict[str, Any], folder: str | Path) -> list[str]:
    """See :func:`apply_state`. Videos are indexed here (a
    second or two each); track files are read and the measures computed again. Returns plain
    sentences about anything that could not be restored (a video or track file that moved)."""
    from vole.corrections import Correction
    from vole.tracks import load_tracks
    from vole.validation import Answer, CheckFrame
    from vole.video import build_index

    from .arena_fit import FIT_FORMAT, fit_from_dict

    folder = Path(folder)
    problems: list[str] = []
    session.assay_id = state["assay_id"]
    if state.get("custom_test"):
        from vole.measures.builder import BuiltTest

        session.custom_test = BuiltTest.from_dict(state["custom_test"])
    session.duration_min = float(state["duration_min"])
    session.entry_rule, session.entry_depth_cm = state["entry_rule"], float(state["entry_depth_cm"])
    if (int(state.get("format_version", 1)) < 2 and state["assay_id"] == "y_maze_alternation"
            and state["entry_rule"] == "depth"):
        problems.append(
            "This work was saved when the Y-maze's default entry rule was the body centre "
            f"{session.entry_depth_cm:g} cm into the arm, and it keeps that rule. The default is now "
            "85% of the body in the arm (Assay step); the results files say which rule was used.")
    session.polarity, session.animal_length_cm = state["polarity"], float(state["animal_length_cm"])
    session._shared_animals = int(state.get("shared_animals", 2))
    session.pose_model = state.get("pose_model", "") or ""
    session.pose_model_sha256 = state.get("pose_model_sha256", "") or ""
    labels_file = Path(folder) / "vole_labels.json"
    if labels_file.is_file():
        from vole.pose.labels import LabelStore

        try:
            session.labels = LabelStore.load(labels_file)
        except (OSError, ValueError, KeyError):
            session.labels = None
    session.out_dir = Path(state["out_dir"]) if state.get("out_dir") and Path(state["out_dir"]).is_dir() else folder
    if state.get("behaviours"):
        from vole.behaviour.workspace import Workspace

        try:
            session.behaviours = Workspace.from_dict(state["behaviours"])
            for b, why in session.behaviours.missing.items():
                problems.append(f"{b.capitalize()}: {why}.")
        except (OSError, ValueError, KeyError) as exc:
            problems.append(f"The behaviours could not be restored ({exc}); add them again on the Behaviours window.")
    checks = state.get("behaviour_checks") or {}
    if isinstance(checks, dict):  # the bouts looked at by eye: subject -> behaviour -> start -> agreed
        session.behaviour_checks = {str(k): {str(n): {str(t): bool(v) for t, v in (per or {}).items()}
                                             for n, per in (by or {}).items()} for k, by in checks.items()}
    names = state.get("pattern_names") or {}
    if isinstance(names, dict):
        session._pattern_names = {int(k): str(v) for k, v in names.items() if str(k).isdigit()}
    for p in state["videos"]:
        entry = session.add_video(Path(p))
        if entry is None:
            continue
        try:
            session.set_index(entry.key, build_index(entry.path))
        except Exception as exc:  # noqa: BLE001 - reported to the user, the rest still opens
            session.set_index(entry.key, None, str(exc))
            saved = (state.get("results") or {}).get(p) or (state.get("results") or {}).get(entry.key)
            problems.append(f"{entry.name} could not be opened ({exc}); its results are not shown."
                            + (KEPT + " Open this work again when the video is back." if saved else ""))
    for key, s in state.get("subjects", {}).items():
        entry = session.video(key)
        if entry is not None:
            entry.animal, entry.group, entry.treatment = s.get("animal", ""), s.get("group", ""), s.get("treatment", "")
            entry.extra = {str(k): str(v) for k, v in (s.get("columns") or {}).items()}
            entry.paired_side = s.get("paired_side", "") if s.get("paired_side") in (
                "left", "right", "object_1", "object_2") else ""
    columns = [str(c) for c in state.get("extra_columns") or []]
    if "extra_columns" not in state and any((s or {}).get("treatment") for s in state.get("subjects", {}).values()):
        columns = ["Treatment"]  # work saved before the user's own columns: its Treatment column is kept
    session.extra_columns = columns
    session.summary_by = state.get("summary_by") if state.get("summary_by") in columns else ""
    for key, pf in (state.get("points_files") or {}).items():
        entry = session.video(key)
        if entry is not None and isinstance(pf, dict) and pf.get("file"):
            entry.points_file = str(pf["file"])
            entry.points_options = dict(pf.get("options") or {})
            entry.points_sha256 = str(pf.get("sha256") or "")
    if state.get("camera_reference") and session.video(state["camera_reference"]) is not None:
        session.camera_reference = state["camera_reference"]
    fit = state.get("fit")
    if fit is not None:
        session.fit = fit_from_dict({"format": FIT_FORMAT, **fit} if "format" not in fit else fit)
    line = state.get("scale_line")
    if isinstance(line, dict) and line.get("a") and line.get("b"):
        session.scale_line = {"a": tuple(map(float, line["a"])), "b": tuple(map(float, line["b"])),
                              "cm": float(line.get("cm") or 0.0)}
    for key, own in (state.get("video_fits") or {}).items():  # videos whose maze moved: their own fits
        try:
            session.video_fits[str(key)] = fit_from_dict(own)
        except (ValueError, KeyError, TypeError) as exc:
            problems.append(f"The own fit of {Path(key).name} could not be restored ({exc}); fit it again.")
    if state.get("immobility_rule"):
        from vole.measures import ImmobilityRule

        session.immobility_rule = ImmobilityRule(**state["immobility_rule"])
    session.check_done = bool(state.get("check_done"))
    for key, saved in state.get("results", {}).items():
        entry = session.video(key)
        if entry is None:
            continue
        if not entry.ok:
            session.not_opened[key] = saved
            continue
        tracks_file = Path(saved["paths"].get("tracks", ""))
        if not tracks_file.is_absolute():
            tracks_file = folder / tracks_file
        if not tracks_file.exists():
            tracks_file = _moved(tracks_file, folder)
        if not tracks_file.exists():
            session.not_opened[key] = saved
            problems.append(f"The track file of {entry.name} was not found ({tracks_file}); bring it back and open this "
                            "work again, or run this video again." + (KEPT if _hand_work(saved) else ""))
            continue
        tracks = load_tracks(tracks_file)
        about = tracks.attrs.get("video")
        made_from = about.get("fingerprint") if isinstance(about, dict) else None
        if made_from and made_from != entry.index.fingerprint:
            session.not_opened[key] = saved
            problems.append(f"{entry.name} is not the video its results were made from: another file has taken its place. "
                            "Its results are not shown; put the first one back and open this work again, or run this "
                            "video again." + (KEPT if _hand_work(saved) else ""))
            continue
        r = session.result(key)
        r.paths = {k: str(_moved(Path(p), folder)) for k, p in saved["paths"].items()}
        r.tracks, r.status, r.progress = tracks, "done", 1.0
        r.start_s = saved.get("start_s")
        r.corrections = [Correction.from_dict(c) for c in saved.get("corrections", [])]
        r.undone = [Correction.from_dict(c) for c in saved.get("undone", [])]
        r.check_attempt = int(saved.get("check_attempt", 0))
        r.check_seed = saved.get("check_seed")
        r.check_window = tuple(saved["check_window"]) if saved.get("check_window") else None
        frames = saved.get("check_frames")
        r.check_frames = [CheckFrame(int(f["frame"]), f["reason"]) for f in frames] if frames is not None else None
        r.answers = {a.frame: a for a in (Answer.from_dict(d) for d in saved.get("answers", []))}
        r.validation = saved.get("validation")
        r.manual_score = _layer_from_dict(saved.get("manual_score"))
        r.explore_score = _layer_from_dict(saved.get("explore_score"))
        r.mouse_scores = {int(k): _layer_from_dict(v) for k, v in (saved.get("mouse_scores") or {}).items() if v}
        if saved.get("manual_tracks"):
            hand = folder / saved["manual_tracks"]
            if hand.exists():
                r.manual_tracks = load_tracks(hand)
            else:
                problems.append(f"The positions marked by hand on {entry.name} were not found ({hand.name}).")
        try:
            session.remeasure(key, emit=False)  # also compares the hand scoring and marks again
        except (ValueError, KeyError, IndexError) as exc:  # one video must not keep the others from opening
            session.results.pop(key, None)
            session.not_opened[key] = saved
            problems.append(f"The results of {entry.name} could not be restored ({exc})." + KEPT)
    session.confirmed = set(int(s) for s in state.get("confirmed", []))
    session.changed.emit("opened")
    return problems


def open_session(session: Any, path: str | Path) -> list[str]:
    """Read a saved session file into ``session``; see :func:`apply_state`."""
    path = Path(path)
    return apply_state(session, read_state(path), path.parent)
