"""A home-cage study as the application works on it (docs/HOMECAGE.md, step H7), with no Qt: everything the study
screen does is callable here.

The study lives in a results folder: ``vole_homecage.json`` (``study.HomeCageStudy``) and, per cage,
``cages/<cage>/``:
- ``arena.json``: the cage floor (polygon, full-picture pixels), pixels per cm, typed animal length, the mice's
  coat against the floor (``polarity``), zones (shelter, nest, food window, spout);
- ``<file stem>_tracked.h5`` and ``<file stem>_pictures.npz``: each file tracked as a home cage (H2, every n-th
  frame, H5) and its pictures of each mouse alone (H3);
- ``cage_model.json`` / ``.pt``: what the cage's mice look like (H3), named by the person from picture strips
  (``group_strips.npz``, kept so that naming can wait for another day);
- ``<file stem>_names.h5``: the file's tracks under the cage's names (``names.cage_tracks``).

Exports go to ``homecage_measures.csv`` (the long table, H4; per mouse only from files whose names passed their
exam, "all mice" from every tracked file; each row with its day's recorded hours and share of mice accounted for),
``homecage_circadian.csv`` (Van Someren's measures per mouse), ``homecage_quality.csv`` (the daily lines, H5) and
``homecage_run_record.json`` (version, revision, settings, arenas, files and how each was tracked and named).
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .series import CageTimeline, scan_folder
from .study import Cage, HomeCageStudy

CAGES_DIR = "cages"
LEARN_FILES = 5  # the naming period: the first files of a cage with mice apart
TRACKED_FPS = 5.0  # every-hour tier: about five tracked frames a second (H5: every third frame of 15 fps)
ALL_MICE = "all mice"  # the cage's mice together (rows from every file, named or not)


@dataclass
class CageArena:
    floor: list[list[float]]
    px_per_cm: float
    animal_length_cm: float = 9.0
    polarity: str = "dark"
    zones: dict = field(default_factory=dict)  # name -> polygon or {"centre": [x, y], "radius": r}

    def mask(self, width: int, height: int) -> np.ndarray:
        import cv2

        m = np.zeros((height, width), np.uint8)
        cv2.fillPoly(m, [np.round(np.asarray(self.floor)).astype(np.int32)], 1)
        return m.astype(bool)


@dataclass
class FileStatus:
    name: str
    start: str | None
    hours: float | None
    tracked: bool
    named: bool
    problem: str = ""


class HomeCageWorkspace:
    """One home-cage study in its results folder (see the module)."""

    def __init__(self, folder: str | Path, study: HomeCageStudy | None = None) -> None:
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        if study is not None:
            self.study = study
            self.save()
        elif (self.folder / "vole_homecage.json").exists():
            self.study = HomeCageStudy.load(self.folder)
        else:
            self.study = HomeCageStudy()
            self.save()
        self._cache: dict = {}  # (kind, cage, file stem) -> (the file's modification time and settings, result)
        self._known: dict = {}  # cage -> {path text: RecordingFile}, files already read (scan_folder known=)
        self._models: dict = {}  # cage -> (model files' modification times, CageModel)

    # ------------------------------------------------------------------ study and cages
    def save(self) -> None:
        self.study.save(self.folder)

    def cage_dir(self, cage: str) -> Path:
        d = self.folder / CAGES_DIR / cage
        d.mkdir(parents=True, exist_ok=True)
        return d

    def add_cage(self, cage: Cage) -> None:
        self.study.cages = [c for c in self.study.cages if c.name != cage.name] + [cage]
        self.save()

    def set_arena(self, cage: str, arena: CageArena) -> None:
        (self.cage_dir(cage) / "arena.json").write_text(json.dumps(asdict(arena), indent=1), encoding="utf-8")

    def arena(self, cage: str) -> CageArena | None:
        p = self.cage_dir(cage) / "arena.json"
        return CageArena(**json.loads(p.read_text(encoding="utf-8"))) if p.exists() else None

    def timeline(self, cage: str) -> CageTimeline:
        """The cage folder's files on the clock; files unchanged since the last look are not read again."""
        c = self.study.cage(cage)
        if not c.folder:
            return CageTimeline(files=[])
        known = self._known.setdefault(cage, {})
        tl = scan_folder(c.folder, c.file_pattern, known=known)
        known.clear()
        known.update({str(f.path): f for f in tl.files})
        return tl

    def files(self, cage: str) -> list[FileStatus]:
        d = self.cage_dir(cage)
        out = []
        for f in self.timeline(cage).files:
            stem = f.path.stem
            out.append(FileStatus(name=f.path.name, start=f.start.isoformat(sep=" ") if f.start else None,
                                  hours=None if f.duration_s is None else f.duration_s / 3600.0,
                                  tracked=(d / f"{stem}_tracked.h5").exists(), named=(d / f"{stem}_names.h5").exists(),
                                  problem=f.problem))
        return out

    # ------------------------------------------------------------------ tracking (H2, H5)
    def track_file(self, cage: str, file_name: str, every: int | None = None,  # noqa: ANN001
                   progress=None, stop=None) -> dict | None:
        """Track one file of a cage as a home cage and keep its pictures for naming. ``every``: track every n-th
        frame (default: about ``TRACKED_FPS`` tracked frames a second whatever the camera's rate, the rate the
        accuracy and speed of H5 were measured at). Returns its quality (``quality.file_quality``), or None when
        ``stop()`` became true or ``progress`` returned False (nothing is written: the file is still to track)."""
        from vole.tracking.classical.multi import CageOptions, track_video_multi
        from vole.tracking.context import TrackerContext
        from vole.tracks import save_tracks
        from vole.video import VideoReader

        from .background import other_samples
        from .names import file_pictures
        from .quality import file_quality
        from .scenes import scene_changes

        c = self.study.cage(cage)
        arena = self.arena(cage)
        if arena is None:
            raise ValueError(f"cage {cage}: draw the cage floor first")
        path = Path(c.folder) / file_name
        with VideoReader(path) as r:
            w, h = r.index.width, r.index.height
            fps = float(r.index.nominal_fps or 0.0)
        if every is None:
            every = max(1, int(round(fps / TRACKED_FPS))) if fps > 0 else 3
        ctx = TrackerContext(arena_mask=arena.mask(w, h), px_per_cm=arena.px_per_cm, polarity=arena.polarity,
                             n_animals=len(c.mice), animal_length_cm=arena.animal_length_cm)
        d = self.cage_dir(cage)
        t = time.perf_counter()
        others = other_samples(self.timeline(cage), path, ctx, cache_dir=d / "samples")
        cuts = tuple(x["frame"] for x in scene_changes(path, ctx))
        tracks = track_video_multi(path, ctx, learned_identity="off", progress=progress,
                                   cage=CageOptions(other_samples=others, scene_changes=cuts, every=every))
        if tracks.attrs.get("cancelled") or (stop is not None and stop()):
            return None
        tracks.attrs["seconds_to_track"] = time.perf_counter() - t
        tracks.attrs["source_file"] = file_name
        save_tracks(tracks, d / f"{path.stem}_tracked.h5")
        file_pictures(path, tracks).save(d / f"{path.stem}_pictures.npz")
        return file_quality(tracks)

    # ------------------------------------------------------------------ several files at once (H5)
    def track_jobs(self, jobs: list[tuple[str, str]], processes: int | None = None, every: int | None = None,
                   progress=None, stop=None, on_file=None) -> dict:  # noqa: ANN001
        """Track several files, each ``(cage, file name)``, in ``processes`` worker processes at once (default
        ``homecage_processes``: one per two processor threads, as many as memory allows, at most eight; H5
        measured near-linear gains up to eight). ``progress(share of all files)``; ``stop()`` true ends the run:
        files being tracked are abandoned (nothing of theirs is written; they are tracked again next time) and no
        new one starts. ``on_file(cage, name, quality or error words)`` as each file finishes. Returns
        ``{(cage, name): quality dict, or the error's words}``; files stopped before they finished are left out."""
        from vole.machine import homecage_processes

        jobs = list(jobs)
        out: dict = {}
        if not jobs:
            return out
        n = max(1, min(len(jobs), processes or homecage_processes(len(jobs))))
        share = {j: 0.0 for j in jobs}

        def report() -> None:
            if progress is not None:
                progress(sum(share.values()) / len(jobs))

        def finished(job: tuple[str, str], value: object) -> None:
            out[job] = value
            share[job] = 1.0
            report()
            if on_file is not None:
                on_file(job[0], job[1], value)

        if n == 1:
            for job in jobs:
                if stop is not None and stop():
                    break

                def one(x: float, job: tuple[str, str] = job) -> bool:
                    share[job] = float(x)
                    report()
                    return not (stop is not None and stop())
                try:
                    q = self.track_file(*job, every=every, progress=one, stop=stop)
                except Exception as exc:  # noqa: BLE001 - one bad file must not end the run
                    finished(job, plain_words(exc))
                    continue
                if q is not None:
                    finished(job, q)
            return out

        import multiprocessing as mp
        import queue as queue_mod
        from concurrent.futures import ProcessPoolExecutor

        ctx = mp.get_context("spawn")
        messages = ctx.Queue()
        stopping = ctx.Event()
        with ProcessPoolExecutor(max_workers=n, mp_context=ctx, initializer=_worker_start,
                                 initargs=(messages, stopping)) as pool:
            futures = {pool.submit(_worker_track, str(self.folder), c, f, every): (c, f) for c, f in jobs}
            pending = set(futures)
            while pending:
                try:
                    while True:
                        job, x = messages.get(timeout=0.25)
                        if share.get(job, 1.0) < 1.0:
                            share[job] = float(x)
                except queue_mod.Empty:
                    pass
                report()
                if stop is not None and stop() and not stopping.is_set():
                    stopping.set()
                    for fu in pending:
                        fu.cancel()
                for fu in [f for f in pending if f.done()]:
                    pending.discard(fu)
                    job = futures[fu]
                    if fu.cancelled():
                        continue
                    exc = fu.exception()
                    if exc is not None:
                        finished(job, plain_words(exc))
                    elif fu.result() is not None:
                        finished(job, fu.result())
        return out

    def _tracked(self, cage: str, stem: str):  # noqa: ANN202
        from vole.tracks import load_tracks

        from .names import FilePictures

        d = self.cage_dir(cage)
        return load_tracks(d / f"{stem}_tracked.h5"), FilePictures.load(d / f"{stem}_pictures.npz")

    # ------------------------------------------------------------------ names (H3)
    def learn_cage(self, cage: str, n_files: int = LEARN_FILES, device: str = "auto") -> list[np.ndarray]:
        """Learn what the cage's mice look like from its first tracked files with mice apart; returns one picture
        strip per group for the person to name (``name_mice``)."""
        from .names import file_fragments, group_strips, learn_cage

        chosen = []
        for f in self.files(cage):
            if f.tracked:
                tracks, fp = self._tracked(cage, Path(f.name).stem)
                if len(fp):
                    chosen.append((fp, file_fragments(fp, tracks), tracks))
            if len(chosen) >= n_files:
                break
        if not chosen:
            raise ValueError(f"cage {cage}: track some files with the mice awake first")
        model, rec = learn_cage(chosen, len(self.study.cage(cage).mice), device=device)
        files = rec.pop("_files")
        model.save(self.cage_dir(cage) / "cage_model.json")
        (self.cage_dir(cage) / "cage_learning.json").write_text(
            json.dumps({k: v for k, v in rec.items() if not k.startswith("_")}, indent=1, default=float),
            encoding="utf-8")
        strips = group_strips(rec, model, [fp for fp, _ in files])
        np.savez_compressed(self.cage_dir(cage) / "group_strips.npz", **{f"group_{k}": a for k, a in enumerate(strips)})
        return strips

    def strips(self, cage: str) -> list[np.ndarray]:
        """The picture strips of the last learning (one per group), or none."""
        p = self.cage_dir(cage) / "group_strips.npz"
        if not p.exists():
            return []
        d = np.load(p)
        return [d[f"group_{k}"] for k in range(len(d.files))]

    def model(self, cage: str):  # noqa: ANN201
        """The cage's learned model, read again only when its files change."""
        from .names import CageModel

        p = self.cage_dir(cage) / "cage_model.json"
        if not p.exists():
            return None
        pt = p.with_suffix(".pt")
        stamp = (p.stat().st_mtime_ns, pt.stat().st_mtime_ns if pt.exists() else 0)
        hit = self._models.get(cage)
        if hit is None or hit[0] != stamp:
            hit = self._models[cage] = (stamp, CageModel.load(p))
        return hit[1]

    def name_mice(self, cage: str, names: dict[int, str]) -> None:
        """The person's names for the groups (group number -> mouse name of the study)."""
        known = {m.name for m in self.study.cage(cage).mice}
        if set(names.values()) - known:
            raise ValueError(f"cage {cage}: name the groups after the cage's mice ({', '.join(sorted(known))})")
        model = self.model(cage)
        if model is None:
            raise ValueError(f"cage {cage}: learn what the mice look like first")
        model.named(names).save(self.cage_dir(cage) / "cage_model.json")

    def name_files(self, cage: str, again: bool = False) -> list[dict]:
        """Give every tracked file the cage's names (in order of time, the cage refreshed after each file that
        passes); returns per file whether it passed and the share of found time with a sure name."""
        from vole.tracks import save_tracks

        from .names import cage_tracks, file_fragments, name_file

        model = self.model(cage)
        if model is None or model.names[0].startswith("group_"):
            raise ValueError(f"cage {cage}: name the mice first")
        out = []
        d = self.cage_dir(cage)
        for f in self.files(cage):
            stem = Path(f.name).stem
            if not f.tracked or (f.named and not again):
                continue
            tracks, fp = self._tracked(cage, stem)
            res = name_file(model, fp, file_fragments(fp, tracks), tracks, file=stem)
            model.refresh(res)
            save_tracks(cage_tracks(tracks, res, model), d / f"{stem}_names.h5")
            out.append({"file": f.name, "passed": res.passed, "names_sure": res.sure_share,
                        "name_again": model.name_again(res)})
        model.save(d / "cage_model.json")
        return out

    # ------------------------------------------------------------------ quality (H5) and measures (H4)
    def _shown(self, cage: str, stem: str):  # noqa: ANN202
        from vole.tracks import load_tracks

        d = self.cage_dir(cage)
        p = d / f"{stem}_names.h5"
        return load_tracks(p if p.exists() else d / f"{stem}_tracked.h5")

    def _cached(self, kind: str, cage: str, stem: str, key: object, make):  # noqa: ANN001, ANN202
        """A per-file result kept until the file's tracks (or names) change: weeks of files are not read again
        each time a tab is shown."""
        d = self.cage_dir(cage)
        p = d / f"{stem}_names.h5"
        p = p if p.exists() else d / f"{stem}_tracked.h5"
        stamp = (str(p), p.stat().st_mtime_ns, key)
        hit = self._cache.get((kind, cage, stem))
        if hit is not None and hit[0] == stamp:
            return hit[1]
        value = make()
        self._cache[(kind, cage, stem)] = (stamp, value)
        return value

    def quality(self, cage: str) -> list[dict]:
        from .quality import day_quality, file_quality

        qs = {f.name: self._cached("quality", cage, Path(f.name).stem, None,
                                   lambda f=f: file_quality(self._shown(cage, Path(f.name).stem)))
              for f in self.files(cage) if f.tracked}
        return day_quality(self.timeline(cage), qs, self.study.lights, cage=cage)

    def measure_rows(self, cage: str) -> list[dict]:
        """The long table's rows of every tracked file of a cage. Per-mouse (and per-pair) rows only from files
        whose names passed their exam (a tracked animal is not the same mouse from one file to the next until
        named); every file's mice also summed as "all mice". Each row says how its file was named (``names``:
        "named", "exam failed" or "not named")."""
        from .measures import CageMeasureSettings

        arena = self.arena(cage)
        st = CageMeasureSettings(bin_h=self.study.bin_minutes / 60.0)
        rows = []
        for rf in self.timeline(cage).files:
            stem = rf.path.stem
            if rf.start is None or not (self.cage_dir(cage) / f"{stem}_tracked.h5").exists():
                continue
            key = (rf.start, self.study.lights, arena.px_per_cm, json.dumps(arena.zones, sort_keys=True), st)
            rows += self._cached("rows", cage, stem, key, lambda stem=stem, rf=rf: self._file_rows(
                cage, stem, rf, arena, st))
        group = self.study.cage(cage).group
        return [{**r, "group": group} for r in rows]

    def _file_rows(self, cage: str, stem: str, rf, arena: CageArena, st) -> list[dict]:  # noqa: ANN001
        from .measures import file_rows

        tracks = self._shown(cage, stem)
        names = tracks.attrs.get("cage_names")
        status = "not named" if not names else ("named" if names.get("passed") else "exam failed")
        rows = file_rows(tracks, rf.start, self.study.lights, arena.px_per_cm, arena.zones, st, cage=cage,
                         file=rf.path.name)
        together = [{**r, "mouse": ALL_MICE} for r in rows if "+" not in r["mouse"]]
        mine = rows if status == "named" else []
        return [{**r, "names": status} for r in mine + together]

    def run_record(self) -> dict:
        """What the export was made from: Vole's version and revision, the study, the measure settings, and per
        cage its arena and every tracked file with how it was tracked and named."""
        from vole import __version__
        from vole.pipeline import code_revision

        from .measures import CageMeasureSettings, settings_record

        cages = {}
        for c in self.study.cages:
            arena = self.arena(c.name)
            files = []
            for f in self.files(c.name):
                if not f.tracked:
                    continue
                tr = self._shown(c.name, Path(f.name).stem)
                hc = tr.attrs.get("home_cage", {})
                files.append({"file": f.name, "start": f.start, "frame_step": int(tr.attrs.get("frame_step", 1)),
                              "home_cage": hc, "names": tr.attrs.get("cage_names"),
                              "video": tr.attrs.get("video"), "tracker": tr.attrs.get("tracker"),
                              "tracker_version": tr.attrs.get("version"), "params": tr.attrs.get("params")})
            model = self.cage_dir(c.name) / "cage_model.json"
            cages[c.name] = {"arena": asdict(arena) if arena else None, "files": files,
                             "cage_model": json.loads(model.read_text(encoding="utf-8")) if model.exists() else None}
        return {"what": "Vole home-cage study export", "version": __version__, "code_revision": code_revision(),
                "made": time.strftime("%Y-%m-%d %H:%M:%S"), "study": asdict(self.study),
                "measure_settings": settings_record(CageMeasureSettings(bin_h=self.study.bin_minutes / 60.0)),
                "notes": ["Per-mouse rows come only from files whose names passed their exam; 'all mice' rows "
                          "from every tracked file.",
                          "Files are measured one by one: a sleep bout running from one file into the next "
                          "counts as two, and a run of still seconds cut by a file's end may fall short of 40 s.",
                          "Circadian measures use each hour's activity per hour recorded."],
                "cages": cages}

    def export(self) -> dict[str, Path]:
        """The long table, the circadian measures, the daily quality lines and the run record, in the results
        folder."""
        import pandas as pd

        from .measures import circadian, hourly_series, long_table

        rows, days = [], []
        for c in self.study.cages:
            if self.arena(c.name) is None:
                continue
            rows += self.measure_rows(c.name)
            days += [{k: v for k, v in r.items() if k != "hours"} for r in self.quality(c.name)]
        table = long_table(rows)
        circ = []
        if len(table):
            groups = {c.name: c.group for c in self.study.cages}
            table.insert(1, "group", table["cage"].map(groups))
            q = pd.DataFrame(days)
            if len(q):
                q = q.rename(columns={"recorded_h": "day_recorded_h", "accounted": "day_mice_accounted"})
                table = table.merge(q[["cage", "day", "day_recorded_h", "day_mice_accounted"]], on=["cage", "day"],
                                    how="left")
            for (cage, mouse), _ in table[~table.mouse.str.contains("+", regex=False)].groupby(["cage", "mouse"]):
                for measure in ("distance_cm", "moving_s"):
                    x = hourly_series(table, cage, mouse, measure)
                    circ.append({"cage": cage, "group": groups.get(cage), "mouse": mouse, "activity": measure,
                                 "hours_recorded": int(np.isfinite(x).sum()), **circadian(x)})
        paths = {"measures": self.folder / "homecage_measures.csv", "quality": self.folder / "homecage_quality.csv",
                 "circadian": self.folder / "homecage_circadian.csv",
                 "run_record": self.folder / "homecage_run_record.json"}
        table.to_csv(paths["measures"], index=False)
        pd.DataFrame(days).to_csv(paths["quality"], index=False)
        pd.DataFrame(circ).to_csv(paths["circadian"], index=False)
        paths["run_record"].write_text(json.dumps(self.run_record(), indent=1, default=str), encoding="utf-8")
        return paths

    def actogram(self, cage: str, mouse: str, measure: str = "distance_cm") -> tuple[list[str], np.ndarray]:
        """Days of the light cycle and a (days, bins per day) array of one measure for one mouse (NaN where not
        recorded): the actogram's rows."""
        from .measures import long_table

        table = long_table(self.measure_rows(cage))
        bins = int(round(24 * 60 / self.study.bin_minutes))
        if not len(table):
            return [], np.zeros((0, bins))
        t = table[(table.mouse == mouse) & (table.measure == measure)]
        days = sorted(t.day.unique())
        out = np.full((len(days), bins), np.nan)
        for _, r in t.iterrows():
            out[days.index(r.day), int(round(r.zt_bin_h * 60 / self.study.bin_minutes)) % bins] = r.value
        return days, out


def plain_words(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__


_MESSAGES = None
_STOPPING = None


def _worker_start(messages, stopping) -> None:  # noqa: ANN001
    """Each worker process: its share of the processor, and the run's message queue and stop flag."""
    global _MESSAGES, _STOPPING
    from vole.machine import limit_worker_threads

    limit_worker_threads(2)
    _MESSAGES, _STOPPING = messages, stopping


def _worker_track(folder: str, cage: str, name: str, every: int | None):  # noqa: ANN202
    if _STOPPING is not None and _STOPPING.is_set():
        return None
    ws = HomeCageWorkspace(folder)
    last = [0.0]

    def progress(x: float) -> bool:
        if x - last[0] >= 0.01 or x >= 1.0:
            last[0] = x
            _MESSAGES.put(((cage, name), float(x)))
        return not _STOPPING.is_set()

    return ws.track_file(cage, name, every=every, progress=progress, stop=_STOPPING.is_set)
