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

Exports go to ``homecage_measures.csv`` (the long table, H4) and ``homecage_quality.csv`` (the daily lines, H5).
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
EVERY = 3  # every-hour tier: every third frame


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
        c = self.study.cage(cage)
        return scan_folder(c.folder, c.file_pattern) if c.folder else CageTimeline(files=[])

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
    def track_file(self, cage: str, file_name: str, every: int = EVERY, progress=None) -> dict:  # noqa: ANN001
        """Track one file of a cage as a home cage and keep its pictures for naming. Returns its quality
        (``quality.file_quality``)."""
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
        ctx = TrackerContext(arena_mask=arena.mask(w, h), px_per_cm=arena.px_per_cm, polarity=arena.polarity,
                             n_animals=len(c.mice), animal_length_cm=arena.animal_length_cm)
        d = self.cage_dir(cage)
        t = time.perf_counter()
        others = other_samples(self.timeline(cage), path, ctx, cache_dir=d / "samples")
        cuts = tuple(x["frame"] for x in scene_changes(path, ctx))
        tracks = track_video_multi(path, ctx, learned_identity="off", progress=progress,
                                   cage=CageOptions(other_samples=others, scene_changes=cuts, every=every))
        tracks.attrs["seconds_to_track"] = time.perf_counter() - t
        tracks.attrs["source_file"] = file_name
        save_tracks(tracks, d / f"{path.stem}_tracked.h5")
        file_pictures(path, tracks).save(d / f"{path.stem}_pictures.npz")
        return file_quality(tracks)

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
        from .names import CageModel

        p = self.cage_dir(cage) / "cage_model.json"
        return CageModel.load(p) if p.exists() else None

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
        from .measures import CageMeasureSettings, file_rows

        arena = self.arena(cage)
        st = CageMeasureSettings(bin_h=self.study.bin_minutes / 60.0)
        rows = []
        for rf in self.timeline(cage).files:
            stem = rf.path.stem
            if rf.start is None or not (self.cage_dir(cage) / f"{stem}_tracked.h5").exists():
                continue
            key = (rf.start, self.study.lights, arena.px_per_cm, json.dumps(arena.zones, sort_keys=True), st)
            rows += self._cached("rows", cage, stem, key, lambda stem=stem, rf=rf: file_rows(
                self._shown(cage, stem), rf.start, self.study.lights, arena.px_per_cm, arena.zones, st, cage=cage,
                file=rf.path.name))
        group = self.study.cage(cage).group
        return [{**r, "group": group} for r in rows]

    def export(self) -> dict[str, Path]:
        """The long table of every cage's measures and the daily quality lines, as CSV in the results folder."""
        import pandas as pd

        from .measures import long_table

        rows, days = [], []
        for c in self.study.cages:
            if self.arena(c.name) is None:
                continue
            rows += self.measure_rows(c.name)
            days += [{k: v for k, v in r.items() if k != "hours"} for r in self.quality(c.name)]
        table = long_table(rows)
        if len(table):
            groups = {c.name: c.group for c in self.study.cages}
            table.insert(1, "group", table["cage"].map(groups))
        paths = {"measures": self.folder / "homecage_measures.csv", "quality": self.folder / "homecage_quality.csv"}
        table.to_csv(paths["measures"], index=False)
        pd.DataFrame(days).to_csv(paths["quality"], index=False)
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
