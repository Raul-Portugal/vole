"""A home-cage study: cages, the mice in each, the room's light schedule, and what happened when
(docs/HOMECAGE.md, step H1, decision 1).

Saved as ``vole_homecage.json`` in the study's results folder. Events (stressors, cage changes, marking,
weighing, room entries, anything) are typed in or read from a CSV file with the columns
``cage, start, end, kind, note`` (``cage`` empty or ``all`` for the whole room; ``end`` may be empty).
"""

from __future__ import annotations

import csv
import datetime as dt
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .clock import LightSchedule

STUDY_FILE = "vole_homecage.json"
FORMAT_VERSION = 1
EVENT_KINDS = ("cage_change", "stressor", "marking", "weighing", "room_entry", "lights", "health_check", "other")


@dataclass
class Mouse:
    name: str
    mark: str = ""  # what the person calls its mark ("shoulder patch", "unmarked")
    group: str = ""  # treatment group; may also be set per cage
    sex: str = ""


@dataclass
class Cage:
    name: str
    folder: str = ""  # where this cage's camera files are
    group: str = ""
    mice: list[Mouse] = field(default_factory=list)
    file_pattern: str = "*.mp4"

    def __post_init__(self) -> None:
        self.mice = [m if isinstance(m, Mouse) else Mouse(**m) for m in self.mice]
        if len({m.name for m in self.mice}) != len(self.mice):
            raise ValueError(f"cage {self.name}: give every mouse a different name")
        if len(self.mice) > 4:
            raise ValueError(f"cage {self.name}: Vole follows up to four mice in one cage")


@dataclass
class Event:
    start: dt.datetime
    kind: str
    cage: str = ""  # "" = every cage
    end: dt.datetime | None = None
    note: str = ""

    def __post_init__(self) -> None:
        if isinstance(self.start, str):
            self.start = parse_when(self.start)
        if isinstance(self.end, str):
            self.end = parse_when(self.end) if self.end.strip() else None
        if self.end is not None and self.end < self.start:
            raise ValueError(f"event {self.kind} at {self.start}: it ends before it starts")
        if self.cage.strip().lower() == "all":
            self.cage = ""

    def applies_to(self, cage: str) -> bool:
        return self.cage in ("", cage)

    def to_dict(self) -> dict:
        return {"start": self.start.isoformat(sep=" "), "kind": self.kind, "cage": self.cage,
                "end": self.end.isoformat(sep=" ") if self.end else None, "note": self.note}


def parse_when(text: str) -> dt.datetime:
    """A local date and time as people type it: ``2026-12-01 14:30``, ``2026-12-01T14:30:05``,
    ``01/12/2026 14:30`` (day first)."""
    text = text.strip()
    try:
        return dt.datetime.fromisoformat(text)
    except ValueError:
        pass
    for f in ("%d/%m/%Y %H:%M", "%d/%m/%Y %H:%M:%S", "%d-%m-%Y %H:%M", "%Y/%m/%d %H:%M", "%Y/%m/%d %H:%M:%S"):
        try:
            return dt.datetime.strptime(text, f)
        except ValueError:
            continue
    raise ValueError(f"not a date and time Vole can read: {text!r} (write it like 2026-12-01 14:30)")


@dataclass
class HomeCageStudy:
    name: str = "Home-cage study"
    lights: LightSchedule = field(default_factory=LightSchedule)
    cages: list[Cage] = field(default_factory=list)
    events: list[Event] = field(default_factory=list)
    bin_minutes: int = 60

    def __post_init__(self) -> None:
        if isinstance(self.lights, dict):
            self.lights = LightSchedule(**self.lights)
        self.cages = [c if isinstance(c, Cage) else Cage(**c) for c in self.cages]
        self.events = [e if isinstance(e, Event) else Event(**e) for e in self.events]
        if len({c.name for c in self.cages}) != len(self.cages):
            raise ValueError("give every cage a different name")
        if self.bin_minutes <= 0 or 1440 % self.bin_minutes:
            raise ValueError("the time bin must divide a day evenly (for example 10, 15, 30 or 60 minutes)")

    def cage(self, name: str) -> Cage:
        for c in self.cages:
            if c.name == name:
                return c
        raise KeyError(f"no cage named {name!r}")

    def events_for(self, cage: str, kind: str | None = None) -> list[Event]:
        return sorted((e for e in self.events if e.applies_to(cage) and (kind is None or e.kind == kind)),
                      key=lambda e: e.start)

    # ---------------------------------------------------------------- files
    def to_dict(self) -> dict:
        return {"format": "vole-homecage-study", "format_version": FORMAT_VERSION, "name": self.name,
                "lights": asdict(self.lights), "bin_minutes": self.bin_minutes,
                "cages": [asdict(c) for c in self.cages], "events": [e.to_dict() for e in self.events]}

    @classmethod
    def from_dict(cls, d: dict) -> HomeCageStudy:
        if d.get("format") != "vole-homecage-study":
            raise ValueError("this is not a Vole home-cage study file")
        if int(d.get("format_version", 0)) > FORMAT_VERSION:
            raise ValueError("this study was saved by a newer Vole; update Vole to open it")
        return cls(name=d.get("name", "Home-cage study"), lights=LightSchedule(**d["lights"]),
                   cages=[Cage(**c) for c in d.get("cages", [])], events=[Event(**e) for e in d.get("events", [])],
                   bin_minutes=int(d.get("bin_minutes", 60)))

    def save(self, folder: str | Path) -> Path:
        path = Path(folder) / STUDY_FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".partial")
        tmp.write_text(json.dumps(self.to_dict(), indent=1), encoding="utf-8")
        tmp.replace(path)
        return path

    @classmethod
    def load(cls, folder_or_file: str | Path) -> HomeCageStudy:
        p = Path(folder_or_file)
        if p.is_dir():
            p = p / STUDY_FILE
        return cls.from_dict(json.loads(p.read_text(encoding="utf-8")))


def read_events_csv(path: str | Path) -> list[Event]:
    """Events from a CSV file with a header row naming at least ``start`` and ``kind`` (also ``cage``,
    ``end``, ``note``). Mistakes are refused with the row number."""
    out = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = csv.DictReader(f)
        cols = {c.strip().lower() for c in (rows.fieldnames or [])}
        if not {"start", "kind"} <= cols:
            raise ValueError("the events file needs at least the columns 'start' and 'kind'")
        for n, row in enumerate(rows, start=2):
            row = {k.strip().lower(): (v or "").strip() for k, v in row.items() if k}
            if not any(row.values()):
                continue
            try:
                out.append(Event(start=row["start"], kind=row["kind"] or "other", cage=row.get("cage", ""),
                                 end=row.get("end") or None, note=row.get("note", "")))
            except ValueError as e:
                raise ValueError(f"events file, row {n}: {e}") from e
    return out
