"""One cage's recording files placed on the room's clock (docs/HOMECAGE.md, step H1).

``scan_folder`` lists a cage's files, gives each its wall-clock start (from its name, else its container)
and length (from the container), sorts them by start, and says what lies between them: a normal gap while
the camera restarts, a long gap (recording stopped), or an overlap (the clock jumped back, or two cameras
write to one folder). Gaps are kept as gaps: nothing is filled in, so a missing hour is never read as an
hour of stillness.

A file still being written (the current hour) is not complete: it is left out of analysis until a later
file exists or it has not changed for ``settle_s`` seconds.
"""

from __future__ import annotations

import datetime as dt
import time
from dataclasses import dataclass, field
from pathlib import Path

from .clock import start_from_container, start_from_name

NORMAL_GAP_S = 10.0  # a camera restarting between files leaves a second or two
SETTLE_S = 600.0


@dataclass
class RecordingFile:
    path: Path
    start: dt.datetime | None
    duration_s: float | None
    start_from: str  # "name", "container" or "unknown"
    size: int = 0
    modified: float = 0.0
    complete: bool = True
    problem: str = ""  # plain words when the file cannot be placed or read

    @property
    def end(self) -> dt.datetime | None:
        if self.start is None or self.duration_s is None:
            return None
        return self.start + dt.timedelta(seconds=self.duration_s)


@dataclass
class Junction:
    """What lies between two files that follow each other on the clock."""

    before: Path
    after: Path
    gap_s: float  # negative: the files overlap
    kind: str  # "normal", "gap" or "overlap"


@dataclass
class CageTimeline:
    files: list[RecordingFile]  # placed files, by start
    unplaced: list[RecordingFile] = field(default_factory=list)
    junctions: list[Junction] = field(default_factory=list)

    @property
    def start(self) -> dt.datetime | None:
        return self.files[0].start if self.files else None

    @property
    def end(self) -> dt.datetime | None:
        return max((f.end for f in self.files if f.end), default=None)

    def recorded_s(self) -> float:
        return float(sum(f.duration_s or 0.0 for f in self.files))

    def gaps(self, at_least_s: float = NORMAL_GAP_S) -> list[Junction]:
        return [j for j in self.junctions if j.kind == "gap" and j.gap_s >= at_least_s]

    def overlaps(self) -> list[Junction]:
        return [j for j in self.junctions if j.kind == "overlap"]

    def locate(self, when: dt.datetime) -> tuple[RecordingFile, float] | None:
        """The file recording at a wall-clock moment and the time into it (s), or None in a gap."""
        for f in self.files:
            if f.start is not None and f.end is not None and f.start <= when < f.end:
                return f, (when - f.start).total_seconds()
        return None

    def complete_files(self) -> list[RecordingFile]:
        return [f for f in self.files if f.complete and not f.problem]

    def summary(self) -> dict:
        return {"files": len(self.files), "unplaced": len(self.unplaced),
                "first_start": self.start.isoformat(sep=" ") if self.start else None,
                "last_end": self.end.isoformat(sep=" ") if self.end else None,
                "recorded_h": round(self.recorded_s() / 3600, 3),
                "gaps": [{"after": j.before.name, "seconds": round(j.gap_s, 1)} for j in self.gaps()],
                "overlaps": [{"after": j.before.name, "seconds": round(-j.gap_s, 1)} for j in self.overlaps()],
                "still_being_written": [f.path.name for f in self.files if not f.complete]}


def _duration(path: Path) -> tuple[float | None, str]:
    import av

    try:
        with av.open(str(path)) as c:
            s = c.streams.video[0]
            if s.duration is not None and s.time_base is not None:
                return float(s.duration * s.time_base), ""
            if c.duration is not None:
                return float(c.duration) / 1e6, ""
            n = sum(1 for p in c.demux(s) if p.pts is not None)
            rate = float(s.average_rate or 0)
            return (n / rate if rate else None), ""
    except Exception as e:  # noqa: BLE001
        return None, f"could not be read as a video ({type(e).__name__})"


def describe_file(path: str | Path) -> RecordingFile:
    path = Path(path)
    st = path.stat()
    start, source = start_from_name(path.name), "name"
    if start is None:
        start, source = start_from_container(path), "container"
    if start is None:
        source = "unknown"
    duration, problem = _duration(path)
    return RecordingFile(path=path, start=start, duration_s=duration, start_from=source, size=st.st_size,
                         modified=st.st_mtime, problem=problem)


def scan_folder(folder: str | Path, pattern: str = "*.mp4", known: dict[str, RecordingFile] | None = None,
                settle_s: float = SETTLE_S, now: float | None = None) -> CageTimeline:
    """Place a cage folder's files on the clock. ``known`` (path text -> RecordingFile) skips re-reading
    files whose size and modification time have not changed (a folder rescanned every few minutes)."""
    folder = Path(folder)
    now = time.time() if now is None else now
    known = known or {}
    files = []
    for p in sorted(folder.glob(pattern)):
        if not p.is_file() or p.name.endswith(".partial"):
            continue
        st = p.stat()
        k = known.get(str(p))
        if k is not None and k.size == st.st_size and k.modified == st.st_mtime and not k.problem:
            files.append(RecordingFile(**{**k.__dict__}))
        else:
            files.append(describe_file(p))
    placed = sorted((f for f in files if f.start is not None), key=lambda f: (f.start, f.path.name))
    unplaced = [f for f in files if f.start is None]
    for f in unplaced:
        f.problem = f.problem or "no date and time in its name or its container; rename it like cage01_20261201_140000.mp4"
    # the newest file may still be growing
    for i, f in enumerate(placed):
        later = i + 1 < len(placed)
        f.complete = later or (now - f.modified) >= settle_s
        if f.duration_s is None and f.complete and not f.problem:
            f.problem = "its length could not be read"
    junctions = []
    for a, b in zip(placed[:-1], placed[1:], strict=False):
        if a.end is None:
            continue
        gap = (b.start - a.end).total_seconds()
        kind = "overlap" if gap < -1.0 else ("normal" if gap < NORMAL_GAP_S else "gap")
        junctions.append(Junction(before=a.path, after=b.path, gap_s=gap, kind=kind))
    return CageTimeline(files=placed, unplaced=unplaced, junctions=junctions)
