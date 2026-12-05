"""The room's clock: when a recording file started, and Zeitgeber time (docs/HOMECAGE.md, step H1).

A home-cage camera writes one file after another (the Raspberry Pi rig: ``rig01_YYYYMMDD_HHMMSS.mp4``, one an
hour). Each file's start on the wall clock comes, in order of trust, from

1. its **name**, when it holds a date and time (``YYYYMMDD_HHMMSS``, ``YYYY-MM-DD_HH-MM-SS``,
   ``YYYYMMDDTHHMMSS`` and similar; the last such group in the name is used);
2. the container's **creation time** (written by many cameras; often in UTC, so it is used only when the
   name has none, and said so);
3. never the file's modification time on its own: copying a file changes it.

Times are local wall-clock times without a time zone, as the light timer in an animal room keeps them.
Zeitgeber time (ZT) is hours since lights-on, 0 to 24; ZT12 is lights-off on a 12:12 cycle.
"""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass
from pathlib import Path

# date then time, with optional separators; the time's seconds optional
_STAMP = re.compile(
    r"(?<!\d)(?P<y>(?:19|20)\d{2})[-_.]?(?P<mo>[01]\d)[-_.]?(?P<d>[0-3]\d)"
    r"[-_T .]?(?P<h>[0-2]\d)[-_:.h]?(?P<mi>[0-5]\d)(?:[-_:.m]?(?P<s>[0-5]\d))?(?!\d)"
)


def start_from_name(name: str) -> dt.datetime | None:
    """The wall-clock start written in a file name, or None. The last date-and-time group wins."""
    found = None
    for m in _STAMP.finditer(Path(name).stem):
        try:
            found = dt.datetime(int(m["y"]), int(m["mo"]), int(m["d"]), int(m["h"]), int(m["mi"]),
                                int(m["s"] or 0))
        except ValueError:
            continue
    return found


def start_from_container(path: str | Path) -> dt.datetime | None:
    """The container's creation time (as written, time zone dropped), or None."""
    import av

    try:
        with av.open(str(path)) as c:
            raw = c.metadata.get("creation_time") or c.streams.video[0].metadata.get("creation_time")
    except Exception:  # noqa: BLE001 - a file that cannot be read has no time
        return None
    if not raw:
        return None
    try:
        t = dt.datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    return t.replace(tzinfo=None)


@dataclass(frozen=True)
class LightSchedule:
    """Lights on at ``lights_on`` (local "HH:MM") for ``light_hours`` hours each day."""

    lights_on: str = "07:00"
    light_hours: float = 12.0

    def __post_init__(self) -> None:
        h, m = self._hm()
        if not (0 <= h < 24 and 0 <= m < 60):
            raise ValueError(f"lights_on must be HH:MM, got {self.lights_on!r}")
        if not 0 < self.light_hours < 24:
            raise ValueError("light_hours must be between 0 and 24")

    def _hm(self) -> tuple[int, int]:
        try:
            h, m = (int(x) for x in self.lights_on.split(":"))
        except ValueError as e:
            raise ValueError(f"lights_on must be HH:MM, got {self.lights_on!r}") from e
        return h, m

    def zt_hours(self, when: dt.datetime) -> float:
        """Zeitgeber time of a wall-clock moment: hours since the last lights-on (0 to 24)."""
        h, m = self._hm()
        since = (when.hour - h) * 3600 + (when.minute - m) * 60 + when.second + when.microsecond / 1e6
        return (since / 3600.0) % 24.0

    def is_dark(self, when: dt.datetime) -> bool:
        return self.zt_hours(when) >= self.light_hours

    def zt_day(self, when: dt.datetime) -> dt.date:
        """The date of the lights-on that began this light-dark cycle (a night belongs to its evening)."""
        h, m = self._hm()
        on = when.replace(hour=h, minute=m, second=0, microsecond=0)
        return (on if when >= on else on - dt.timedelta(days=1)).date()

    def lights_off(self) -> str:
        h, m = self._hm()
        total = (h * 60 + m + round(self.light_hours * 60)) % (24 * 60)
        return f"{total // 60:02d}:{total % 60:02d}"
