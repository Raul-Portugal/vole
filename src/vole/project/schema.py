"""Database layout and the ordered list of upgrade steps.

To change the layout later, append a new step to ``MIGRATIONS``; never edit an old one.
"""

from __future__ import annotations

from collections.abc import Callable
from sqlite3 import Connection

_V1 = (
    """CREATE TABLE subjects (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL UNIQUE,
        grp TEXT, treatment TEXT, sex TEXT, notes TEXT,
        extra_json TEXT NOT NULL DEFAULT '{}',
        created_at TEXT NOT NULL)""",
    """CREATE TABLE videos (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        rel_path TEXT, abs_path TEXT NOT NULL,
        fingerprint TEXT NOT NULL UNIQUE,
        n_frames INTEGER NOT NULL, duration_s REAL NOT NULL,
        width INTEGER NOT NULL, height INTEGER NOT NULL,
        nominal_fps REAL NOT NULL, size_bytes INTEGER NOT NULL,
        excluded INTEGER NOT NULL DEFAULT 0, exclusion_reason TEXT,
        added_at TEXT NOT NULL)""",
    """CREATE TABLE video_subjects (
        video_id INTEGER NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
        slot TEXT NOT NULL,
        subject_id INTEGER NOT NULL REFERENCES subjects(id),
        PRIMARY KEY (video_id, slot))""",
    """CREATE TABLE arenas (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL, version INTEGER NOT NULL,
        definition_json TEXT NOT NULL, created_at TEXT NOT NULL,
        UNIQUE (name, version))""",
    """CREATE TABLE runs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        video_id INTEGER NOT NULL REFERENCES videos(id),
        kind TEXT NOT NULL,
        status TEXT NOT NULL,
        record_json TEXT NOT NULL, record_sha256 TEXT NOT NULL,
        worker_id TEXT, progress REAL NOT NULL DEFAULT 0,
        tracks_relpath TEXT, error TEXT,
        created_at TEXT NOT NULL, started_at TEXT,
        heartbeat_at TEXT, finished_at TEXT)""",
    "CREATE INDEX runs_status ON runs(status, id)",
    "CREATE INDEX runs_video ON runs(video_id)",
    """CREATE TABLE results (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
        assay TEXT NOT NULL, measure TEXT NOT NULL, individual TEXT NOT NULL,
        value REAL, unit TEXT NOT NULL, definition TEXT NOT NULL,
        stale INTEGER NOT NULL DEFAULT 0)""",
    "CREATE INDEX results_run ON results(run_id)",
)


def _v1(conn: Connection) -> None:
    for statement in _V1:
        conn.execute(statement)


def _v2(conn: Connection) -> None:
    """How often a run was taken back from a silent worker (so a video that keeps stalling ends as
    failed instead of being restarted for ever), and the stage a running analysis is in."""
    conn.execute("ALTER TABLE runs ADD COLUMN attempts INTEGER NOT NULL DEFAULT 0")
    conn.execute("ALTER TABLE runs ADD COLUMN stage TEXT")


# Step i upgrades a database from version i to version i + 1.
MIGRATIONS: list[Callable[[Connection], None]] = [_v1, _v2]
CURRENT_VERSION = len(MIGRATIONS)
