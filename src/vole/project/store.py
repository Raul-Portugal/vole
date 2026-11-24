"""The project store: one study in one folder, backed by a SQLite database.

The database doubles as the job queue for worker processes, so every process opens its own
connection and all changes are made inside short transactions.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import uuid
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from .errors import (
    AlreadyExists,
    FingerprintMismatch,
    NotAProject,
    NotFound,
    ProjectError,
    ProjectExists,
    RunStateError,
    SchemaTooNew,
    VideoNotFound,
)
from .models import RUN_KINDS, Arena, ResultRow, Run, RunState, Subject, Video
from .schema import CURRENT_VERSION, MIGRATIONS

DB_NAME = "project.sqlite"
SUBFOLDERS = ("tracks", "arenas", "cache")
BUSY_TIMEOUT_MS = 10_000
MAX_TAKEN_BACK = 2  # a run taken back from a silent worker this often fails on the next silence
GAVE_UP = ("The analysis of this video stopped responding {n} times and was given up. The other videos are "
           "not affected. Try it again on its own; if it stops again, convert the file (for example to MP4) "
           "and analyse the copy.")
_SUBJECT_FIELDS = ("name", "group", "treatment", "sex", "notes", "extra")
_TIME_FORMAT = "%Y-%m-%dT%H:%M:%S.%fZ"


def _now() -> str:
    """Current UTC time as a fixed-width ISO-8601 string (sorts correctly as text)."""
    return datetime.now(UTC).strftime(_TIME_FORMAT)


def _canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _is_unique_violation(exc: sqlite3.IntegrityError) -> bool:
    return "UNIQUE" in str(exc)


class Project:
    """An open project. Create one with :meth:`create` or :meth:`open`."""

    def __init__(self, path: Path, conn: sqlite3.Connection) -> None:
        self.path = path
        self._conn = conn

    # ------------------------------------------------------------------ opening

    @staticmethod
    def _connect(db_file: Path) -> sqlite3.Connection:
        # isolation_level=None: we issue BEGIN/COMMIT ourselves so transactions are explicit.
        conn = sqlite3.connect(db_file, timeout=BUSY_TIMEOUT_MS / 1000, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS}")
        # WAL needs memory shared between processes, which network and cloud-synchronised folders do not
        # give reliably (SQLite's own advice); there the older rollback journal is the safer choice
        from vole.machine import is_remote_path

        conn.execute("PRAGMA journal_mode = DELETE" if is_remote_path(db_file) else "PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    @classmethod
    def create(cls, path: str | os.PathLike[str], name: str) -> Project:
        """Make a new project folder at ``path``. Fails if a project is already there."""
        folder = Path(path).resolve()
        db_file = folder / DB_NAME
        if db_file.exists():
            raise ProjectExists(
                f"The folder '{folder}' already contains a project. "
                "Open it instead, or choose a different folder name."
            )
        folder.mkdir(parents=True, exist_ok=True)
        for sub in SUBFOLDERS:
            (folder / sub).mkdir(exist_ok=True)
        conn = cls._connect(db_file)
        project = cls(folder, conn)
        with project._tx():
            conn.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
            conn.execute("INSERT OR REPLACE INTO meta VALUES ('schema_version', '0')")
            conn.execute("INSERT OR REPLACE INTO meta VALUES ('name', ?)", (name,))
            conn.execute("INSERT OR REPLACE INTO meta VALUES ('created_at', ?)", (_now(),))
        project._migrate()
        return project

    @classmethod
    def open(cls, path: str | os.PathLike[str]) -> Project:
        """Open an existing project folder."""
        folder = Path(path).resolve()
        db_file = folder / DB_NAME
        if not db_file.is_file():
            raise NotAProject(
                f"The folder '{folder}' does not contain a vole project "
                f"(there is no {DB_NAME} file). Check the folder, or create a new project."
            )
        try:
            conn = cls._connect(db_file)
            has_meta = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='meta'"
            ).fetchone()
        except sqlite3.DatabaseError as exc:
            raise NotAProject(
                f"The file '{db_file}' could not be read as a project database ({exc}). "
                "It may be damaged; restore it from a backup."
            ) from exc
        project = cls(folder, conn)
        if not has_meta:
            conn.close()
            raise NotAProject(f"The file '{db_file}' is not a vole project database.")
        try:
            project._migrate()
        except Exception:
            conn.close()
            raise
        return project

    def _migrate(self) -> None:
        """Bring the database up to the current layout, refusing newer ones."""
        with self._tx():
            version = self.schema_version
            if version > CURRENT_VERSION:
                raise SchemaTooNew(
                    f"This project was saved by a newer version of the software "
                    f"(project layout {version}, this program understands up to "
                    f"{CURRENT_VERSION}). Update the software to open it."
                )
            for step in range(version, CURRENT_VERSION):
                MIGRATIONS[step](self._conn)
                self._conn.execute(
                    "UPDATE meta SET value = ? WHERE key = 'schema_version'", (str(step + 1),)
                )

    @property
    def schema_version(self) -> int:
        row = self._conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
        return int(row["value"]) if row else 0

    @property
    def name(self) -> str:
        row = self._conn.execute("SELECT value FROM meta WHERE key='name'").fetchone()
        return str(row["value"]) if row else ""

    def close(self) -> None:
        """Close this process's connection to the project."""
        self._conn.close()

    def __enter__(self) -> Project:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        """One write transaction; takes the write lock up front so claims cannot race."""
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            yield self._conn
        except BaseException:
            self._conn.execute("ROLLBACK")
            raise
        else:
            self._conn.execute("COMMIT")

    # ----------------------------------------------------------------- subjects

    @staticmethod
    def _subject(row: sqlite3.Row) -> Subject:
        return Subject(
            id=row["id"],
            name=row["name"],
            group=row["grp"],
            treatment=row["treatment"],
            sex=row["sex"],
            notes=row["notes"],
            extra=json.loads(row["extra_json"]),
            created_at=row["created_at"],
        )

    def add_subject(
        self,
        name: str,
        group: str | None = None,
        treatment: str | None = None,
        sex: str | None = None,
        notes: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> int:
        """Add an animal. Names must be unique. Returns its id."""
        if not name or not name.strip():
            raise ProjectError("An animal needs a name. Type one and try again.")
        try:
            with self._tx() as c:
                cur = c.execute(
                    "INSERT INTO subjects (name, grp, treatment, sex, notes, extra_json,"
                    " created_at) VALUES (?,?,?,?,?,?,?)",
                    (name, group, treatment, sex, notes, _canonical(extra or {}), _now()),
                )
        except sqlite3.IntegrityError as exc:
            if _is_unique_violation(exc):
                raise AlreadyExists(
                    f"An animal named '{name}' is already in this project. "
                    "Choose a different name."
                ) from exc
            raise
        return int(cur.lastrowid or 0)

    def get_subject(self, subject_id: int) -> Subject:
        row = self._conn.execute("SELECT * FROM subjects WHERE id=?", (subject_id,)).fetchone()
        if row is None:
            raise NotFound(f"There is no animal with id {subject_id} in this project.")
        return self._subject(row)

    def list_subjects(self) -> list[Subject]:
        rows = self._conn.execute("SELECT * FROM subjects ORDER BY id").fetchall()
        return [self._subject(r) for r in rows]

    def update_subject(self, subject_id: int, **fields: Any) -> Subject:
        """Change any of name, group, treatment, sex, notes, extra."""
        unknown = set(fields) - set(_SUBJECT_FIELDS)
        if unknown:
            raise ProjectError(
                f"Cannot change {', '.join(sorted(unknown))}. "
                f"Animals have: {', '.join(_SUBJECT_FIELDS)}."
            )
        self.get_subject(subject_id)
        if fields:
            columns = {"group": "grp", "extra": "extra_json"}
            sets, values = [], []
            for key, value in fields.items():
                sets.append(f"{columns.get(key, key)} = ?")
                values.append(_canonical(value or {}) if key == "extra" else value)
            try:
                with self._tx() as c:
                    c.execute(
                        f"UPDATE subjects SET {', '.join(sets)} WHERE id=?",
                        (*values, subject_id),
                    )
            except sqlite3.IntegrityError as exc:
                if _is_unique_violation(exc):
                    raise AlreadyExists(
                        f"An animal named '{fields.get('name')}' is already in this project. "
                        "Choose a different name."
                    ) from exc
                raise
        return self.get_subject(subject_id)

    # ------------------------------------------------------------------- videos

    @staticmethod
    def _video(row: sqlite3.Row) -> Video:
        return Video(
            id=row["id"],
            rel_path=row["rel_path"],
            abs_path=row["abs_path"],
            fingerprint=row["fingerprint"],
            n_frames=row["n_frames"],
            duration_s=row["duration_s"],
            width=row["width"],
            height=row["height"],
            nominal_fps=row["nominal_fps"],
            size_bytes=row["size_bytes"],
            excluded=bool(row["excluded"]),
            exclusion_reason=row["exclusion_reason"],
            added_at=row["added_at"],
        )

    def _locations(self, video_path: str | os.PathLike[str]) -> tuple[str | None, str]:
        """Return (path relative to the project folder or None, absolute path)."""
        absolute = Path(os.path.abspath(video_path))
        try:
            relative: str | None = Path(os.path.relpath(absolute, self.path)).as_posix()
        except ValueError:  # different drive: no relative path exists
            relative = None
        return relative, str(absolute)

    def add_video(
        self,
        path: str | os.PathLike[str],
        fingerprint: str,
        *,
        n_frames: int,
        duration_s: float,
        width: int,
        height: int,
        nominal_fps: float,
        size_bytes: int,
    ) -> int:
        """Register a video. Adding the same fingerprint again returns the existing id."""
        rel, absolute = self._locations(path)
        with self._tx() as c:
            row = c.execute("SELECT id FROM videos WHERE fingerprint=?", (fingerprint,)).fetchone()
            if row is not None:
                return int(row["id"])
            cur = c.execute(
                "INSERT INTO videos (rel_path, abs_path, fingerprint, n_frames, duration_s,"
                " width, height, nominal_fps, size_bytes, added_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (rel, absolute, fingerprint, n_frames, duration_s, width, height, nominal_fps,
                 size_bytes, _now()),
            )
        return int(cur.lastrowid or 0)

    def get_video(self, video_id: int) -> Video:
        row = self._conn.execute("SELECT * FROM videos WHERE id=?", (video_id,)).fetchone()
        if row is None:
            raise NotFound(f"There is no video with id {video_id} in this project.")
        return self._video(row)

    def list_videos(self, include_excluded: bool = False) -> list[Video]:
        sql = "SELECT * FROM videos"
        if not include_excluded:
            sql += " WHERE excluded = 0"
        rows = self._conn.execute(sql + " ORDER BY id").fetchall()
        return [self._video(r) for r in rows]

    def resolve_video(self, video_id: int) -> Path:
        """Find the video file on disk: relative location first, then the last absolute one."""
        video = self.get_video(video_id)
        if video.rel_path is not None:
            candidate = Path(os.path.normpath(self.path / video.rel_path))
            if candidate.is_file():
                return candidate
        absolute = Path(video.abs_path)
        if absolute.is_file():
            return absolute
        raise VideoNotFound(
            f"The video file '{absolute.name}' could not be found. It was last seen at "
            f"'{video.abs_path}'. Move it back there, or use 'Locate video' to point the "
            "project at its new location."
        )

    def relink_video(
        self, video_id: int, new_path: str | os.PathLike[str], fingerprint: str
    ) -> None:
        """Point a video at a new file, but only if it is the same recording."""
        video = self.get_video(video_id)
        if fingerprint != video.fingerprint:
            raise FingerprintMismatch(
                f"The file '{Path(new_path).name}' is not the same recording as "
                f"'{Path(video.abs_path).name}' (its contents differ). Choose the original "
                "file, or add this one as a new video."
            )
        rel, absolute = self._locations(new_path)
        with self._tx() as c:
            c.execute(
                "UPDATE videos SET rel_path=?, abs_path=? WHERE id=?", (rel, absolute, video_id)
            )

    def exclude_video(self, video_id: int, reason: str) -> None:
        """Leave a video out of the analysis. A reason is required and is exported."""
        if not reason or not reason.strip():
            raise ProjectError(
                "Please say why this video is being excluded; the reason is kept with the study."
            )
        self.get_video(video_id)
        with self._tx() as c:
            c.execute(
                "UPDATE videos SET excluded=1, exclusion_reason=? WHERE id=?",
                (reason.strip(), video_id),
            )

    # --------------------------------------------------- animals within a video

    def assign_subject(self, video_id: int, subject_id: int, slot: str = "1") -> None:
        """Say which animal sits in which position (slot) of a video."""
        self.get_video(video_id)
        self.get_subject(subject_id)
        with self._tx() as c:
            c.execute(
                "INSERT OR REPLACE INTO video_subjects (video_id, slot, subject_id)"
                " VALUES (?,?,?)",
                (video_id, str(slot), subject_id),
            )

    def subjects_in_video(self, video_id: int) -> list[tuple[str, Subject]]:
        rows = self._conn.execute(
            "SELECT vs.slot AS slot, s.* FROM video_subjects vs"
            " JOIN subjects s ON s.id = vs.subject_id WHERE vs.video_id=? ORDER BY vs.slot",
            (video_id,),
        ).fetchall()
        return [(r["slot"], self._subject(r)) for r in rows]

    # ------------------------------------------------------------------- arenas

    @staticmethod
    def _arena(row: sqlite3.Row) -> Arena:
        return Arena(
            id=row["id"],
            name=row["name"],
            version=row["version"],
            definition=json.loads(row["definition_json"]),
            created_at=row["created_at"],
        )

    def save_arena(self, name: str, definition: dict[str, Any]) -> int:
        """Save an arena. Saving an existing name adds a new version and keeps the old."""
        with self._tx() as c:
            row = c.execute("SELECT MAX(version) AS v FROM arenas WHERE name=?", (name,)).fetchone()
            version = (row["v"] or 0) + 1
            cur = c.execute(
                "INSERT INTO arenas (name, version, definition_json, created_at)"
                " VALUES (?,?,?,?)",
                (name, version, _canonical(definition), _now()),
            )
        return int(cur.lastrowid or 0)

    def get_arena(self, arena_id: int) -> Arena:
        row = self._conn.execute("SELECT * FROM arenas WHERE id=?", (arena_id,)).fetchone()
        if row is None:
            raise NotFound(f"There is no arena with id {arena_id} in this project.")
        return self._arena(row)

    def latest_arena(self, name: str) -> Arena:
        row = self._conn.execute(
            "SELECT * FROM arenas WHERE name=? ORDER BY version DESC LIMIT 1", (name,)
        ).fetchone()
        if row is None:
            raise NotFound(f"There is no arena called '{name}' in this project.")
        return self._arena(row)

    def list_arenas(self) -> list[Arena]:
        """Every saved version of every arena, oldest first."""
        rows = self._conn.execute("SELECT * FROM arenas ORDER BY id").fetchall()
        return [self._arena(r) for r in rows]

    # --------------------------------------------------------------- runs / queue

    @staticmethod
    def _run(row: sqlite3.Row) -> Run:
        return Run(
            id=row["id"],
            video_id=row["video_id"],
            kind=row["kind"],
            status=row["status"],
            record=json.loads(row["record_json"]),
            record_sha256=row["record_sha256"],
            worker_id=row["worker_id"],
            progress=row["progress"],
            tracks_relpath=row["tracks_relpath"],
            error=row["error"],
            created_at=row["created_at"],
            started_at=row["started_at"],
            heartbeat_at=row["heartbeat_at"],
            finished_at=row["finished_at"],
            attempts=row["attempts"] if "attempts" in row.keys() else 0,
            stage=row["stage"] if "stage" in row.keys() else None,
        )

    def run_states(self, run_ids: Iterable[int]) -> dict[int, RunState]:
        """Status, progress and stage of several runs in one read, without their settings."""
        ids = [int(i) for i in run_ids]
        out: dict[int, RunState] = {}
        for k in range(0, len(ids), 500):  # SQLite's limit on parameters
            chunk = ids[k:k + 500]
            rows = self._conn.execute(
                f"SELECT id, status, progress, stage, worker_id, error FROM runs WHERE id IN "
                f"({','.join('?' * len(chunk))})", chunk).fetchall()
            for r in rows:
                out[int(r["id"])] = RunState(int(r["id"]), r["status"], float(r["progress"]), r["stage"],
                                             r["worker_id"], r["error"])
        return out

    def enqueue_run(self, video_id: int, kind: str, record: dict[str, Any]) -> int:
        """Queue an analysis of one video with one complete set of settings."""
        if kind not in RUN_KINDS:
            raise ProjectError(
                f"Unknown kind of analysis '{kind}'. Use one of: {', '.join(RUN_KINDS)}."
            )
        self.get_video(video_id)
        text = _canonical(record)
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        with self._tx() as c:
            cur = c.execute(
                "INSERT INTO runs (video_id, kind, status, record_json, record_sha256,"
                " created_at) VALUES (?,?,?,?,?,?)",
                (video_id, kind, "queued", text, digest, _now()),
            )
        return int(cur.lastrowid or 0)

    def get_run(self, run_id: int) -> Run:
        row = self._conn.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
        if row is None:
            raise NotFound(f"There is no analysis run with id {run_id} in this project.")
        return self._run(row)

    def list_runs(self, video_id: int | None = None, status: str | None = None) -> list[Run]:
        clauses, params = [], []
        if video_id is not None:
            clauses.append("video_id=?")
            params.append(video_id)
        if status is not None:
            clauses.append("status=?")
            params.append(status)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._conn.execute(f"SELECT * FROM runs{where} ORDER BY id", params).fetchall()
        return [self._run(r) for r in rows]

    def latest_done_run(self, video_id: int, kind: str | None = None) -> Run | None:
        sql = "SELECT * FROM runs WHERE video_id=? AND status='done'"
        params: list[Any] = [video_id]
        if kind is not None:
            sql += " AND kind=?"
            params.append(kind)
        row = self._conn.execute(sql + " ORDER BY id DESC LIMIT 1", params).fetchone()
        return self._run(row) if row else None

    def claim_next_run(self, worker_id: str) -> Run | None:
        """Atomically take the oldest queued run, or return None if there is none.

        Safe to call from many processes at once: each queued run goes to exactly one caller.
        """
        with self._tx() as c:
            row = c.execute(
                "SELECT id FROM runs WHERE status='queued' ORDER BY id LIMIT 1"
            ).fetchone()
            if row is None:
                return None
            now = _now()
            c.execute(
                "UPDATE runs SET status='running', worker_id=?, started_at=?, heartbeat_at=?,"
                " progress=0, stage=NULL, error=NULL, finished_at=NULL WHERE id=?",
                (worker_id, now, now, row["id"]),
            )
        return self.get_run(int(row["id"]))

    def _transition(
        self, run_id: int, allowed: tuple[str, ...], action: str, sets: str, params: Iterable[Any],
        worker_id: str | None = None, results: Iterable[dict[str, Any]] | None = None,
    ) -> None:
        with self._tx() as c:
            row = c.execute("SELECT status, worker_id FROM runs WHERE id=?", (run_id,)).fetchone()
            if row is None:
                raise NotFound(f"There is no analysis run with id {run_id} in this project.")
            if row["status"] not in allowed:
                raise RunStateError(
                    f"Cannot {action} run {run_id}: it is '{row['status']}', but it must be "
                    f"{' or '.join(repr(a) for a in allowed)}."
                )
            if worker_id is not None and row["worker_id"] != worker_id:
                raise RunStateError(
                    f"Cannot {action} run {run_id}: it was taken back from worker {worker_id!r} "
                    f"(it went silent for too long) and now belongs to {row['worker_id']!r}."
                )
            c.execute(f"UPDATE runs SET {sets} WHERE id=?", (*params, run_id))
            if results is not None:
                self._write_results(c, run_id, results)

    # Workers pass their ``worker_id`` to every call below. A worker that went silent, had its
    # run handed to another worker, and then wakes up is refused instead of overwriting the
    # other worker's result.
    def heartbeat(self, run_id: int, worker_id: str | None = None) -> None:
        """Tell the project a running analysis is still alive."""
        self._transition(run_id, ("running",), "send a heartbeat for", "heartbeat_at=?", [_now()],
                         worker_id)

    def set_progress(self, run_id: int, fraction: float, worker_id: str | None = None,
                     stage: str | None = None) -> None:
        """Record how far a running analysis has got (0 to 1) and, if given, the stage it is in; also
        counts as a heartbeat."""
        if not 0.0 <= fraction <= 1.0:
            raise ProjectError("Progress must be a fraction between 0 and 1.")
        if stage is None:
            self._transition(run_id, ("running",), "set progress of", "progress=?, heartbeat_at=?",
                             [fraction, _now()], worker_id)
        else:
            self._transition(run_id, ("running",), "set progress of", "progress=?, stage=?, heartbeat_at=?",
                             [fraction, stage, _now()], worker_id)

    def finish_run(
        self, run_id: int, tracks_relpath: str, worker_id: str | None = None,
        results: Iterable[dict[str, Any]] | None = None,
    ) -> None:
        """Mark a running analysis as done and note where its track file is.

        Give ``results`` to store the measures in the same step, so that a crash can never
        leave a run marked done with no results."""
        now = _now()
        self._transition(
            run_id, ("running",), "finish",
            "status='done', progress=1.0, tracks_relpath=?, finished_at=?, heartbeat_at=?",
            [tracks_relpath, now, now], worker_id, results,
        )

    def fail_run(self, run_id: int, error_text: str, worker_id: str | None = None) -> None:
        """Mark a running analysis as failed, keeping the explanation."""
        self._transition(
            run_id, ("running",), "mark as failed",
            "status='failed', error=?, finished_at=?", [error_text, _now()], worker_id,
        )

    def release_run(self, run_id: int, worker_id: str | None = None) -> None:
        """Put a running analysis back in the queue (its worker was asked to stop: a pause)."""
        self._transition(
            run_id, ("running",), "put back in the queue",
            "status='queued', worker_id=NULL, progress=0, stage=NULL, started_at=NULL", [], worker_id,
        )

    def cancel_run(self, run_id: int) -> None:
        """Cancel a queued or running analysis."""
        self._transition(
            run_id, ("queued", "running"), "cancel",
            "status='cancelled', finished_at=?", [_now()],
        )

    def requeue_stale(self, timeout_s: float, max_taken_back: int = MAX_TAKEN_BACK) -> int:
        """Put runs whose worker went silent for ``timeout_s`` seconds back in the queue. A run that
        was already taken back ``max_taken_back`` times is failed instead, so a video that makes every
        worker stall cannot be restarted for ever. Returns how many were put back."""
        cutoff = (datetime.now(UTC) - timedelta(seconds=timeout_s)).strftime(_TIME_FORMAT)
        stale = "status='running' AND (heartbeat_at IS NULL OR heartbeat_at < ?)"
        with self._tx() as c:
            c.execute(f"UPDATE runs SET status='failed', error=?, finished_at=? WHERE {stale} AND attempts >= ?",
                      (GAVE_UP.format(n=max_taken_back + 1), _now(), cutoff, max_taken_back))
            cur = c.execute(
                "UPDATE runs SET status='queued', worker_id=NULL, progress=0, stage=NULL, attempts=attempts+1"
                f" WHERE {stale}", (cutoff,))
        return cur.rowcount

    def requeue_failed(self) -> int:
        """Put every failed run back in the queue to try again."""
        with self._tx() as c:
            cur = c.execute(
                "UPDATE runs SET status='queued', worker_id=NULL, progress=0, error=NULL,"
                " finished_at=NULL, attempts=0, stage=NULL WHERE status='failed'"
            )
        return cur.rowcount

    # ------------------------------------------------------------------ results

    def save_results(self, run_id: int, rows: Iterable[dict[str, Any]]) -> None:
        """Store the measures of a run, replacing any saved before for that run."""
        self.get_run(run_id)
        with self._tx() as c:
            self._write_results(c, run_id, rows)

    @staticmethod
    def _write_results(c: Any, run_id: int, rows: Iterable[dict[str, Any]]) -> None:
        c.execute("DELETE FROM results WHERE run_id=?", (run_id,))
        c.executemany(
            "INSERT INTO results (run_id, assay, measure, individual, value, unit,"
            " definition) VALUES (?,?,?,?,?,?,?)",
            [
                (run_id, r["assay"], r["measure"], r["individual"], r.get("value"),
                 r.get("unit", ""), r.get("definition", ""))
                for r in rows
            ],
        )

    def get_results(
        self, run_id: int | None = None, video_id: int | None = None
    ) -> list[ResultRow]:
        """Saved measures, optionally limited to one run or one video."""
        clauses, params = [], []
        if run_id is not None:
            clauses.append("r.run_id=?")
            params.append(run_id)
        if video_id is not None:
            clauses.append("u.video_id=?")
            params.append(video_id)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._conn.execute(
            "SELECT r.* FROM results r JOIN runs u ON u.id = r.run_id"
            f"{where} ORDER BY r.run_id, r.id",
            params,
        ).fetchall()
        return [
            ResultRow(
                run_id=r["run_id"], assay=r["assay"], measure=r["measure"],
                individual=r["individual"], value=r["value"], unit=r["unit"],
                definition=r["definition"], stale=bool(r["stale"]),
            )
            for r in rows
        ]

    def mark_results_stale(self, run_id: int) -> None:
        """Flag a run's results as out of date (a setting changed since they were made)."""
        with self._tx() as c:
            c.execute("UPDATE results SET stale=1 WHERE run_id=?", (run_id,))


def new_worker_id() -> str:
    """A unique label for a worker process, handy for ``claim_next_run``."""
    return f"{os.getpid()}-{uuid.uuid4().hex[:8]}"
