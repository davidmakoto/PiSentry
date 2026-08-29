"""SQLite index of recorded segments, detected events and sent alerts.

The index is the single source of truth the web UI queries. Video files live on
disk; this database records where they are and what happened while they were
being written.

Concurrency: the app writes from a couple of background threads and reads from
the web server's thread pool. SQLite in WAL mode handles that provided writes
are serialised, which :class:`Index` does with an internal lock and a
per-thread connection.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

EventType = Literal["motion", "human"]

SCHEMA_VERSION = 1

_SCHEMA = """
CREATE TABLE IF NOT EXISTS schema_info (
    version INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS segments (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    camera_id    TEXT    NOT NULL,
    path         TEXT    NOT NULL UNIQUE,
    started_at   REAL    NOT NULL,
    ended_at     REAL,
    duration     REAL,
    size_bytes   INTEGER NOT NULL DEFAULT 0,
    width        INTEGER,
    height       INTEGER,
    complete     INTEGER NOT NULL DEFAULT 0,
    deleted_at   REAL
);
CREATE INDEX IF NOT EXISTS idx_segments_started ON segments(started_at DESC);
CREATE INDEX IF NOT EXISTS idx_segments_live    ON segments(deleted_at, started_at DESC);

CREATE TABLE IF NOT EXISTS events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    camera_id   TEXT    NOT NULL,
    type        TEXT    NOT NULL,
    started_at  REAL    NOT NULL,
    ended_at    REAL,
    score       REAL,
    label       TEXT,
    thumbnail   TEXT,
    segment_id  INTEGER REFERENCES segments(id) ON DELETE SET NULL,
    meta        TEXT    NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_events_started ON events(started_at DESC);
CREATE INDEX IF NOT EXISTS idx_events_type    ON events(type, started_at DESC);

CREATE TABLE IF NOT EXISTS alerts (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id   INTEGER REFERENCES events(id) ON DELETE CASCADE,
    channel    TEXT    NOT NULL,
    status     TEXT    NOT NULL,
    detail     TEXT,
    created_at REAL    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_alerts_created ON alerts(created_at DESC);
"""


@dataclass(slots=True)
class Segment:
    """One recorded video file."""

    id: int
    camera_id: str
    path: Path
    started_at: float
    ended_at: float | None = None
    duration: float | None = None
    size_bytes: int = 0
    width: int | None = None
    height: int | None = None
    complete: bool = False
    deleted_at: float | None = None

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> "Segment":
        return cls(
            id=row["id"],
            camera_id=row["camera_id"],
            path=Path(row["path"]),
            started_at=row["started_at"],
            ended_at=row["ended_at"],
            duration=row["duration"],
            size_bytes=row["size_bytes"],
            width=row["width"],
            height=row["height"],
            complete=bool(row["complete"]),
            deleted_at=row["deleted_at"],
        )


@dataclass(slots=True)
class Event:
    """A motion or human-detection event, marked against the timeline."""

    id: int
    camera_id: str
    type: str
    started_at: float
    ended_at: float | None = None
    score: float | None = None
    label: str | None = None
    thumbnail: Path | None = None
    segment_id: int | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> "Event":
        return cls(
            id=row["id"],
            camera_id=row["camera_id"],
            type=row["type"],
            started_at=row["started_at"],
            ended_at=row["ended_at"],
            score=row["score"],
            label=row["label"],
            thumbnail=Path(row["thumbnail"]) if row["thumbnail"] else None,
            segment_id=row["segment_id"],
            meta=json.loads(row["meta"] or "{}"),
        )


class Index:
    """Thread-safe accessor for the SQLite index."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._local = threading.local()
        self._closed = False
        with self._connect() as conn:
            conn.executescript(_SCHEMA)
            row = conn.execute("SELECT version FROM schema_info").fetchone()
            if row is None:
                conn.execute("INSERT INTO schema_info (version) VALUES (?)", (SCHEMA_VERSION,))

    # -- connection handling ---------------------------------------------
    def _connect(self) -> sqlite3.Connection:
        conn: sqlite3.Connection | None = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(self.path, timeout=10.0, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA foreign_keys=ON")
            conn.execute("PRAGMA busy_timeout=10000")
            self._local.conn = conn
        return conn

    def close(self) -> None:
        conn: sqlite3.Connection | None = getattr(self._local, "conn", None)
        if conn is not None:
            conn.close()
            self._local.conn = None
        self._closed = True

    def _write(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        with self._lock:
            conn = self._connect()
            with conn:
                return conn.execute(sql, params)

    def _query(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        return self._connect().execute(sql, params).fetchall()

    # -- segments ---------------------------------------------------------
    def open_segment(
        self,
        camera_id: str,
        path: str | Path,
        started_at: float | None = None,
        *,
        width: int | None = None,
        height: int | None = None,
    ) -> int:
        """Record that a segment file has started being written."""
        cursor = self._write(
            "INSERT INTO segments (camera_id, path, started_at, width, height) "
            "VALUES (?, ?, ?, ?, ?)",
            (camera_id, str(path), started_at or time.time(), width, height),
        )
        return int(cursor.lastrowid or 0)

    def close_segment(
        self,
        segment_id: int,
        *,
        ended_at: float | None = None,
        size_bytes: int | None = None,
    ) -> None:
        """Mark a segment finished and durable, filling in duration and size."""
        ended = ended_at or time.time()
        self._write(
            "UPDATE segments SET ended_at = ?, duration = ? - started_at, "
            "size_bytes = COALESCE(?, size_bytes), complete = 1 WHERE id = ?",
            (ended, ended, size_bytes, segment_id),
        )

    def get_segment(self, segment_id: int) -> Segment | None:
        rows = self._query("SELECT * FROM segments WHERE id = ?", (segment_id,))
        return Segment.from_row(rows[0]) if rows else None

    def list_segments(
        self,
        *,
        since: float | None = None,
        until: float | None = None,
        limit: int = 200,
        offset: int = 0,
        include_incomplete: bool = False,
    ) -> list[Segment]:
        clauses = ["deleted_at IS NULL"]
        params: list[Any] = []
        if not include_incomplete:
            clauses.append("complete = 1")
        if since is not None:
            clauses.append("started_at >= ?")
            params.append(since)
        if until is not None:
            clauses.append("started_at < ?")
            params.append(until)
        sql = (
            f"SELECT * FROM segments WHERE {' AND '.join(clauses)} "
            "ORDER BY started_at DESC LIMIT ? OFFSET ?"
        )
        params.extend([limit, offset])
        return [Segment.from_row(r) for r in self._query(sql, tuple(params))]

    def segment_covering(self, timestamp: float) -> Segment | None:
        """Find the segment whose recorded span contains ``timestamp``."""
        rows = self._query(
            "SELECT * FROM segments WHERE deleted_at IS NULL AND started_at <= ? "
            "AND (ended_at IS NULL OR ended_at >= ?) ORDER BY started_at DESC LIMIT 1",
            (timestamp, timestamp),
        )
        return Segment.from_row(rows[0]) if rows else None

    def oldest_segments(self, limit: int = 50) -> list[Segment]:
        """Deletion candidates for the retention janitor, oldest first."""
        rows = self._query(
            "SELECT * FROM segments WHERE deleted_at IS NULL AND complete = 1 "
            "ORDER BY started_at ASC LIMIT ?",
            (limit,),
        )
        return [Segment.from_row(r) for r in rows]

    def mark_segment_deleted(self, segment_id: int) -> None:
        self._write(
            "UPDATE segments SET deleted_at = ? WHERE id = ?", (time.time(), segment_id)
        )

    def purge_deleted_segments(self, older_than: float) -> int:
        """Drop tombstone rows for files deleted before ``older_than``."""
        cursor = self._write(
            "DELETE FROM segments WHERE deleted_at IS NOT NULL AND deleted_at < ?",
            (older_than,),
        )
        return cursor.rowcount

    def total_recorded_bytes(self) -> int:
        rows = self._query(
            "SELECT COALESCE(SUM(size_bytes), 0) AS total FROM segments WHERE deleted_at IS NULL"
        )
        return int(rows[0]["total"])

    def segment_days(self, limit: int = 60) -> list[tuple[str, int, int]]:
        """``(YYYY-MM-DD, segment_count, total_bytes)`` newest first, for the UI."""
        rows = self._query(
            "SELECT date(started_at, 'unixepoch', 'localtime') AS day, COUNT(*) AS n, "
            "COALESCE(SUM(size_bytes), 0) AS total FROM segments "
            "WHERE deleted_at IS NULL GROUP BY day ORDER BY day DESC LIMIT ?",
            (limit,),
        )
        return [(r["day"], r["n"], r["total"]) for r in rows]

    # -- events -----------------------------------------------------------
    def open_event(
        self,
        camera_id: str,
        type: str,
        started_at: float | None = None,
        *,
        score: float | None = None,
        label: str | None = None,
        thumbnail: str | Path | None = None,
        segment_id: int | None = None,
        meta: dict[str, Any] | None = None,
    ) -> int:
        cursor = self._write(
            "INSERT INTO events (camera_id, type, started_at, score, label, thumbnail, "
            "segment_id, meta) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                camera_id,
                type,
                started_at or time.time(),
                score,
                label,
                str(thumbnail) if thumbnail else None,
                segment_id,
                json.dumps(meta or {}),
            ),
        )
        return int(cursor.lastrowid or 0)

    def update_event(
        self,
        event_id: int,
        *,
        ended_at: float | None = None,
        score: float | None = None,
        label: str | None = None,
        type: str | None = None,
        thumbnail: str | Path | None = None,
        meta: dict[str, Any] | None = None,
    ) -> None:
        """Patch an open event. Only non-``None`` fields are written."""
        sets: list[str] = []
        params: list[Any] = []
        for column, value in (
            ("ended_at", ended_at),
            ("score", score),
            ("label", label),
            ("type", type),
        ):
            if value is not None:
                sets.append(f"{column} = ?")
                params.append(value)
        if thumbnail is not None:
            sets.append("thumbnail = ?")
            params.append(str(thumbnail))
        if meta is not None:
            sets.append("meta = ?")
            params.append(json.dumps(meta))
        if not sets:
            return
        params.append(event_id)
        self._write(f"UPDATE events SET {', '.join(sets)} WHERE id = ?", tuple(params))

    def get_event(self, event_id: int) -> Event | None:
        rows = self._query("SELECT * FROM events WHERE id = ?", (event_id,))
        return Event.from_row(rows[0]) if rows else None

    def list_events(
        self,
        *,
        since: float | None = None,
        until: float | None = None,
        types: list[str] | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[Event]:
        clauses: list[str] = []
        params: list[Any] = []
        if since is not None:
            clauses.append("started_at >= ?")
            params.append(since)
        if until is not None:
            clauses.append("started_at < ?")
            params.append(until)
        if types:
            clauses.append(f"type IN ({','.join('?' * len(types))})")
            params.extend(types)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.extend([limit, offset])
        rows = self._query(
            f"SELECT * FROM events {where} ORDER BY started_at DESC LIMIT ? OFFSET ?",
            tuple(params),
        )
        return [Event.from_row(r) for r in rows]

    def events_for_segment(self, segment_id: int) -> list[Event]:
        rows = self._query(
            "SELECT * FROM events WHERE segment_id = ? ORDER BY started_at ASC", (segment_id,)
        )
        return [Event.from_row(r) for r in rows]

    def delete_events_before(self, cutoff: float) -> list[Event]:
        """Remove events older than ``cutoff``, returning them so the caller can
        clean up their thumbnail files."""
        rows = self._query("SELECT * FROM events WHERE started_at < ?", (cutoff,))
        events = [Event.from_row(r) for r in rows]
        if events:
            self._write("DELETE FROM events WHERE started_at < ?", (cutoff,))
        return events

    # -- alerts -----------------------------------------------------------
    def record_alert(
        self, event_id: int | None, channel: str, status: str, detail: str | None = None
    ) -> int:
        cursor = self._write(
            "INSERT INTO alerts (event_id, channel, status, detail, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (event_id, channel, status, detail, time.time()),
        )
        return int(cursor.lastrowid or 0)

    def last_alert_time(self, channel: str) -> float | None:
        rows = self._query(
            "SELECT created_at FROM alerts WHERE channel = ? AND status = 'sent' "
            "ORDER BY created_at DESC LIMIT 1",
            (channel,),
        )
        return rows[0]["created_at"] if rows else None

    def list_alerts(self, limit: int = 50) -> list[dict[str, Any]]:
        rows = self._query(
            "SELECT * FROM alerts ORDER BY created_at DESC LIMIT ?", (limit,)
        )
        return [dict(r) for r in rows]

    # -- misc -------------------------------------------------------------
    def stats(self) -> dict[str, Any]:
        rows = self._query(
            "SELECT (SELECT COUNT(*) FROM segments WHERE deleted_at IS NULL) AS segments, "
            "(SELECT COUNT(*) FROM events) AS events, "
            "(SELECT COALESCE(SUM(size_bytes),0) FROM segments WHERE deleted_at IS NULL) AS bytes,"
            "(SELECT MIN(started_at) FROM segments WHERE deleted_at IS NULL) AS oldest"
        )
        return dict(rows[0])

    def iter_all_segments(self) -> Iterator[Segment]:
        for row in self._query("SELECT * FROM segments WHERE deleted_at IS NULL"):
            yield Segment.from_row(row)
