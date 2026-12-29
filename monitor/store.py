"""SQLite store for detected events and monitor state.

Events are written when they open and updated as they grow and close, so the
dashboard and the agent always read the same, current list. Counting and
time filtering happen here in SQL — never through RAG.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .events import Event, severity, summarize

TS_FMT = "%Y-%m-%d %H:%M:%S"

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    start_ts    TEXT NOT NULL,
    end_ts      TEXT NOT NULL,
    status      TEXT NOT NULL,          -- ongoing | closed
    duration_s  REAL NOT NULL,
    n_channels  INTEGER NOT NULL,
    channels    TEXT NOT NULL,          -- JSON list
    subsystems  TEXT NOT NULL,          -- JSON list
    peak_score  REAL NOT NULL,
    severity    TEXT NOT NULL,
    summary     TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS events_start ON events(start_ts);
CREATE TABLE IF NOT EXISTS segments (
    event_id    INTEGER NOT NULL REFERENCES events(id) ON DELETE CASCADE,
    channel     TEXT NOT NULL,
    subsystem   TEXT,
    start_ts    TEXT NOT NULL,
    end_ts      TEXT NOT NULL,
    peak_score  REAL NOT NULL,
    PRIMARY KEY (event_id, channel, start_ts)
);
CREATE INDEX IF NOT EXISTS segments_channel ON segments(channel, start_ts);
CREATE TABLE IF NOT EXISTS coverage (     -- mission-time periods the monitor watched
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    start_ts    TEXT NOT NULL,
    end_ts      TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS telemetry (    -- target channels, one row per 5-minute bucket
    ts          TEXT PRIMARY KEY,
    mean        BLOB NOT NULL,          -- float32 per target channel
    min         BLOB NOT NULL,
    max         BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS digests (     -- one report per mission day, made at mission midnight
    day         TEXT PRIMARY KEY,       -- YYYY-MM-DD
    text        TEXT NOT NULL,
    n_events    INTEGER NOT NULL,
    high        INTEGER NOT NULL,
    medium      INTEGER NOT NULL,
    low         INTEGER NOT NULL,
    coverage    REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS state (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


def _fmt(ts) -> str:
    return pd.Timestamp(ts).strftime(TS_FMT)


class EventStore:
    def __init__(self, path: Path, subsystem_of: Optional[Dict[str, str]] = None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.subsystem_of = subsystem_of or {}
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(self.path), check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA foreign_keys = ON")
        self._db.execute("PRAGMA journal_mode = WAL")
        self._db.executescript(SCHEMA)
        self._db.commit()

    def close(self) -> None:
        with self._lock:
            self._db.close()

    # -- writes -----------------------------------------------------------

    def _subsystems(self, channels: List[str]) -> List[str]:
        subs = {self.subsystem_of.get(c) for c in channels} - {None}
        return sorted(subs, key=lambda s: (len(s), s))

    def save(self, ev: Event) -> int:
        """Insert or update one event and its segments; sets ``ev.id``."""
        channels = ev.channels
        subsystems = self._subsystems(channels)
        duration = ev.duration_s
        status = "closed" if ev.closed else "ongoing"
        row = (
            _fmt(ev.start_ts), _fmt(ev.end_ts), status, duration, len(channels),
            json.dumps(channels), json.dumps(subsystems), ev.peak,
            severity(ev.peak, len(channels), duration),
            summarize(ev.start_ts, duration, channels, subsystems, ongoing=not ev.closed),
        )
        with self._lock, self._db:
            if ev.id is None:
                cur = self._db.execute(
                    "INSERT INTO events (start_ts, end_ts, status, duration_s, n_channels, channels,"
                    " subsystems, peak_score, severity, summary) VALUES (?,?,?,?,?,?,?,?,?,?)", row)
                ev.id = int(cur.lastrowid)
            else:
                self._db.execute(
                    "UPDATE events SET start_ts=?, end_ts=?, status=?, duration_s=?, n_channels=?,"
                    " channels=?, subsystems=?, peak_score=?, severity=?, summary=? WHERE id=?",
                    row + (ev.id,))
            self._db.execute("DELETE FROM segments WHERE event_id=?", (ev.id,))
            self._db.executemany(
                "INSERT OR REPLACE INTO segments VALUES (?,?,?,?,?,?)",
                [(ev.id, s.channel, self.subsystem_of.get(s.channel), _fmt(s.start_ts),
                  _fmt(s.end_ts), s.peak) for s in ev.segments.values()])
        return ev.id

    def close_ongoing(self) -> int:
        """Mark events left ongoing by a stop or crash as closed."""
        with self._lock, self._db:
            cur = self._db.execute("UPDATE events SET status='closed' WHERE status='ongoing'")
            return cur.rowcount

    def delete_from(self, ts) -> int:
        """Remove events (and stored telemetry) at or after ``ts`` (replay jumped backwards)."""
        with self._lock, self._db:
            cur = self._db.execute("DELETE FROM events WHERE start_ts >= ?", (_fmt(ts),))
            self._db.execute("DELETE FROM telemetry WHERE ts >= ?", (_fmt(ts),))
            # A digest covering the new position is now incomplete.
            self._db.execute("DELETE FROM digests WHERE day >= ?", (pd.Timestamp(ts).strftime("%Y-%m-%d"),))
            return cur.rowcount

    def save_telemetry(self, ts_list, mean: np.ndarray, mn: np.ndarray, mx: np.ndarray) -> None:
        """Store downsampled buckets: arrays shaped (n_buckets, n_channels)."""
        rows = [
            (_fmt(t), mean[i].astype(np.float32).tobytes(), mn[i].astype(np.float32).tobytes(),
             mx[i].astype(np.float32).tobytes())
            for i, t in enumerate(ts_list)
        ]
        with self._lock, self._db:
            self._db.executemany("INSERT OR REPLACE INTO telemetry VALUES (?,?,?,?)", rows)

    def telemetry(self, start, end):
        """Buckets in [start, end): (timestamps, mean, min, max), arrays (n, n_channels)."""
        with self._lock:
            rows = self._db.execute(
                "SELECT ts, mean, min, max FROM telemetry WHERE ts >= ? AND ts < ? ORDER BY ts",
                (_fmt(start), _fmt(end))).fetchall()
        if not rows:
            empty = np.empty((0, 0), dtype=np.float32)
            return [], empty, empty, empty
        ts = [r["ts"] for r in rows]
        stack = lambda key: np.stack([np.frombuffer(r[key], dtype=np.float32) for r in rows])  # noqa: E731
        return ts, stack("mean"), stack("min"), stack("max")

    def clear(self) -> None:
        with self._lock, self._db:
            self._db.execute("DELETE FROM segments")
            self._db.execute("DELETE FROM events")
            self._db.execute("DELETE FROM coverage")
            self._db.execute("DELETE FROM telemetry")
            self._db.execute("DELETE FROM digests")
            self._db.execute("DELETE FROM state")

    def start_coverage(self, ts) -> int:
        """Begin a watched period at ``ts``; trims any later coverage first."""
        t = _fmt(ts)
        with self._lock, self._db:
            self._db.execute("DELETE FROM coverage WHERE start_ts >= ?", (t,))
            self._db.execute("UPDATE coverage SET end_ts = ? WHERE end_ts > ?", (t, t))
            cur = self._db.execute("INSERT INTO coverage (start_ts, end_ts) VALUES (?, ?)", (t, t))
            return int(cur.lastrowid)

    def extend_coverage(self, coverage_id: int, ts) -> None:
        with self._lock, self._db:
            self._db.execute("UPDATE coverage SET end_ts = ? WHERE id = ?", (_fmt(ts), coverage_id))

    def coverage(self, start=None, end=None) -> List[dict]:
        """Watched periods overlapping [start, end)."""
        clauses, args = [], []
        if start is not None:
            clauses.append("end_ts > ?")
            args.append(_fmt(start))
        if end is not None:
            clauses.append("start_ts < ?")
            args.append(_fmt(end))
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        with self._lock:
            rows = self._db.execute(
                f"SELECT start_ts, end_ts FROM coverage {where} ORDER BY start_ts", args).fetchall()
        return [dict(r) for r in rows if r["end_ts"] > r["start_ts"]]

    def save_digest(self, d: dict) -> None:
        with self._lock, self._db:
            self._db.execute(
                "INSERT OR REPLACE INTO digests (day, text, n_events, high, medium, low, coverage)"
                " VALUES (:day, :text, :n_events, :high, :medium, :low, :coverage)", d)

    def digests(self, limit: int = 30) -> List[dict]:
        """Newest mission day first."""
        with self._lock:
            rows = self._db.execute("SELECT * FROM digests ORDER BY day DESC LIMIT ?", (int(limit),)).fetchall()
        return [dict(r) for r in rows]

    def set_state(self, **values: Any) -> None:
        with self._lock, self._db:
            self._db.executemany(
                "INSERT INTO state (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                [(k, json.dumps(v)) for k, v in values.items()])

    def get_state(self, key: str, default=None):
        with self._lock:
            row = self._db.execute("SELECT value FROM state WHERE key=?", (key,)).fetchone()
        return json.loads(row["value"]) if row else default

    # -- reads ------------------------------------------------------------

    def query(
        self,
        start=None,
        end=None,
        channel: Optional[str] = None,
        subsystem: Optional[str] = None,
        severity_: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 100,
        newest_first: bool = True,
    ) -> List[dict]:
        """Events overlapping [start, end), optionally filtered."""
        sql, args = self._where(start, end, channel, subsystem, severity_, status)
        order = "DESC" if newest_first else "ASC"
        with self._lock:
            rows = self._db.execute(
                f"SELECT * FROM events e {sql} ORDER BY e.start_ts {order} LIMIT ?",
                args + [int(limit)]).fetchall()
        return [self._row(r) for r in rows]

    def count(self, start=None, end=None, channel=None, subsystem=None, severity_=None, status=None) -> int:
        sql, args = self._where(start, end, channel, subsystem, severity_, status)
        with self._lock:
            return int(self._db.execute(f"SELECT COUNT(*) FROM events e {sql}", args).fetchone()[0])

    def get(self, event_id: int) -> Optional[dict]:
        with self._lock:
            row = self._db.execute("SELECT * FROM events WHERE id=?", (int(event_id),)).fetchone()
            if row is None:
                return None
            segs = self._db.execute(
                "SELECT channel, subsystem, start_ts, end_ts, peak_score FROM segments"
                " WHERE event_id=? ORDER BY start_ts, channel", (int(event_id),)).fetchall()
        out = self._row(row)
        out["segments"] = [dict(s) for s in segs]
        return out

    def all_segments(self) -> List[dict]:
        """Every per-channel alarm segment with its event's id, start and status, oldest first."""
        with self._lock:
            rows = self._db.execute(
                "SELECT s.event_id, s.channel, s.start_ts, s.end_ts, e.start_ts AS event_start,"
                " e.status FROM segments s JOIN events e ON e.id = s.event_id"
                " ORDER BY s.start_ts").fetchall()
        return [dict(r) for r in rows]

    @staticmethod
    def _where(start, end, channel, subsystem, severity_, status):
        clauses, args = [], []
        if start is not None:
            clauses.append("e.end_ts > ?")
            args.append(_fmt(start))
        if end is not None:
            clauses.append("e.start_ts < ?")
            args.append(_fmt(end))
        if channel:
            clauses.append("EXISTS (SELECT 1 FROM segments s WHERE s.event_id = e.id AND s.channel = ?)")
            args.append(channel)
        if subsystem:
            clauses.append("EXISTS (SELECT 1 FROM segments s WHERE s.event_id = e.id AND s.subsystem = ?)")
            args.append(subsystem)
        if severity_:
            clauses.append("e.severity = ?")
            args.append(severity_)
        if status:
            clauses.append("e.status = ?")
            args.append(status)
        return ("WHERE " + " AND ".join(clauses)) if clauses else "", args

    @staticmethod
    def _row(r: sqlite3.Row) -> dict:
        d = dict(r)
        d["channels"] = json.loads(d["channels"])
        d["subsystems"] = json.loads(d["subsystems"])
        return d
