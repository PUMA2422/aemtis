"""The live-traffic history: every reading, kept so recent hours can be used.

The estimator does not trust a single snapshot.  It looks at the last
``window_h`` hours (3 by default) at the same probe to learn:

* what congestion is *normal* there right now (so a slow reading can be
  told apart from an incident);
* how demand compares with the time-of-day prior (a calibration scale);
* how much demand varies from one snapshot to the next (platooning);
* how fast traffic moves when it is free (the drivers' speed distribution);
* where demand is heading (a short-term trend).

History accumulates whenever a live run is going, or when
``scripts/collect_live_traffic.py --loop`` is left running, so the first
run of a day starts better informed.

The store also counts API requests per provider per day, so the feed can
respect each provider's free quota.
"""

from __future__ import annotations

import sqlite3
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

from controller.observation import IST
from live.providers import SegmentReading

SCHEMA = """
CREATE TABLE IF NOT EXISTS readings (
    ts REAL NOT NULL,
    probe_id TEXT NOT NULL,
    provider TEXT NOT NULL,
    current_kmh REAL,
    free_flow_kmh REAL,
    ratio REAL,
    confidence REAL,
    closure INTEGER,
    direction_ok INTEGER
);
CREATE INDEX IF NOT EXISTS readings_probe_ts ON readings (probe_id, ts);
CREATE TABLE IF NOT EXISTS estimates (
    ts REAL NOT NULL,
    probe_id TEXT NOT NULL,
    rate_veh_h REAL,
    prior_veh_h REAL,
    live_weight REAL,
    ratio REAL,
    label TEXT
);
CREATE INDEX IF NOT EXISTS estimates_probe_ts ON estimates (probe_id, ts);
CREATE TABLE IF NOT EXISTS usage (
    day TEXT NOT NULL,
    provider TEXT NOT NULL,
    requests INTEGER NOT NULL,
    PRIMARY KEY (day, provider)
);
CREATE TABLE IF NOT EXISTS probe_offsets (
    provider TEXT NOT NULL,
    probe_id TEXT NOT NULL,
    offset_m REAL NOT NULL,
    state TEXT NOT NULL,
    PRIMARY KEY (provider, probe_id)
);
CREATE TABLE IF NOT EXISTS anomalies (
    ts REAL NOT NULL,
    probe_id TEXT NOT NULL,
    kind TEXT,
    state TEXT,
    reason TEXT
);
"""


@dataclass(frozen=True)
class PastReading:
    ts: float
    provider: str
    current_kmh: float
    free_flow_kmh: float
    ratio: float
    confidence: float
    closure: bool


@dataclass(frozen=True)
class PastEstimate:
    ts: float
    rate_veh_h: float
    prior_veh_h: float
    live_weight: float
    ratio: float


class TrafficHistory:
    """SQLite-backed, thread-safe, and tolerant of a missing or locked file."""

    def __init__(self, path: Path | None, *, keep_days: float = 14.0):
        self.path = path
        self.keep_days = keep_days
        self._lock = threading.Lock()
        self._memory = path is None
        target = ":memory:" if path is None else str(path)
        if path is not None:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(target, check_same_thread=False, timeout=5.0)
        self._db.executescript(SCHEMA)
        self._db.commit()

    def close(self) -> None:
        with self._lock:
            try:
                self._db.close()
            except sqlite3.Error:
                pass

    # -- writing -----------------------------------------------------------

    def record_readings(self, readings: Iterable[SegmentReading]) -> None:
        rows = [
            (
                r.fetched_at,
                r.probe_id,
                r.provider,
                r.current_speed_kmh,
                r.free_flow_speed_kmh,
                r.ratio,
                r.effective_confidence,
                int(r.closure),
                None if r.direction_ok is None else int(r.direction_ok),
            )
            for r in readings
        ]
        if rows:
            self._execute_many("INSERT INTO readings VALUES (?,?,?,?,?,?,?,?,?)", rows)

    def record_estimate(
        self, probe_id: str, rate: float, prior: float, weight: float, ratio: float | None, label: str,
        ts: float | None = None,
    ) -> None:
        self._execute_many(
            "INSERT INTO estimates VALUES (?,?,?,?,?,?,?)",
            [(ts or time.time(), probe_id, rate, prior, weight, ratio, label)],
        )

    def record_anomaly(self, probe_id: str, kind: str, state: str, reason: str) -> None:
        self._execute_many(
            "INSERT INTO anomalies VALUES (?,?,?,?,?)", [(time.time(), probe_id, kind, state, reason)]
        )

    def add_usage(self, provider: str, requests: int) -> None:
        day = datetime.now(IST).strftime("%Y-%m-%d")
        self._execute_many(
            "INSERT INTO usage VALUES (?,?,?) ON CONFLICT(day, provider) "
            "DO UPDATE SET requests = requests + excluded.requests",
            [(day, provider, int(requests))],
        )

    def offsets(self, provider: str) -> dict[str, tuple[float, str]]:
        """probe -> (offset_m, state) learnt for a provider."""
        rows = self._query("SELECT probe_id, offset_m, state FROM probe_offsets WHERE provider=?", (provider,))
        return {r[0]: (float(r[1]), str(r[2])) for r in rows}

    def set_offset(self, provider: str, probe_id: str, offset_m: float, state: str) -> None:
        self._execute_many(
            "INSERT INTO probe_offsets VALUES (?,?,?,?) ON CONFLICT(provider, probe_id) "
            "DO UPDATE SET offset_m=excluded.offset_m, state=excluded.state",
            [(provider, probe_id, float(offset_m), state)],
        )

    def prune(self) -> None:
        cutoff = time.time() - self.keep_days * 86400
        for table in ("readings", "estimates", "anomalies"):
            self._execute_many(f"DELETE FROM {table} WHERE ts < ?", [(cutoff,)])  # noqa: S608

    def _execute_many(self, sql: str, rows: list[tuple]) -> None:
        with self._lock:
            try:
                self._db.executemany(sql, rows)
                self._db.commit()
            except sqlite3.Error:
                pass  # history is an aid, never a reason to stop a run

    # -- reading -----------------------------------------------------------

    def usage_today(self, provider: str) -> int:
        day = datetime.now(IST).strftime("%Y-%m-%d")
        rows = self._query("SELECT requests FROM usage WHERE day=? AND provider=?", (day, provider))
        return int(rows[0][0]) if rows else 0

    def readings(self, probe_id: str, *, hours: float, now: float | None = None) -> list[PastReading]:
        now = now or time.time()
        rows = self._query(
            "SELECT ts, provider, current_kmh, free_flow_kmh, ratio, confidence, closure "
            "FROM readings WHERE probe_id=? AND ts>=? AND ts<=? ORDER BY ts",
            (probe_id, now - hours * 3600, now),
        )
        return [PastReading(r[0], r[1], r[2] or 0.0, r[3] or 0.0, r[4] or 0.0, r[5] or 0.0, bool(r[6])) for r in rows]

    def estimates(self, probe_id: str, *, hours: float, now: float | None = None) -> list[PastEstimate]:
        now = now or time.time()
        rows = self._query(
            "SELECT ts, rate_veh_h, prior_veh_h, live_weight, ratio FROM estimates "
            "WHERE probe_id=? AND ts>=? AND ts<=? ORDER BY ts",
            (probe_id, now - hours * 3600, now),
        )
        return [PastEstimate(r[0], r[1] or 0.0, r[2] or 0.0, r[3] or 0.0, r[4] if r[4] is not None else 1.0) for r in rows]

    def summary(self) -> dict[str, int]:
        rows = self._query("SELECT COUNT(*), COUNT(DISTINCT probe_id), MIN(ts), MAX(ts) FROM readings", ())
        count, probes, first, last = rows[0] if rows else (0, 0, None, None)
        return {
            "readings": int(count or 0),
            "probes": int(probes or 0),
            "hours_covered": round(((last or 0) - (first or 0)) / 3600.0, 1) if first else 0,
        }

    def _query(self, sql: str, params: tuple) -> list[tuple]:
        with self._lock:
            try:
                return list(self._db.execute(sql, params))
            except sqlite3.Error:
                return []
