"""Run logging: JSON lines, a summary CSV and an optional SQLite index.

Three artefacts are produced for every run, under ``data/runs/<run_id>/``:

``run.jsonl``
    One JSON object per decision and per event.  This is the primary
    research artefact: it lets a decision be re-read later and compared
    against the observation it was made from.

``decisions.csv``
    A flat table of decisions, one row each, for spreadsheet analysis.

``summary.json``
    Aggregate metrics for the run: throughput, mean delay, per-junction
    queue statistics, and the fixed-versus-adaptive comparison fields.

Nothing here needs a database server.  SQLite is used only as an optional
index over runs, and its absence (or a locked file) is not an error.
"""

from __future__ import annotations

import csv
import json
import logging
import sqlite3
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from controller.observation import IST

LOGGER = logging.getLogger(__name__)

DECISION_FIELDS = [
    "run_id",
    "junction_id",
    "sim_time",
    "wall_time",
    "movement",
    "phase",
    "green_s",
    "score",
    "source",
    "emergency",
    "incident",
    "influenced_by",
    # The report's Table 3.5 (anticlockwise cycle policy).
    "event",
    "previous_direction",
    "direction",
    "current_queue",
    "priority_queue",
    "downstream_occupancy",
    "downstream_level",
    "queue_threshold",
    "margin",
    "mode_before",
    "mode_after",
    "reason",
]

#: The per-run SQLite archive (report sections 3.10 and 4.4): periodic
#: traffic snapshots of every approach, and every decision with the fields
#: of Table 3.5.
RUN_DB_SCHEMA = """
CREATE TABLE IF NOT EXISTS snapshots (
    sim_time REAL NOT NULL,
    junction_id TEXT NOT NULL,
    approach TEXT NOT NULL,
    vehicles INTEGER,
    queue INTEGER,
    mean_speed REAL,
    max_wait_s REAL,
    signal TEXT,
    source TEXT,
    neighbour_queue INTEGER
);
CREATE INDEX IF NOT EXISTS snapshots_time ON snapshots (sim_time);
CREATE TABLE IF NOT EXISTS decisions (
    sim_time REAL NOT NULL,
    junction_id TEXT NOT NULL,
    event TEXT,
    previous_direction TEXT,
    direction TEXT,
    current_queue INTEGER,
    priority_queue INTEGER,
    downstream_occupancy INTEGER,
    downstream_level TEXT,
    queue_threshold INTEGER,
    margin INTEGER,
    mode_before TEXT,
    mode_after TEXT,
    green_s REAL,
    source TEXT,
    reason TEXT
);
CREATE TABLE IF NOT EXISTS events (
    sim_time REAL,
    kind TEXT,
    junction_id TEXT,
    detail TEXT
);
"""


@dataclass
class RunSummary:
    """Aggregates accumulated while a run is in progress."""

    run_id: str
    scenario_id: str = ""
    mode: str = ""
    started_at: str = ""
    finished_at: str = ""
    simulated_duration_s: float = 0.0
    decisions: int = 0
    phase_changes: int = 0
    emergency_events: int = 0
    incident_events: int = 0
    safety_interlocks: int = 0
    #: Per junction: queue and vehicle-count sums, from which the averages
    #: in the summary are derived.  Throughput is reported run-wide
    #: (``inserted``/``arrived``) rather than per junction, because a
    #: vehicle that leaves the network has no single junction to credit.
    junction_stats: dict[str, dict[str, float]] = field(
        default_factory=dict
    )
    #: Per junction: how many decisions were influenced by a neighbour.
    coordination_influences: dict[str, int] = field(default_factory=dict)
    hardware: dict[str, Any] = field(default_factory=dict)
    #: Free-form extras the caller may attach (e.g. trip statistics).
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RunLogger:
    """Writes one run's artefacts; safe to use with no run directory."""

    def __init__(
        self,
        run_id: str,
        directory: Path,
        *,
        jsonl: bool = True,
        database: Path | None = None,
        scenario_id: str = "",
        mode: str = "",
    ):
        self.run_id = run_id
        self.directory = directory
        self.jsonl_enabled = jsonl
        self.database = database
        self.summary = RunSummary(
            run_id=run_id,
            scenario_id=scenario_id,
            mode=mode,
            started_at=datetime.now(IST).isoformat(timespec="seconds"),
        )
        self._jsonl_path = directory / "run.jsonl"
        self._csv_path = directory / "decisions.csv"
        self._summary_path = directory / "summary.json"
        self._csv_writer = None
        self._csv_handle = None
        self._run_db_path = directory / "run.db"
        self._run_db: sqlite3.Connection | None = None
        self._snapshot_writes = 0
        self._ready = False
        #: The exact dictionary written to ``summary.json``, so a caller in
        #: the same process sees the same figures as the file on disk.
        self.last_payload: dict[str, Any] | None = None

    # -- lifecycle -------------------------------------------------------

    def open(self) -> bool:
        """Create the run directory.  Failure is logged, never raised."""
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            if self.jsonl_enabled:
                # Touch the file so an empty run is still visible.
                self._jsonl_path.touch(exist_ok=True)
            if self._csv_handle is None:
                self._csv_handle = self._csv_path.open(
                    "w", newline="", encoding="utf-8"
                )
                self._csv_writer = csv.DictWriter(
                    self._csv_handle, fieldnames=DECISION_FIELDS
                )
                self._csv_writer.writeheader()
            if self._run_db is None:
                try:
                    self._run_db = sqlite3.connect(self._run_db_path, check_same_thread=False)
                    self._run_db.executescript(RUN_DB_SCHEMA)
                except sqlite3.Error as error:
                    LOGGER.warning("Could not open the run database: %s", error)
                    self._run_db = None
            self._ready = True
            return True
        except OSError as error:
            LOGGER.warning(
                "Could not create the run directory %s: %s", self.directory, error
            )
            self._ready = False
            return False

    def close(self) -> None:
        if self._run_db is not None:
            try:
                self._run_db.commit()
                self._run_db.close()
            except sqlite3.Error:
                pass
            self._run_db = None
        if self._csv_handle is not None:
            try:
                self._csv_handle.close()
            except OSError:
                pass
            self._csv_handle = None
            self._csv_writer = None

        # Only write a summary here if the caller has not already written
        # one.  Re-writing would go out with no overrides and wipe the
        # fields the caller supplied -- camera state, vehicle counts,
        # collision counts -- from both the file and ``last_payload``.
        if self._ready and self.last_payload is None:
            self.write_summary()
        self._ready = False

    # -- records ---------------------------------------------------------

    def write_record(self, record: dict[str, Any]) -> None:
        """Append any JSON-serialisable record to the JSON-lines log."""
        if not (self._ready and self.jsonl_enabled):
            return
        payload = {"run_id": self.run_id}
        payload.update(record)
        try:
            with self._jsonl_path.open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(payload, default=_json_default) + "\n"
                )
        except (OSError, TypeError) as error:
            LOGGER.debug("Could not write a JSONL record: %s", error)

    def write_decision(self, decision: Any) -> None:
        """Record one decision in both the JSONL log and the CSV table."""
        data = (
            decision.to_dict()
            if hasattr(decision, "to_dict")
            else dict(decision)
        )
        data.setdefault("run_id", self.run_id)
        data.setdefault("wall_time", datetime.now(IST).isoformat())

        self.write_record({"type": "decision", **data})
        self.summary.decisions += 1

        if data.get("influenced_by"):
            junction_id = str(data.get("junction_id", ""))
            self.summary.coordination_influences[junction_id] = (
                self.summary.coordination_influences.get(junction_id, 0) + 1
            )

        if self._run_db is not None and data.get("event"):
            try:
                self._run_db.execute(
                    "INSERT INTO decisions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        data.get("sim_time"), data.get("junction_id"), data.get("event"),
                        data.get("previous_direction"), data.get("direction"),
                        data.get("current_queue"), data.get("priority_queue"),
                        data.get("downstream_occupancy"), data.get("downstream_level"),
                        data.get("queue_threshold"), data.get("margin"),
                        data.get("mode_before"), data.get("mode_after"),
                        data.get("green_s"), str(data.get("source", "")), data.get("reason"),
                    ),
                )
            except sqlite3.Error as error:
                LOGGER.debug("Could not write a decision row: %s", error)

        if self._csv_writer is None:
            return
        row = {key: data.get(key, "") for key in DECISION_FIELDS}
        # Nested values would break the flat table; keep them readable.
        for key, value in list(row.items()):
            if isinstance(value, (dict, list, tuple)):
                row[key] = json.dumps(value, default=_json_default)
            elif isinstance(value, float):
                row[key] = round(value, 2)
        try:
            self._csv_writer.writerow(row)
        except (OSError, ValueError) as error:
            LOGGER.debug("Could not write a CSV row: %s", error)

    def write_snapshot(self, rows: list[tuple]) -> None:
        """Periodic traffic snapshot rows for the run database."""
        if self._run_db is None or not rows:
            return
        try:
            self._run_db.executemany("INSERT INTO snapshots VALUES (?,?,?,?,?,?,?,?,?,?)", rows)
            # Commit about once a simulated minute (and on close), not on
            # every 5 s snapshot: a crash loses at most a minute of rows.
            self._snapshot_writes += 1
            if self._snapshot_writes % 12 == 0:
                self._run_db.commit()
        except sqlite3.Error as error:
            LOGGER.debug("Could not write snapshot rows: %s", error)

    def write_indicator(self, sim_time: float, kind: str, junction_id: str | None, detail: dict) -> None:
        """A spillback or concept-change event, in the JSONL log and the run database."""
        self.write_record({"type": "indicator", "kind": kind, "sim_time": sim_time,
                           "junction_id": junction_id, **detail})
        if self._run_db is not None:
            try:
                self._run_db.execute("INSERT INTO events VALUES (?,?,?,?)",
                                     (sim_time, kind, junction_id, json.dumps(detail, default=_json_default)))
            except sqlite3.Error:
                pass

    def write_event(
        self,
        message: str,
        level: str = "info",
        junction_id: str | None = None,
        **extra: Any,
    ) -> None:
        self.write_record(
            {
                "type": "event",
                "level": level,
                "junction_id": junction_id,
                "message": message,
                **extra,
            }
        )
        if level == "warning":
            self.summary.safety_interlocks += int(
                bool(extra.get("safety_interlock", False))
            )

    def update_junction_stats(
        self,
        junction_id: str,
        *,
        queue: float,
        vehicles: int,
    ) -> None:
        stats = self.summary.junction_stats.setdefault(
            junction_id,
            {
                "samples": 0,
                "queue_sum": 0.0,
                "queue_max": 0.0,
                "vehicles_sum": 0.0,
                "vehicles_max": 0.0,
            },
        )
        stats["samples"] += 1
        stats["queue_sum"] += float(queue)
        stats["queue_max"] = max(stats["queue_max"], float(queue))
        stats["vehicles_sum"] += float(vehicles)
        stats["vehicles_max"] = max(stats["vehicles_max"], float(vehicles))

    # -- summary ---------------------------------------------------------

    def write_summary(self, **overrides: Any) -> Path | None:
        self.summary.finished_at = datetime.now(IST).isoformat(
            timespec="seconds"
        )
        self.summary.extra.update(overrides)
        payload = self.summary.to_dict()
        # Lift the run-level figures to the top of the file as well, so the
        # summary can be read without knowing about the `extra` block.
        payload.update(overrides)

        # Derive the averages the evaluation chapter needs, so the raw sums
        # do not have to be recomputed by hand.
        for junction_id, stats in payload["junction_stats"].items():
            samples = max(1, int(stats.get("samples", 0)))
            stats["queue_mean"] = round(
                stats.get("queue_sum", 0.0) / samples, 2
            )
            stats["vehicles_mean"] = round(
                stats.get("vehicles_sum", 0.0) / samples, 2
            )

        self.last_payload = payload

        try:
            self._summary_path.write_text(
                json.dumps(payload, indent=2, default=_json_default) + "\n",
                encoding="utf-8",
            )
        except OSError as error:
            LOGGER.debug("Could not write the run summary: %s", error)
            return None

        self._index_in_database(payload)
        return self._summary_path

    def _index_in_database(self, payload: dict[str, Any]) -> None:
        """Add the run to the SQLite index, if a database path is configured."""
        if self.database is None:
            return
        try:
            self.database.parent.mkdir(parents=True, exist_ok=True)
            with sqlite3.connect(self.database, timeout=2.0) as connection:
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS runs (
                        run_id TEXT PRIMARY KEY,
                        scenario_id TEXT,
                        mode TEXT,
                        started_at TEXT,
                        finished_at TEXT,
                        simulated_duration_s REAL,
                        decisions INTEGER,
                        summary_json TEXT
                    )
                    """
                )
                connection.execute(
                    """
                    INSERT OR REPLACE INTO runs
                    (run_id, scenario_id, mode, started_at, finished_at,
                     simulated_duration_s, decisions, summary_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        payload.get("run_id"),
                        payload.get("scenario_id"),
                        payload.get("mode"),
                        payload.get("started_at"),
                        payload.get("finished_at"),
                        payload.get("simulated_duration_s"),
                        payload.get("decisions"),
                        json.dumps(payload, default=_json_default),
                    ),
                )
        except sqlite3.Error as error:
            # A locked or read-only database must not stop a demonstration.
            LOGGER.debug("Could not index the run in SQLite: %s", error)


def _json_default(value: Any) -> Any:
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "value"):  # Enum
        return value.value
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if isinstance(value, set):
        return sorted(value)
    return repr(value)


def configure_logging(level: str = "INFO") -> None:
    """Set up console logging once, quietly, for the whole application."""
    root = logging.getLogger()
    if getattr(root, "_aemtis_configured", False):
        return
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter(
            "%(asctime)s %(levelname)-7s %(name)s: %(message)s",
            datefmt="%H:%M:%S",
        )
    )
    root.addHandler(handler)
    root.setLevel(getattr(logging, str(level).upper(), logging.INFO))
    root._aemtis_configured = True  # type: ignore[attr-defined]



