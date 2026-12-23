"""Relational store (SQLite) for structured data.

SQL concepts: DDL, primary/foreign keys, CHECK constraints, index, view, trigger,
transactions, parameterised queries, joins, GROUP BY/HAVING, CTE, window functions.
"""

import sqlite3
from datetime import datetime

import pandas as pd

from .exceptions import StorageError
from .models import CongestionLevel, RoadSegment, TrafficReading
from .utils import timed

SCHEMA = """
CREATE TABLE IF NOT EXISTS road_segment (
    segment_id      TEXT PRIMARY KEY,
    name            TEXT NOT NULL UNIQUE,
    road_type       TEXT NOT NULL,
    lanes           INTEGER NOT NULL CHECK (lanes BETWEEN 1 AND 8),
    length_km       REAL NOT NULL CHECK (length_km > 0),
    capacity        INTEGER NOT NULL,
    free_flow_speed REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS traffic_reading (
    segment_id TEXT NOT NULL REFERENCES road_segment(segment_id),
    timestamp  TEXT NOT NULL,
    volume     INTEGER NOT NULL CHECK (volume >= 0),
    speed      REAL NOT NULL CHECK (speed >= 0),
    vc_ratio   REAL NOT NULL,
    level      INTEGER NOT NULL CHECK (level BETWEEN 0 AND 3),
    PRIMARY KEY (segment_id, timestamp)
);
CREATE INDEX IF NOT EXISTS idx_reading_time ON traffic_reading(timestamp);

CREATE TABLE IF NOT EXISTS prediction (
    prediction_id INTEGER PRIMARY KEY AUTOINCREMENT,
    segment_id    TEXT NOT NULL REFERENCES road_segment(segment_id),
    target_time   TEXT NOT NULL,
    model         TEXT NOT NULL,
    level         INTEGER NOT NULL CHECK (level BETWEEN 0 AND 3),
    confidence    REAL NOT NULL CHECK (confidence BETWEEN 0 AND 1),
    UNIQUE (segment_id, target_time, model)
);

CREATE TABLE IF NOT EXISTS alert (
    alert_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    segment_id  TEXT NOT NULL REFERENCES road_segment(segment_id),
    target_time TEXT NOT NULL,
    message     TEXT NOT NULL,
    UNIQUE (segment_id, target_time)
);

CREATE TABLE IF NOT EXISTS manual_prediction (
    entry_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at        TEXT NOT NULL,
    segment_id        TEXT NOT NULL REFERENCES road_segment(segment_id),
    day_of_week       INTEGER NOT NULL CHECK (day_of_week BETWEEN 0 AND 6),
    hour              INTEGER NOT NULL CHECK (hour BETWEEN 0 AND 23),
    volume            INTEGER NOT NULL CHECK (volume >= 0),
    speed             REAL NOT NULL CHECK (speed >= 0),
    rain_mm           REAL NOT NULL CHECK (rain_mm >= 0),
    incident_severity INTEGER NOT NULL CHECK (incident_severity BETWEEN 0 AND 3),
    level             INTEGER NOT NULL CHECK (level BETWEEN 0 AND 3),
    confidence        REAL NOT NULL CHECK (confidence BETWEEN 0 AND 1)
);

-- Trigger: a High or Severe prediction raises an alert automatically.
CREATE TRIGGER IF NOT EXISTS trg_congestion_alert
AFTER INSERT ON prediction WHEN NEW.level >= 2
BEGIN
    INSERT OR REPLACE INTO alert (segment_id, target_time, message)
    SELECT NEW.segment_id, NEW.target_time,
           CASE NEW.level WHEN 3 THEN 'SEVERE' ELSE 'HIGH' END
           || ' congestion expected on ' || name
    FROM road_segment WHERE segment_id = NEW.segment_id;
END;

CREATE VIEW IF NOT EXISTS v_reading AS
SELECT r.*, s.name, s.road_type,
       CAST(strftime('%H', r.timestamp) AS INTEGER) AS hour,
       strftime('%w', r.timestamp) IN ('0', '6')    AS is_weekend
FROM traffic_reading r JOIN road_segment s USING (segment_id);
"""

INSERT_SEGMENT = """
    INSERT INTO road_segment VALUES (:segment_id, :name, :road_type, :lanes,
        :length_km, :capacity, :free_flow_speed)"""
INSERT_READING = "INSERT OR REPLACE INTO traffic_reading VALUES (?, ?, ?, ?, ?, ?)"

# Named analysis queries, used by the CLI, the dashboard and the report.
QUERIES = {
    "Congestion by road": """
        SELECT name, road_type, COUNT(*) AS hours,
               ROUND(AVG(speed), 1) AS avg_speed,
               ROUND(100.0 * SUM(level >= 2) / COUNT(*), 1) AS congested_pct
        FROM v_reading GROUP BY segment_id ORDER BY congested_pct DESC""",
    "Rush hours (weekday average v/c above 0.6)": """
        SELECT hour, ROUND(AVG(vc_ratio), 3) AS avg_vc
        FROM v_reading WHERE is_weekend = 0
        GROUP BY hour HAVING AVG(vc_ratio) > 0.6 ORDER BY hour""",
    "Worst hour of each road": """
        WITH hourly AS (
            SELECT name, hour, AVG(vc_ratio) AS vc FROM v_reading GROUP BY name, hour
        ), ranked AS (
            SELECT *, RANK() OVER (PARTITION BY name ORDER BY vc DESC) AS rnk FROM hourly
        )
        SELECT name, hour, ROUND(vc, 3) AS avg_vc FROM ranked
        WHERE rnk = 1 ORDER BY avg_vc DESC""",
}


class SqlStore:
    """Wrapper around one SQLite connection. Use it as a context manager."""

    def __init__(self, path):
        try:
            self._conn = sqlite3.connect(path)
            self._conn.execute("PRAGMA foreign_keys = ON")
            self._conn.executescript(SCHEMA)
        except sqlite3.Error as exc:
            raise StorageError(f"cannot open SQL database {path}: {exc}") from exc

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.close()

    def close(self):
        self._conn.close()

    def _write_many(self, sql: str, rows):
        """Run one statement for many rows in a transaction: all rows or none."""
        try:
            with self._conn:  # commits on success, rolls back on any exception
                self._conn.executemany(sql, rows)
        except (sqlite3.Error, OverflowError) as exc:
            raise StorageError(str(exc)) from exc

    def reset(self):
        """Empty every table (children first because of the foreign keys)."""
        try:
            with self._conn:
                for table in ("alert", "prediction", "manual_prediction", "traffic_reading",
                              "road_segment"):
                    self._conn.execute(f"DELETE FROM {table}")
        except sqlite3.Error as exc:
            raise StorageError(str(exc)) from exc

    def replace_traffic(self, readings: list[TrafficReading], new_segments=()):
        """Swap in new readings and drop everything derived from the old ones.

        One transaction: if any row is refused, the old readings are still there.
        """
        try:
            with self._conn:
                for table in ("alert", "prediction", "traffic_reading"):
                    self._conn.execute(f"DELETE FROM {table}")
                self._conn.executemany(INSERT_SEGMENT, [s.to_dict() for s in new_segments])
                self._conn.executemany(INSERT_READING, map(self._reading_row, readings))
        except (sqlite3.Error, OverflowError) as exc:
            raise StorageError(f"the readings could not be stored: {exc}") from exc

    def add_segments(self, segments: list[RoadSegment]):
        self._write_many(INSERT_SEGMENT, [s.to_dict() for s in segments])

    def segments(self) -> dict[str, RoadSegment]:
        rows = self._conn.execute(
            "SELECT segment_id, name, road_type, lanes, length_km FROM road_segment")
        keys = ("segment_id", "name", "road_type", "lanes", "length_km")
        return {row[0]: RoadSegment.create(**dict(zip(keys, row))) for row in rows}

    @timed
    def add_readings(self, readings):
        """Accepts any iterable, so a generator can be streamed straight in."""
        self._write_many(INSERT_READING, map(self._reading_row, readings))

    @staticmethod
    def _reading_row(r: TrafficReading) -> tuple:
        return (r.segment_id, r.timestamp.isoformat(sep=" "), r.volume, r.speed,
                r.vc_ratio, int(r.level))

    def readings(self) -> pd.DataFrame:
        return pd.read_sql_query(
            "SELECT * FROM traffic_reading ORDER BY segment_id, timestamp",
            self._conn, parse_dates=["timestamp"])

    def save_predictions(self, rows: list[tuple[str, datetime, str, CongestionLevel, float]]):
        """Upsert predictions. Old alerts for the same hours are cleared first, so a
        re-run that no longer expects congestion does not leave a stale alert."""
        try:
            with self._conn:
                keys = [(sid, ts.isoformat(sep=" ")) for sid, ts, *_ in rows]
                self._conn.executemany(
                    "DELETE FROM alert WHERE segment_id = ? AND target_time = ?", keys)
                self._conn.executemany(
                    """INSERT OR REPLACE INTO prediction
                       (segment_id, target_time, model, level, confidence)
                       VALUES (?, ?, ?, ?, ?)""",
                    [(sid, ts.isoformat(sep=" "), model, int(level), conf)
                     for sid, ts, model, level, conf in rows])
        except sqlite3.Error as exc:
            raise StorageError(str(exc)) from exc

    def save_manual_prediction(self, record: dict):
        self._write_many(
            """INSERT INTO manual_prediction (created_at, segment_id, day_of_week, hour, volume,
                   speed, rain_mm, incident_severity, level, confidence)
               VALUES (:created_at, :segment_id, :day_of_week, :hour, :volume,
                   :speed, :rain_mm, :incident_severity, :level, :confidence)""", [record])

    def manual_predictions(self) -> pd.DataFrame:
        return pd.read_sql_query(
            """SELECT m.created_at, s.name AS road, m.day_of_week, m.hour, m.volume, m.speed,
                      m.rain_mm, m.incident_severity,
                      CASE m.level WHEN 0 THEN 'Low' WHEN 1 THEN 'Moderate'
                                   WHEN 2 THEN 'High' ELSE 'Severe' END AS predicted,
                      ROUND(m.confidence, 2) AS confidence
               FROM manual_prediction m JOIN road_segment s USING (segment_id)
               ORDER BY m.entry_id DESC""", self._conn)

    def alerts(self) -> pd.DataFrame:
        return pd.read_sql_query(
            """SELECT a.target_time, s.name, a.message FROM alert a
               JOIN road_segment s USING (segment_id)
               ORDER BY a.target_time DESC, s.name""", self._conn)

    def analyse(self, name: str) -> pd.DataFrame:
        return pd.read_sql_query(QUERIES[name], self._conn)

    # ---- schema browser (used by the dashboard) ---------------------------------
    def tables(self) -> dict[str, int]:
        """Every table with its number of rows."""
        names = [row[0] for row in self._conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' "
            "AND name NOT LIKE 'sqlite_%' ORDER BY rootpage")]
        return {n: self._conn.execute(f"SELECT COUNT(*) FROM {n}").fetchone()[0] for n in names}

    def _check_table(self, table: str):
        # A table name cannot be a query parameter, so allow only names that exist.
        if table not in self.tables():
            raise StorageError(f"unknown table: {table!r}")

    def attributes(self, table: str) -> pd.DataFrame:
        """Name, data type and key of each attribute (column) of a table."""
        self._check_table(table)
        foreign = {row[3]: f"{row[2]}.{row[4]}" for row in
                   self._conn.execute(f"PRAGMA foreign_key_list({table})")}
        rows = []
        for _, name, kind, not_null, _, primary in self._conn.execute(
                f"PRAGMA table_info({table})"):
            keys = ["Primary key"] if primary else []
            if name in foreign:
                keys.append(f"Foreign key to {foreign[name]}")
            rows.append({"attribute": name, "data type": kind, "key": ", ".join(keys),
                         "required": "Yes" if not_null or primary else "No"})
        return pd.DataFrame(rows)

    def records(self, table: str, limit: int = 100) -> pd.DataFrame:
        """The most recently added rows of a table."""
        self._check_table(table)
        return pd.read_sql_query(
            f"SELECT * FROM {table} ORDER BY rowid DESC LIMIT ?", self._conn, params=(limit,))
