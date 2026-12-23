"""Traffic data simulator and CSV reader.

Concepts: generator functions, multithreading, lambda/closures, regex, file handling.
The data is SYNTHETIC. Use read_csv() to feed in real sensor data instead.
"""

import csv
import math
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

import numpy as np

from .exceptions import ValidationError
from .models import RoadSegment, TrafficReading


def _bump(hour, centre, width):
    """Bell-shaped peak centred on an hour of the day."""
    return np.exp(-((hour - centre) ** 2) / (2 * width**2))


# Demand as a fraction of capacity, by road type. Each value is a function of
# (hour, is_weekend).
DEMAND_PROFILES = {
    "highway": lambda h, we: 0.14 + (0.30 * _bump(h, 14, 4) if we else
                                     0.66 * _bump(h, 9, 1.6) + 0.70 * _bump(h, 18, 1.9)),
    "arterial": lambda h, we: 0.12 + (0.45 * _bump(h, 17, 3.5) if we else
                                      0.68 * _bump(h, 9, 1.5) + 0.74 * _bump(h, 18, 2.0)
                                      + 0.20 * _bump(h, 13, 2.0)),
    "street": lambda h, we: 0.10 + (0.78 * _bump(h, 18, 3.0) if we else
                                    0.40 * _bump(h, 10, 2.0) + 0.68 * _bump(h, 18.5, 2.2)),
}

INCIDENT_TYPES = ("accident", "breakdown", "roadwork", "waterlogging")


def hours(start: datetime, count: int):
    """Generator: yield `count` consecutive hourly timestamps."""
    for i in range(count):
        yield start + timedelta(hours=i)


class TrafficSimulator:
    """Generates weather, incidents and readings from one random seed."""

    def __init__(self, segments: list[RoadSegment], start: datetime, days: int, seed: int = 42):
        if days < 1:
            raise ValidationError("days must be at least 1")
        if seed < 0:
            raise ValidationError("seed must be 0 or more")
        self.segments = segments
        self.start = start
        self.n_hours = days * 24
        self.seed = seed

    def weather(self) -> list[dict]:
        """City-wide hourly weather documents (rain arrives in spells)."""
        rng = np.random.default_rng([self.seed, 0])
        docs, raining = [], False
        for ts in hours(self.start, self.n_hours):
            raining = rng.random() < (0.75 if raining else 0.04)
            rain = float(round(rng.gamma(2.0, 3.0), 1)) if raining else 0.0
            doc = {"timestamp": ts.isoformat(),
                   "condition": "rain" if raining else "clear",
                   "rain_mm": rain}
            if raining:  # field exists only when relevant: schema-less data
                doc["visibility_km"] = round(max(1.0, 9 - 0.4 * rain), 1)
            docs.append(doc)
        return docs

    def incidents(self) -> list[dict]:
        """Incident documents. Different incident types carry different fields."""
        rng = np.random.default_rng([self.seed, 1])
        docs = []
        for ts in hours(self.start, self.n_hours):
            for road in self.segments:
                if rng.random() >= 0.004:
                    continue
                kind = str(rng.choice(INCIDENT_TYPES))
                severity = int(rng.integers(1, 4))
                doc = {"segment_id": road.segment_id, "type": kind, "severity": severity,
                       "start": ts.isoformat(),
                       "end": (ts + timedelta(hours=int(rng.integers(2, 6)))).isoformat()}
                if kind == "accident":
                    doc["details"] = {"vehicles": int(rng.integers(1, 5)),
                                      "ambulance_called": bool(severity == 3)}
                elif kind == "roadwork":
                    doc["details"] = {"lanes_closed": 1}
                docs.append(doc)
        return docs

    def _simulate_road(self, index: int, weather: list[dict], incidents: list[dict]):
        """All readings for one road; runs in a worker thread with its own RNG."""
        road = self.segments[index]
        rng = np.random.default_rng([self.seed, 2, index])
        profile = DEMAND_PROFILES[road.road_type]

        severity = np.zeros(self.n_hours, dtype=int)
        for doc in incidents:
            if doc["segment_id"] != road.segment_id:
                continue
            a, b = (int((datetime.fromisoformat(doc[k]) - self.start).total_seconds() // 3600)
                    for k in ("start", "end"))
            severity[a:b] = np.maximum(severity[a:b], doc["severity"])

        readings, drift = [], 0.0
        for i, ts in enumerate(hours(self.start, self.n_hours)):
            drift = 0.8 * drift + rng.normal(0, 0.06)  # demand that persists for hours
            demand = profile(ts.hour, ts.weekday() >= 5) * np.exp(drift) * rng.normal(1, 0.03)
            volume = max(0, round(float(demand) * road.capacity))
            # Rain and incidents reduce how much traffic the road can carry.
            ratio = volume / road.usable_capacity(weather[i]["rain_mm"], severity[i])
            speed = max(3.0, road.expected_speed(ratio) * rng.normal(1, 0.03))
            readings.append(TrafficReading(road.segment_id, ts, volume,
                                           round(float(speed), 1), round(float(ratio), 4)))
        return readings

    def run(self):
        """Return (readings, weather, incidents), simulating roads in parallel threads."""
        weather, incidents = self.weather(), self.incidents()
        with ThreadPoolExecutor() as pool:
            per_road = pool.map(lambda i: self._simulate_road(i, weather, incidents),
                                range(len(self.segments)))
            readings = [r for road_readings in per_road for r in road_readings]
        return readings, weather, incidents


SEGMENT_ID = re.compile(r"S\d{2}")
CSV_COLUMNS = {"segment_id", "timestamp", "volume", "speed"}


def read_csv(path, segments: dict[str, RoadSegment]):
    """Generator: lazily read and validate real sensor data, one row at a time.

    Expected columns: segment_id, timestamp (YYYY-MM-DD HH:MM), volume, speed.
    """
    try:
        yield from _read_rows(path, segments)
    except UnicodeDecodeError as exc:
        raise ValidationError("the CSV file is not UTF-8 text; save it as 'CSV UTF-8'") from exc
    except csv.Error as exc:
        raise ValidationError(f"the file is not a valid CSV: {exc}") from exc


def _whole_number(text: str) -> int:
    """Accept 120 and 120.0 (common in spreadsheet exports), but not 120.5 or nan."""
    value = float(text)
    if not value.is_integer():
        raise ValueError(f"volume must be a whole number, got {text!r}")
    return int(value)


def _read_rows(path, segments: dict[str, RoadSegment]):
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        missing = CSV_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValidationError(f"CSV is missing columns: {sorted(missing)}")
        for line, row in enumerate(reader, start=2):
            sid = (row["segment_id"] or "").strip()
            if not SEGMENT_ID.fullmatch(sid) or sid not in segments:
                raise ValidationError(f"line {line}: unknown segment id {sid!r}")
            try:
                ts = datetime.fromisoformat(row["timestamp"].strip())
                volume, speed = _whole_number(row["volume"]), float(row["speed"])
                if not math.isfinite(speed):  # float() accepts "nan" and "inf"
                    raise ValueError(f"speed must be a number, got {row['speed']!r}")
            except (ValueError, TypeError, AttributeError) as exc:
                raise ValidationError(f"line {line}: {exc}") from exc
            ts = ts.replace(minute=0, second=0, microsecond=0, tzinfo=None)
            yield TrafficReading(sid, ts, volume, speed,
                                 round(volume / segments[sid].capacity, 4))
