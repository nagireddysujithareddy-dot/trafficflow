"""Feature engineering with pandas and NumPy.

Joins SQL data (readings) with NoSQL data (weather, incidents). Each row describes
one road at hour t; the target is that road's congestion level at hour t+1. Only
information already known at hour t is used, so nothing leaks from the future.
"""

import numpy as np
import pandas as pd

from .models import RoadSegment

FEATURES = [
    "vc_now", "speed_ratio", "vc_lag1", "vc_lag2", "vc_change",
    "vc_same_hour_yesterday", "vc_same_hour_last_week",
    "hour_sin", "hour_cos", "day_of_week", "is_weekend",
    "rain_mm", "incident_severity", "road_type", "lanes",
]

# The subset a person can type into the dashboard form: no past readings needed.
MANUAL_FEATURES = [
    "vc_now", "speed_ratio", "hour_sin", "hour_cos", "day_of_week", "is_weekend",
    "rain_mm", "incident_severity", "road_type", "lanes",
]


def road_type_code(road: RoadSegment) -> int:
    return sorted(RoadSegment.registry).index(road.road_type)


def manual_features(road: RoadSegment, day_of_week: int, hour: int, volume: int,
                    speed: float, rain_mm: float, incident_severity: int) -> pd.DataFrame:
    """One feature row from typed-in conditions. Time features describe the next hour."""
    target_hour = (hour + 1) % 24
    target_day = (day_of_week + (hour == 23)) % 7
    return pd.DataFrame([{
        "vc_now": volume / road.usable_capacity(rain_mm, incident_severity),
        "speed_ratio": speed / road.free_flow_speed,
        "hour_sin": np.sin(2 * np.pi * target_hour / 24),
        "hour_cos": np.cos(2 * np.pi * target_hour / 24),
        "day_of_week": target_day,
        "is_weekend": int(target_day >= 5),
        "rain_mm": rain_mm,
        "incident_severity": incident_severity,
        "road_type": road_type_code(road),
        "lanes": road.lanes,
    }])


def _incident_severity(index: pd.DatetimeIndex, roads, incidents: list[dict]) -> pd.DataFrame:
    """Severity of the incident in progress on each road at each hour (0 = none)."""
    grid = pd.DataFrame(0, index=index, columns=roads)
    for doc in incidents:
        if doc["segment_id"] in grid.columns:
            active = (index >= pd.Timestamp(doc["start"])) & (index < pd.Timestamp(doc["end"]))
            column = grid[doc["segment_id"]]
            grid[doc["segment_id"]] = column.where(~active, column.clip(lower=doc["severity"]))
    return grid


def build_features(readings: pd.DataFrame, weather: list[dict], incidents: list[dict],
                   segments: dict[str, RoadSegment]) -> pd.DataFrame:
    """Return FEATURES plus segment_id, target_time and target (NaN if not known yet)."""
    def grid(column):
        # Hour x road matrix; asfreq inserts missing hours so every shift is exact.
        return readings.pivot(index="timestamp", columns="segment_id", values=column).asfreq("h")

    vc, speed, level = grid("vc_ratio"), grid("speed"), grid("level")
    free_flow = pd.Series({sid: s.free_flow_speed for sid, s in segments.items()})

    columns = {
        "vc_now": vc,
        "speed_ratio": speed / free_flow[speed.columns],
        "vc_lag1": vc.shift(1),
        "vc_lag2": vc.shift(2),
        "vc_change": vc - vc.shift(1),
        # Relative to the target hour t+1, 24 h earlier is t-23 and 168 h is t-167.
        "vc_same_hour_yesterday": vc.shift(23),
        "vc_same_hour_last_week": vc.shift(167),
        "incident_severity": _incident_severity(vc.index, vc.columns, incidents),
        "level_now": level,
        "target": level.shift(-1),
    }
    data = pd.concat({name: frame.stack(future_stack=True) for name, frame in columns.items()},
                     axis=1).reset_index(names=["timestamp", "segment_id"])

    data["target_time"] = data["timestamp"] + pd.Timedelta(hours=1)
    hour = data["target_time"].dt.hour
    data["hour"] = hour
    data["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    data["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    data["day_of_week"] = data["target_time"].dt.day_of_week
    data["is_weekend"] = (data["day_of_week"] >= 5).astype(int)

    rain = {pd.Timestamp(d["timestamp"]): d["rain_mm"] for d in weather}
    data["rain_mm"] = data["timestamp"].map(rain).astype(float).fillna(0.0)

    data["road_type"] = data["segment_id"].map(lambda s: road_type_code(segments[s]))
    data["lanes"] = data["segment_id"].map(lambda s: segments[s].lanes)

    return data.dropna(subset=["vc_now"]).sort_values(["target_time", "segment_id"],
                                                      ignore_index=True)


def chronological_split(data: pd.DataFrame, train=0.70, validation=0.15):
    """Split by time, never randomly, so the model is always tested on later dates."""
    times = np.sort(data["target_time"].unique())
    t1, t2 = times[int(len(times) * train)], times[int(len(times) * (train + validation))]
    when = data["target_time"]
    return data[when < t1], data[(when >= t1) & (when < t2)], data[when >= t2]
