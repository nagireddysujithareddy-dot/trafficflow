"""TrafficFlowSystem: the facade that joins stores, features and models (composition)."""

import warnings
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
from sklearn.exceptions import InconsistentVersionWarning

from .exceptions import ModelNotTrainedError, StorageError, ValidationError
from .features import build_features, chronological_split, manual_features
from .models import CongestionLevel, default_network
from .nosql_store import open_document_store
from .predictors import ALL_PREDICTORS, ManualInputPredictor, RandomForestPredictor
from .simulator import TrafficSimulator, read_csv
from .sql_store import SqlStore
from .utils import configure_logging

# Fixed location, so the same database is used whatever folder the program is started from.
DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MIN_HOURS_TO_TRAIN = 14 * 24
COLLECTIONS = ("weather", "incidents", "model_runs", "traffic_events")


class TrafficFlowSystem:
    def __init__(self, data_dir=DEFAULT_DATA_DIR, mongo_uri=None):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        configure_logging(self.data_dir / "trafficflow.log")
        self.documents = open_document_store(self.data_dir / "nosql", mongo_uri)
        self.sql = SqlStore(self.data_dir / "traffic.db")
        self._model_path = self.data_dir / "model.joblib"
        self._manual_model_path = self.data_dir / "manual_model.joblib"

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.close()

    def close(self):
        self.sql.close()
        self.documents.close()

    # ---- data -----------------------------------------------------------------
    def _forget_model(self):
        """A model trained on replaced data must not be used on the new data."""
        self._model_path.unlink(missing_ok=True)
        self._manual_model_path.unlink(missing_ok=True)
        self.documents.delete_many("model_runs")

    def simulate(self, days=90, seed=42, start=datetime(2026, 1, 1)) -> int:
        """Replace all stored data with a fresh simulation."""
        segments = default_network()
        readings, weather, incidents = TrafficSimulator(segments, start, days, seed).run()
        self.sql.reset()
        self.sql.add_segments(segments)
        self.sql.add_readings(readings)
        self.documents.delete_many("traffic_events")
        for name, docs in (("weather", weather), ("incidents", incidents)):
            self.documents.delete_many(name)
            self.documents.insert_many(name, docs)
        self._forget_model()
        return len(readings)

    def import_csv(self, path, min_hours: int = 1) -> int:
        """Replace the simulated traffic with real readings from a CSV file.

        Nothing is replaced unless the whole file is valid and covers min_hours.
        """
        segments = self.sql.segments()
        new_segments = [] if segments else default_network()
        segments = segments or {s.segment_id: s for s in new_segments}
        readings = list(read_csv(path, segments))  # validate the whole file first
        if not readings:
            raise ValidationError("the CSV file has no data rows")
        if len({r.timestamp for r in readings}) < min_hours:
            raise ValidationError(f"the CSV file must cover at least {min_hours} different hours")
        self.sql.replace_traffic(readings, new_segments)
        # Simulated weather and incidents do not belong to the real readings.
        self.documents.delete_many("weather")
        self.documents.delete_many("incidents")
        self._forget_model()
        return len(readings)

    def features(self) -> pd.DataFrame:
        readings = self.sql.readings()
        if readings.empty:
            raise ValidationError("no traffic data yet. Run: python main.py simulate")
        return build_features(readings, self.documents.find("weather"),
                              self.documents.find("incidents"), self.sql.segments())

    # ---- model ----------------------------------------------------------------
    @staticmethod
    def _load_model(path: Path, name: str):
        """Load a saved model; refuse one that another scikit-learn version wrote."""
        if not path.exists():
            raise ModelNotTrainedError(name)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", InconsistentVersionWarning)
                return joblib.load(path)
        except Exception as exc:  # unpickling can raise almost any error type
            raise StorageError(
                f"the saved {name} cannot be used with the installed scikit-learn. Press "
                "'Train again' in the Model tab or run: python main.py train") from exc

    def train(self) -> dict:
        """Choose the best model on validation data, then score all on unseen test data."""
        data = self.features().dropna(subset=["target"])
        if data["target_time"].nunique() < MIN_HOURS_TO_TRAIN:
            raise ValidationError("at least 14 days of hourly data are needed for training")
        train, validation, test = chronological_split(data)

        scores = {cls: cls().fit(train).evaluate(validation)["macro_f1"]
                  for cls in ALL_PREDICTORS}
        best = max(scores, key=scores.get)

        fitted = {cls: cls().fit(pd.concat([train, validation])) for cls in ALL_PREDICTORS}
        manual = ManualInputPredictor().fit(pd.concat([train, validation]))
        run = {
            "trained_at": datetime.now().isoformat(timespec="seconds"),
            "best_model": best.name,
            "rows": {"train": len(train), "validation": len(validation), "test": len(test)},
            "test_period": [str(test["target_time"].min()), str(test["target_time"].max())],
            "validation_macro_f1": {cls.name: s for cls, s in scores.items()},
            "test_results": [model.evaluate(test) for model in fitted.values()],
            "manual_model_result": manual.evaluate(test),
            "feature_importance":
                fitted[RandomForestPredictor].feature_importance().to_dict(),
        }
        joblib.dump(fitted[best], self._model_path)
        joblib.dump(manual, self._manual_model_path)
        self.documents.insert_one("model_runs", run)
        return run

    def predict_manual(self, segment_id: str, day_of_week: int, hour: int, volume: int,
                       speed: float, rain_mm: float = 0.0, incident_severity: int = 0) -> dict:
        """Predict the next hour from typed-in conditions; save to both databases."""
        road = self.sql.segments().get(segment_id)
        if road is None:
            raise ValidationError(f"unknown road: {segment_id!r}")
        for label, value, low, high in (
                ("day of week", day_of_week, 0, 6), ("hour", hour, 0, 23),
                ("vehicles per hour", volume, 0, int(1.5 * road.capacity)),
                ("average speed", speed, 0, 1.2 * road.free_flow_speed),
                ("rain", rain_mm, 0, 100), ("incident severity", incident_severity, 0, 3)):
            if not low <= value <= high:
                raise ValidationError(f"{label} must be from {low:g} to {high:g} on {road.name}")
        model = self._load_model(self._manual_model_path, "typed-input model")

        row = manual_features(road, day_of_week, hour, volume, speed, rain_mm, incident_severity)
        levels, confidence = model.predict_with_confidence(row)
        level = CongestionLevel(int(levels[0]))
        ratio = float(row["vc_now"][0])
        record = {
            "created_at": datetime.now().isoformat(sep=" ", timespec="seconds"),
            "segment_id": segment_id, "day_of_week": day_of_week, "hour": hour,
            "volume": volume, "speed": speed, "rain_mm": rain_mm,
            "incident_severity": incident_severity,
            "level": int(level), "confidence": float(confidence[0]),
        }
        self.sql.save_manual_prediction(record)
        event = {
            "created_at": record["created_at"], "segment_id": segment_id, "road": road.name,
            "traffic": {"volume": volume, "speed": speed, "vc_ratio": round(ratio, 3)},
            "prediction": {"level": level.label, "confidence": round(record["confidence"], 3)},
        }
        if rain_mm:  # optional parts are stored only when they apply
            event["weather"] = {"condition": "rain", "rain_mm": rain_mm}
        if incident_severity:
            event["incident"] = {"severity": incident_severity}
        self.documents.insert_one("traffic_events", event)

        expected = road.expected_speed(ratio)
        return record | {
            "road": road.name, "label": level.label, "vc_ratio": ratio,
            "level_now": CongestionLevel.from_ratio(ratio).label,
            "expected_speed": expected,
            # The training data has no roads that are, say, empty but crawling.
            "unusual": abs(speed - expected) > 0.25 * road.free_flow_speed,
        }

    def latest_run(self) -> dict | None:
        runs = self.documents.find("model_runs")
        return max(runs, key=lambda r: r["trained_at"]) if runs else None

    def forecast_hours(self) -> list[datetime]:
        """Hours the forecast can start from: those the model never saw in training."""
        run = self.latest_run()
        if run is None:
            raise ModelNotTrainedError("congestion model")
        times = self.sql.readings()["timestamp"].drop_duplicates().sort_values()
        first = pd.Timestamp(run["test_period"][0]) - pd.Timedelta(hours=1)
        return [t.to_pydatetime() for t in times[times >= first]]

    def predict_next_hour(self, at: datetime | None = None) -> pd.DataFrame:
        """Forecast every road one hour ahead and store the result.

        `at` replays a past moment: later readings are hidden from the model and are
        used only to fill the "actual" column. By default the latest reading is used.
        """
        model = self._load_model(self._model_path, "congestion model")
        allowed = self.forecast_hours()
        at = at or allowed[-1]
        if at not in allowed:
            raise ValidationError(f"choose an hour from {allowed[0]} to {allowed[-1]}")

        data = self.features()
        latest = data[data["timestamp"] == at].reset_index(drop=True)
        levels, confidence = model.predict_with_confidence(latest)
        levels = [CongestionLevel(int(level)) for level in levels]
        self.sql.save_predictions([
            (sid, ts.to_pydatetime(), model.name, level, float(conf))
            for sid, ts, level, conf in zip(latest["segment_id"], latest["target_time"],
                                            levels, confidence)])
        segments = self.sql.segments()
        return pd.DataFrame({
            "road": [segments[s].name for s in latest["segment_id"]],
            "target_time": latest["target_time"],
            "level_now": [CongestionLevel(int(v)).label for v in latest["level_now"]],
            "predicted": [level.label for level in levels],
            "confidence": confidence.round(2),
            "actual": ["not known yet" if pd.isna(v) else CongestionLevel(int(v)).label
                       for v in latest["target"]],
        })
