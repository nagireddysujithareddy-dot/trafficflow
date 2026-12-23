"""Unit tests. Run with: python -m unittest -v"""

import subprocess
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

import pandas as pd

from trafficflow.exceptions import (ModelNotTrainedError, StorageError, TrafficFlowError,
                                    ValidationError)
from trafficflow.features import (MANUAL_FEATURES, build_features, chronological_split,
                                  manual_features)
from trafficflow.models import (CityStreet, CongestionLevel, Highway, RoadSegment,
                                TrafficReading, default_network)
from trafficflow.nosql_store import (JsonDocumentStore, MongoDocumentStore, copy_collections,
                                       describe_fields)
from trafficflow.predictors import RandomForestPredictor
from trafficflow.service import DEFAULT_DATA_DIR, TrafficFlowSystem
from trafficflow.simulator import TrafficSimulator
from trafficflow.sql_store import QUERIES, SqlStore

START = datetime(2026, 1, 1)


class ModelTests(unittest.TestCase):
    def test_abstract_class_cannot_be_created(self):
        with self.assertRaises(TypeError):
            RoadSegment("S01", "x", 2, 1.0)

    def test_factory_and_polymorphism(self):
        road = RoadSegment.create("highway", segment_id="S01", name="x", lanes=2, length_km=1.0)
        self.assertIsInstance(road, Highway)
        self.assertEqual(road.capacity, 4000)
        self.assertLess(CityStreet("S02", "y", 2, 1.0), road)
        with self.assertRaises(ValidationError):
            RoadSegment.create("canal")

    def test_lanes_are_validated(self):
        road = default_network()[0]
        for bad in (0, 9, 2.5):
            with self.assertRaises(ValidationError):
                road.lanes = bad

    def test_level_boundaries(self):
        cases = {0.0: 0, 0.4999: 0, 0.50: 1, 0.75: 2, 0.95: 3, 1.8: 3}
        for ratio, level in cases.items():
            self.assertEqual(CongestionLevel.from_ratio(ratio), level)

    def test_speed_falls_with_congestion(self):
        road = default_network()[0]
        self.assertEqual(road.expected_speed(0), 90)
        self.assertAlmostEqual(road.expected_speed(1), 45)


class SqlTests(unittest.TestCase):
    def setUp(self):
        self.db = SqlStore(":memory:")
        self.addCleanup(self.db.close)
        self.db.add_segments(default_network())

    def test_round_trip(self):
        self.db.add_readings([TrafficReading("S01", START, 100, 80.0, 0.8)])
        row = self.db.readings().iloc[0]
        self.assertEqual((row["volume"], row["level"]), (100, 2))

    def test_failed_batch_is_rolled_back(self):
        good = TrafficReading("S01", START, 1, 1.0, 0.1)
        unknown_road = TrafficReading("S99", START, 1, 1.0, 0.1)
        with self.assertRaises(StorageError):
            self.db.add_readings([good, unknown_road])
        self.assertTrue(self.db.readings().empty)

    def test_trigger_creates_and_rerun_clears_alert(self):
        self.db.save_predictions([("S01", START, "m", CongestionLevel.SEVERE, 0.9),
                                  ("S02", START, "m", CongestionLevel.LOW, 0.9)])
        alerts = self.db.alerts()
        self.assertEqual(list(alerts["name"]), ["Ring Road North"])
        self.assertIn("SEVERE", alerts["message"][0])
        self.db.save_predictions([("S01", START, "m", CongestionLevel.LOW, 0.9)])
        self.assertTrue(self.db.alerts().empty)


    def test_schema_browser(self):
        self.assertEqual(self.db.tables(), {"road_segment": 8, "traffic_reading": 0,
                                            "prediction": 0, "alert": 0,
                                            "manual_prediction": 0})
        keys = self.db.attributes("traffic_reading").set_index("attribute")["key"]
        self.assertEqual(keys["segment_id"],
                         "Primary key, Foreign key to road_segment.segment_id")
        self.assertEqual(len(self.db.records("road_segment", limit=3)), 3)
        with self.assertRaises(StorageError):
            self.db.records("alert; DROP TABLE alert")


class NoSqlTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.store = JsonDocumentStore(folder.name)
        self.store.insert_many("c", [
            {"type": "accident", "severity": 3, "details": {"vehicles": 4}},
            {"type": "accident", "severity": 1, "details": {"vehicles": 1}},
            {"type": "breakdown", "severity": 2}])

    def test_queries(self):
        for query, expected in [
            ({}, 3), ({"type": "accident"}, 2), ({"severity": {"$gte": 2}}, 2),
            ({"details.vehicles": {"$gt": 2}}, 1), ({"details": {"$exists": False}}, 1),
            ({"type": {"$in": ["breakdown", "roadwork"]}}, 1), ({"severity": {"$gt": "a"}}, 0),
        ]:
            with self.subTest(query=query):
                self.assertEqual(len(self.store.find("c", query)), expected)

    def test_update_delete_count(self):
        self.assertEqual(self.store.count_by("c", "type"), {"accident": 2, "breakdown": 1})
        self.assertEqual(self.store.update_many("c", {"severity": 1}, {"closed": True}), 1)
        self.assertEqual(self.store.delete_many("c", {"closed": True}), 1)
        self.assertEqual(len(self.store.find("c")), 2)

    def test_describe_fields(self):
        fields = {f["field"]: f["present in"] for f in describe_fields(self.store.find("c"))}
        self.assertEqual(fields["type"], "3 of 3")
        self.assertEqual(fields["details.vehicles"], "2 of 3")

    def test_unknown_operator(self):
        with self.assertRaises(StorageError):
            self.store.find("c", {"severity": {"$regex": "x"}})


class MongoTests(unittest.TestCase):
    """Uses a fake pymongo: checks the calls we make, not a real server."""

    def test_connection_failure_gives_clear_error(self):
        fake = mock.MagicMock()
        fake.MongoClient.return_value.__getitem__.return_value.command.side_effect = OSError
        with mock.patch.dict(sys.modules, pymongo=fake), self.assertRaises(StorageError):
            MongoDocumentStore("mongodb://localhost:1/")

    def test_missing_pymongo_gives_clear_error(self):
        with mock.patch.dict(sys.modules, pymongo=None), self.assertRaises(StorageError):
            MongoDocumentStore("mongodb://localhost:1/")

    def test_close_releases_the_connection(self):
        fake = mock.MagicMock()
        with mock.patch.dict(sys.modules, pymongo=fake):
            MongoDocumentStore("mongodb://localhost:1/").close()
        fake.MongoClient.return_value.close.assert_called_once()


class CopyTests(unittest.TestCase):
    def test_copy_fills_only_empty_collections(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            source, target = JsonDocumentStore(a), JsonDocumentStore(b)
            source.insert_many("x", [{"n": 1}, {"n": 2}])
            source.insert_one("y", {"n": 3})
            target.insert_one("y", {"n": 9})
            self.assertEqual(copy_collections(source, target, ("x", "y")), 2)
            self.assertEqual([d["n"] for d in target.find("y")], [9])


class FeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.roads = {s.segment_id: s for s in default_network()}
        readings, cls.weather, cls.incidents = TrafficSimulator(
            list(cls.roads.values()), START, 15).run()
        cls.readings = pd.DataFrame([r.to_dict() for r in readings])
        cls.data = build_features(cls.readings, cls.weather, cls.incidents, cls.roads)

    def test_simulation_is_reproducible(self):
        again, *_ = TrafficSimulator(list(self.roads.values()), START, 15).run()
        pd.testing.assert_frame_equal(self.readings, pd.DataFrame([r.to_dict() for r in again]))

    def test_target_and_lags_line_up(self):
        vc = self.readings.set_index(["segment_id", "timestamp"])["vc_ratio"]
        level = self.readings.set_index(["segment_id", "timestamp"])["level"]
        rows = self.data.dropna(subset=["target", "vc_same_hour_last_week"])
        for row in rows.sample(50, random_state=0).itertuples():
            target = row.target_time
            self.assertEqual(row.target, level[row.segment_id, target])
            for value, hours in ((row.vc_now, 1), (row.vc_lag1, 2),
                                 (row.vc_same_hour_yesterday, 24),
                                 (row.vc_same_hour_last_week, 168)):
                self.assertEqual(value, vc[row.segment_id, target - pd.Timedelta(hours=hours)])

    def test_features_do_not_use_the_future(self):
        cut = pd.Timestamp("2026-01-12 08:00")
        past = build_features(self.readings[self.readings["timestamp"] <= cut],
                              self.weather, self.incidents, self.roads)
        full = self.data[self.data["timestamp"] == cut].drop(columns="target")
        last = past[past["timestamp"] == cut].drop(columns="target")
        pd.testing.assert_frame_equal(full.reset_index(drop=True), last.reset_index(drop=True))

    def test_split_is_chronological(self):
        train, validation, test = chronological_split(self.data)
        self.assertLess(train["target_time"].max(), validation["target_time"].min())
        self.assertLess(validation["target_time"].max(), test["target_time"].min())


class SystemTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)  # open log file
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.system = TrafficFlowSystem(self.folder)
        self.addCleanup(self.system.sql.close)

    def write_csv(self, text):
        path = self.folder / "in.csv"
        path.write_text(text, encoding="utf-8")
        return path

    def test_full_pipeline(self):
        self.assertEqual(self.system.simulate(days=20), 20 * 24 * 8)
        with self.assertRaises(ModelNotTrainedError):
            self.system.predict_next_hour()
        run = self.system.train()
        self.assertEqual(len(run["test_results"]), 4)
        forecast = self.system.predict_next_hour()
        self.assertEqual(len(forecast), 8)
        self.assertTrue((forecast["target_time"] == pd.Timestamp("2026-01-21 00:00")).all())
        self.assertTrue(forecast["confidence"].between(0, 1).all())
        self.assertTrue((forecast["actual"] == "not known yet").all())
        replay = self.system.predict_next_hour(datetime(2026, 1, 20, 17))
        self.assertFalse((replay["actual"] == "not known yet").any())
        with self.assertRaises(ValidationError):  # an hour used for training
            self.system.predict_next_hour(datetime(2026, 1, 5, 17))
        self.check_manual_prediction()
        for name in QUERIES:
            self.assertFalse(self.system.sql.analyse(name).empty, name)

    def check_manual_prediction(self):
        quiet = self.system.predict_manual("S01", 1, 2, 300, 90.0)
        busy = self.system.predict_manual("S01", 1, 17, 6300, 41.0, rain_mm=5.0,
                                          incident_severity=2)
        self.assertEqual(quiet["label"], "Low")
        self.assertGreaterEqual(busy["level"], 2)
        self.assertFalse(quiet["unusual"])
        self.assertTrue(self.system.predict_manual("S01", 1, 2, 300, 10.0)["unusual"])
        self.assertEqual(len(self.system.sql.manual_predictions()), 3)
        rainy = self.system.documents.find("traffic_events", {"weather.rain_mm": {"$gt": 0}})
        self.assertEqual(len(rainy), 1)
        for bad in ({"volume": 99999}, {"speed": -1.0}, {"hour": 24}, {"segment_id": "S99"}):
            values = {"segment_id": "S01", "day_of_week": 1, "hour": 2, "volume": 300,
                      "speed": 80.0} | bad
            with self.subTest(bad=bad), self.assertRaises(ValidationError):
                self.system.predict_manual(**values)

    def test_manual_features_match_stored_features(self):
        """The form must build the same numbers the model was trained on."""
        self.system.simulate(days=5)
        roads, stored = self.system.sql.segments(), self.system.features()
        raw = self.system.sql.readings().set_index(["segment_id", "timestamp"])
        for row in stored.sample(100, random_state=1).to_dict("records"):
            reading, when = raw.loc[(row["segment_id"], row["timestamp"])], row["timestamp"]
            made = manual_features(roads[row["segment_id"]], when.day_of_week, when.hour,
                                   reading["volume"], reading["speed"], row["rain_mm"],
                                   row["incident_severity"]).iloc[0]
            for name in MANUAL_FEATURES:
                self.assertAlmostEqual(made[name], row[name], places=3, msg=name)

    def test_short_csv_does_not_replace_data(self):
        self.system.simulate(days=1)
        path = self.write_csv("segment_id,timestamp,volume,speed\nS01,2026-03-01 08:00,30,75\n")
        with self.assertRaises(ValidationError):
            self.system.import_csv(path, min_hours=336)
        self.assertEqual(len(self.system.sql.readings()), 192)

    def test_untrained_model(self):
        with self.assertRaises(ModelNotTrainedError):
            RandomForestPredictor().predict(pd.DataFrame())

    def test_empty_database_gives_clear_error(self):
        with self.assertRaises(TrafficFlowError):
            self.system.train()

    def test_csv_import(self):
        path = self.write_csv("segment_id,timestamp,volume,speed\nS01,2026-03-01 08:00,3000,75\n")
        self.assertEqual(self.system.import_csv(path), 1)
        self.assertEqual(self.system.sql.readings()["vc_ratio"][0], 0.5)

    def test_bad_csv_is_rejected_and_old_data_kept(self):
        self.system.simulate(days=1)
        header = "segment_id,timestamp,volume,speed\n"
        for body in ("a,b\n1,2\n", header + "S77,2026-03-01 08:00,1,1\n",
                     header + "S01,yesterday,1,1\n", header + "S01,2026-03-01,-5,1\n"):
            with self.subTest(body=body), self.assertRaises(ValidationError):
                self.system.import_csv(self.write_csv(body))
        self.assertEqual(len(self.system.sql.readings()), 192)

    def test_unusable_csv_values_keep_old_data(self):
        self.system.simulate(days=1)
        header = "segment_id,timestamp,volume,speed\n"
        for values in ("10,nan", "10,inf", "nan,50", "10.5,50", "9" * 25 + ",50"):
            path = self.write_csv(f"{header}S01,2026-03-01 08:00,{values}\n")
            with self.subTest(values=values), self.assertRaises(TrafficFlowError):
                self.system.import_csv(path)
            self.assertEqual(len(self.system.sql.readings()), 192)
        path.write_bytes((header + "S01,2026-03-01 08:00,10,50\n").encode("utf-16"))
        with self.assertRaises(ValidationError):
            self.system.import_csv(path)

    def test_csv_accepts_whole_number_written_as_decimal(self):
        path = self.write_csv("segment_id,timestamp,volume,speed\nS01,2026-03-01 08:00,30.0,75\n")
        self.assertEqual(self.system.import_csv(path), 1)

    def test_failed_import_leaves_an_empty_database_empty(self):
        with self.assertRaises(ValidationError):
            self.system.import_csv(self.write_csv("a,b\n1,2\n"))
        self.assertEqual(self.system.sql.segments(), {})

    def test_negative_seed_gives_clear_error(self):
        with self.assertRaises(ValidationError):
            self.system.simulate(days=1, seed=-1)

    def test_unreadable_model_gives_clear_error(self):
        self.system.simulate(days=1)
        (self.folder / "manual_model.joblib").write_bytes(b"made by another version")
        with self.assertRaises(StorageError):
            self.system.predict_manual("S01", 1, 2, 300, 90.0)

    def test_database_location_does_not_depend_on_current_folder(self):
        self.assertTrue(DEFAULT_DATA_DIR.is_absolute())

    def test_command_line_starts(self):
        """Catches a missing package: main.py imports everything the project needs."""
        main = Path(__file__).resolve().parent.parent / "main.py"
        done = subprocess.run([sys.executable, str(main), "--help"], capture_output=True)
        self.assertEqual(done.returncode, 0, done.stderr)


if __name__ == "__main__":
    unittest.main()
