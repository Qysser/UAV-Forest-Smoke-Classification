import sqlite3
import unittest
from unittest.mock import patch
from weather_collector import initialize, store_snapshot, collect, collect_event

def fixture():
    return {"source":"Open-Meteo","requested_location":{"latitude":45.7,"longitude":21.2},
            "retrieved_utc":"2026-12-11T15:07:00+00:00",
            "weather":{"time":"2026-12-11T15:00","temperature_2m":4.6,
            "relative_humidity_2m":94,"precipitation":0.25,"rain":0.25,
            "wind_speed_10m":13,"wind_gusts_10m":31,"wind_direction_10m":223,
            "cloud_cover":100,"weather_code":55}}

class CollectorTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        initialize(self.db)
    def tearDown(self):
        self.db.close()
    def test_duplicates(self):
        self.assertEqual(store_snapshot(self.db,"S1",fixture()),"STORED")
        self.assertEqual(store_snapshot(self.db,"S1",fixture()),"UNCHANGED")
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM weather_observations").fetchone()[0],1)
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM collection_events").fetchone()[0],2)
    def test_different_sensors(self):
        store_snapshot(self.db,"S1",fixture())
        store_snapshot(self.db,"S2",fixture())
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM weather_observations").fetchone()[0],2)
    @patch("weather_collector.fetch_weather", side_effect=lambda *args: fixture())
    def test_event_linkage(self, mocked):
        for trigger in ("activation", "sensor_detection", "periodic_survey", "image_received", "on_demand"):
            result = collect_event(self.db, "S1", 45.7, 21.2, trigger, "test-" + trigger)
            self.assertIn(result["status"], ("STORED", "UNCHANGED"))
        self.assertEqual(mocked.call_count, 5)
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM weather_observations").fetchone()[0], 1)
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM event_weather_context").fetchone()[0], 5)
        row = self.db.execute("SELECT trigger, observed_utc, status FROM event_weather_context WHERE event_id=?", ("test-image_received",)).fetchone()
        self.assertEqual(row, ("image_received", "2026-12-11T15:00:00+00:00", "UNCHANGED"))
    @patch("weather_collector.fetch_weather", side_effect=OSError("offline"))
    def test_outage(self, mocked):
        self.assertFalse(collect(self.db,"S1",45.7,21.2))
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM weather_observations").fetchone()[0],0)
        self.assertEqual(self.db.execute("SELECT status FROM collection_events").fetchone()[0],"UNAVAILABLE")
        self.assertEqual(self.db.execute("SELECT status FROM event_weather_context").fetchone()[0],"UNAVAILABLE")

if __name__ == "__main__":
    unittest.main()
