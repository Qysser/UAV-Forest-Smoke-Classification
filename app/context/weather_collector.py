"""Persistent environmental observations for Forest Guard."""
import argparse
import json
import sqlite3
import time
from contextlib import closing
from uuid import uuid4
from pathlib import Path
from datetime import datetime, timezone

try:
    from .weather_context import fetch_weather
except ImportError:
    from weather_context import fetch_weather

DEFAULT_DB = Path(__file__).resolve().parent / "data" / "environment.sqlite3"
TRIGGERS = ("activation", "sensor_detection", "periodic_survey",
            "image_received", "on_demand", "periodic_refresh")

def utc_now():
    return datetime.now(timezone.utc).isoformat()

def initialize(db):
    db.execute("""CREATE TABLE IF NOT EXISTS weather_observations (
        sensor_id TEXT NOT NULL, latitude REAL NOT NULL, longitude REAL NOT NULL,
        observed_utc TEXT NOT NULL, retrieved_utc TEXT NOT NULL,
        temperature_c REAL NOT NULL, humidity_pct REAL NOT NULL,
        precipitation_mm REAL NOT NULL, rain_mm REAL NOT NULL,
        wind_kmh REAL NOT NULL, gusts_kmh REAL NOT NULL, direction_deg REAL NOT NULL,
        cloud_pct REAL NOT NULL, weather_code INTEGER NOT NULL,
        source TEXT NOT NULL, raw_json TEXT NOT NULL,
        PRIMARY KEY(sensor_id, latitude, longitude, observed_utc, source)
    )""")
    db.execute("""CREATE TABLE IF NOT EXISTS collection_events (
        id INTEGER PRIMARY KEY, sensor_id TEXT NOT NULL, event_utc TEXT NOT NULL,
        status TEXT NOT NULL, detail TEXT NOT NULL
    )""")
    db.execute("""CREATE TABLE IF NOT EXISTS event_weather_context (
        request_id TEXT PRIMARY KEY, event_id TEXT NOT NULL, trigger TEXT NOT NULL,
        sensor_id TEXT NOT NULL, latitude REAL NOT NULL, longitude REAL NOT NULL,
        requested_utc TEXT NOT NULL, completed_utc TEXT NOT NULL,
        status TEXT NOT NULL, observed_utc TEXT, source TEXT, detail TEXT NOT NULL
    )""")
    db.execute("CREATE INDEX IF NOT EXISTS event_weather_event_idx ON event_weather_context(event_id)")
    db.commit()

def record_event(db, event, status, observed_utc=None, source=None, detail=""):
    db.execute("""INSERT INTO event_weather_context
        (request_id,event_id,trigger,sensor_id,latitude,longitude,requested_utc,
         completed_utc,status,observed_utc,source,detail)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
        (event["request_id"], event["event_id"], event["trigger"], event["sensor_id"],
         event["latitude"], event["longitude"], event["requested_utc"],
         utc_now(), status, observed_utc, source, detail))

def store_snapshot(db, sensor_id, snapshot, event=None):
    w = snapshot["weather"]
    loc = snapshot["requested_location"]
    stamp = datetime.fromisoformat(w["time"])
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    stamp = stamp.astimezone(timezone.utc).isoformat()
    values = (sensor_id, loc["latitude"], loc["longitude"], stamp,
              snapshot["retrieved_utc"], w["temperature_2m"],
              w["relative_humidity_2m"], w["precipitation"], w["rain"],
              w["wind_speed_10m"], w["wind_gusts_10m"], w["wind_direction_10m"],
              w["cloud_cover"], int(w["weather_code"]), snapshot["source"],
              json.dumps(snapshot, ensure_ascii=False))
    with db:
        cursor = db.execute("""INSERT OR IGNORE INTO weather_observations
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""", values)
        status = "STORED" if cursor.rowcount == 1 else "UNCHANGED"
        db.execute("INSERT INTO collection_events(sensor_id,event_utc,status,detail) VALUES (?,?,?,?)",
                   (sensor_id, utc_now(), status, stamp))
        if event is not None:
            record_event(db, event, status, stamp, snapshot["source"])
    return status

def collect_event(db, sensor_id, latitude, longitude, trigger="on_demand", event_id=None):
    """Fetch current weather for every event; link even repeated observations."""
    if trigger not in TRIGGERS:
        raise ValueError("Unknown event trigger")
    if not sensor_id or not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
        raise ValueError("Invalid sensor or coordinates")
    event = {"request_id":uuid4().hex, "event_id":event_id or uuid4().hex,
             "trigger":trigger, "sensor_id":sensor_id, "latitude":latitude,
             "longitude":longitude, "requested_utc":utc_now()}
    try:
        snapshot = fetch_weather(latitude, longitude)
        status = store_snapshot(db, sensor_id, snapshot, event)
        return {"status":status, **event, **snapshot}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        with db:
            db.execute("INSERT INTO collection_events(sensor_id,event_utc,status,detail) VALUES (?,?,?,?)",
                       (sensor_id, utc_now(), "UNAVAILABLE", str(exc)))
            record_event(db, event, "UNAVAILABLE", detail=str(exc))
        return {"status":"UNAVAILABLE", **event, "error":str(exc)}

def refresh_for_event(sensor_id, latitude, longitude, trigger="on_demand", event_id=None, db_path=DEFAULT_DB):
    """Public interface for automatic callbacks; returns a structured snapshot."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=15)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        initialize(db)
        return collect_event(db, sensor_id, latitude, longitude, trigger, event_id)

def collect(db, sensor_id, latitude, longitude, trigger="on_demand", event_id=None):
    result = collect_event(db, sensor_id, latitude, longitude, trigger, event_id)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return result["status"] in ("STORED", "UNCHANGED")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--sensor-id", default="S1")
    parser.add_argument("--latitude", type=float, required=True)
    parser.add_argument("--longitude", type=float, required=True)
    parser.add_argument("--interval", type=int, default=900, help="Collection interval in seconds")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--trigger", choices=TRIGGERS, default="activation")
    parser.add_argument("--event-id", help="Link request to an existing observation event")
    args = parser.parse_args()
    if args.interval < 60:
        parser.error("--interval must be at least 60 seconds")
    if not (-90 <= args.latitude <= 90 and -180 <= args.longitude <= 180):
        parser.error("Invalid coordinates")
    args.db.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(args.db, timeout=15)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        initialize(db)
        print("Database:", args.db.resolve(), flush=True)
        try:
            trigger, event_id = args.trigger, args.event_id
            while True:
                ok = collect(db, args.sensor_id, args.latitude, args.longitude, trigger, event_id)
                if args.once:
                    return 0 if ok else 1
                time.sleep(args.interval)
                trigger, event_id = 'periodic_refresh', None
        except KeyboardInterrupt:
            print("Collector stopped.", flush=True)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
