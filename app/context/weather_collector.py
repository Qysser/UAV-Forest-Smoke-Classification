"""Persistent environmental observations for Forest Guard."""
import argparse
import json
import sqlite3
import time
from pathlib import Path
from datetime import datetime, timezone

try:
    from .weather_context import fetch_weather
except ImportError:
    from weather_context import fetch_weather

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
    db.commit()

def store_snapshot(db, sensor_id, snapshot):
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
    return status

def collect(db, sensor_id, latitude, longitude):
    try:
        snapshot = fetch_weather(latitude, longitude)
        status = store_snapshot(db, sensor_id, snapshot)
        print(json.dumps({"status":status,"sensor_id":sensor_id,**snapshot}, ensure_ascii=False), flush=True)
        return True
    except (OSError, ValueError, KeyError, TypeError) as exc:
        with db:
            db.execute("INSERT INTO collection_events(sensor_id,event_utc,status,detail) VALUES (?,?,?,?)",
                       (sensor_id, utc_now(), "UNAVAILABLE", str(exc)))
        print(json.dumps({"sensor_id":sensor_id,"status":"UNAVAILABLE","error":str(exc)}, ensure_ascii=False), flush=True)
        return False

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path(__file__).resolve().parent / "data" / "environment.sqlite3")
    parser.add_argument("--sensor-id", default="S1")
    parser.add_argument("--latitude", type=float, required=True)
    parser.add_argument("--longitude", type=float, required=True)
    parser.add_argument("--interval", type=int, default=900, help="Collection interval in seconds")
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    if args.interval < 60:
        parser.error("--interval must be at least 60 seconds")
    if not (-90 <= args.latitude <= 90 and -180 <= args.longitude <= 180):
        parser.error("Invalid coordinates")
    args.db.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(args.db, timeout=15) as db:
        db.execute("PRAGMA journal_mode=WAL")
        initialize(db)
        print("Database:", args.db.resolve(), flush=True)
        try:
            while True:
                ok = collect(db, args.sensor_id, args.latitude, args.longitude)
                if args.once:
                    return 0 if ok else 1
                time.sleep(args.interval)
        except KeyboardInterrupt:
            print("Collector stopped.", flush=True)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
