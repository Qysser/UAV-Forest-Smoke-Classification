"""Read-only weather context for Forest Guard. No flight-control commands."""
import argparse
import json
import math
from datetime import datetime, timezone
from urllib.parse import urlencode
from urllib.request import urlopen

FIELDS = ("temperature_2m","relative_humidity_2m","precipitation","rain",
          "weather_code","wind_speed_10m","wind_gusts_10m","wind_direction_10m",
          "cloud_cover")
def fetch_weather(latitude, longitude, timeout=15):
    if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
        raise ValueError("Invalid coordinates")
    query = urlencode({"latitude":latitude,"longitude":longitude,
        "current":",".join(FIELDS),"wind_speed_unit":"kmh","timezone":"UTC"})
    with urlopen("https://api.open-meteo.com/v1/forecast?"+query, timeout=timeout) as response:
        data=json.load(response)
    current=data["current"]
    for field in FIELDS:
        value=current.get(field)
        if not isinstance(value,(int,float)) or not math.isfinite(value):
            raise ValueError("Missing or invalid weather field: "+field)
    stamp=datetime.fromisoformat(current["time"]).replace(tzinfo=timezone.utc)
    age=(datetime.now(timezone.utc)-stamp).total_seconds()
    if not -900 <= age <= 3600:
        raise ValueError("Weather timestamp outside freshness window")
    return {"source":"Open-Meteo","requested_location":{"latitude":latitude,"longitude":longitude},
            "retrieved_utc":datetime.now(timezone.utc).isoformat(),
            "weather":current,"units":data.get("current_units",{})}

def context_report(snapshot):
    w=snapshot["weather"]
    notes=[]
    if w["precipitation"]>0: notes.append("Precipitation reported; does not rule out fire.")
    if w["relative_humidity_2m"]<30: notes.append("Low humidity: illustrative dry-weather flag.")
    if w["temperature_2m"]>30: notes.append("High temperature: illustrative heat flag.")
    if w["wind_gusts_10m"]>30: notes.append("Strong gusts: illustrative weather flag, not an aircraft limit.")
    return {"environmental_notes":notes,
            "fire_history_status":"NOT_CONNECTED",
            "visual_score_adjustment":"NONE — requires independent validation",
            "flight_status":"HUMAN_REVIEW_REQUIRED — no automated approval"}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--latitude",type=float,required=True)
    p.add_argument("--longitude",type=float,required=True)
    p.add_argument("--sensor-id",default="S1")
    args=p.parse_args()
    try:
        snapshot=fetch_weather(args.latitude,args.longitude)
        result={"sensor_id":args.sensor_id,"status":"AVAILABLE",**snapshot,**context_report(snapshot)}
    except (OSError,ValueError,KeyError,TypeError) as exc:
        result={"sensor_id":args.sensor_id,"status":"UNAVAILABLE","error":str(exc),
                "flight_status":"HUMAN_REVIEW_REQUIRED","visual_score_adjustment":"NONE"}
    print(json.dumps(result,indent=2,ensure_ascii=False))
if __name__=="__main__":
    main()
