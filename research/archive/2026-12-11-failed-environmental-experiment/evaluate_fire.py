"""Reconstructed research comparison; regional aggregate, not operational forecast."""
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path.home() / "Desktop/FOREST_GUARD"
OUT = ROOT / "02_Environmental_AI"
def detection_dates():
    fire = pd.read_csv(ROOT/"03_Historical_Datasets/Fire/FIRMS_Romania.csv")
    fire.columns = fire.columns.str.lower()
    lat,lon = np.radians(fire.latitude),np.radians(fire.longitude)
    lat0,lon0 = np.radians(45.771),np.radians(21.258)
    a = np.sin((lat-lat0)/2)**2 + np.cos(lat0)*np.cos(lat)*np.sin((lon-lon0)/2)**2
    distance = 6371*2*np.arcsin(np.sqrt(np.clip(a,0,1)))
    fire = fire.loc[(distance<=20)&(fire["type"]==0)&fire.confidence.astype(str).str.lower().isin(["n","h","nominal","high"])]
    stamp = pd.to_datetime(fire.acq_date.astype(str)+" "+fire.acq_time.astype(str).str.zfill(4),format="%Y-%m-%d %H%M",utc=True)
    return stamp.dt.tz_convert("Europe/Bucharest").dt.tz_localize(None).dt.normalize()
if __name__ == "__main__":
    data = pd.read_csv(OUT/"environmental_results.csv",parse_dates=["date"])
    test = data.loc[data.date.between("2024-01-01","2025-12-31")].dropna(subset=["anomaly"]).copy()
    test["hotspot_detected"] = test.date.isin(detection_dates())
    print(test.groupby("anomaly").hotspot_detected.agg(["count","sum","mean"]))
    test.to_csv(OUT/"fire_evaluation.csv",index=False)
