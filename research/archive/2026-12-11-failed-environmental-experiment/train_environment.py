"""Reconstructed from the student's successful PowerShell session; not independently rerun."""
from pathlib import Path
import json
import pandas as pd
import joblib
from sklearn.ensemble import IsolationForest

ROOT = Path.home() / "Desktop/FOREST_GUARD"
WEATHER = ROOT / "03_Historical_Datasets/Weather"
OUT = ROOT / "02_Environmental_AI"
OUT.mkdir(exist_ok=True)
anm = pd.read_csv(WEATHER / "Timisoara_ANM.csv", parse_dates=["date"]).set_index("date").sort_index()
with open(WEATHER / "Timisoara_ERA5_Land.json", encoding="utf-8-sig") as f:
    raw = json.load(f)
era = pd.DataFrame(raw["daily"])
era["date"] = pd.to_datetime(era.pop("time"))
era = era.set_index("date").sort_index().dropna(axis=1, how="all")
assert era.index.is_unique and anm.index.is_unique
if era.isna().any().any():
    raise ValueError("ERA5 contains missing values")
rain = pd.to_numeric(anm["r"], errors="coerce").where(anm["qc"].eq(0))
rain = rain.where(rain.ge(0)).asfreq("D")
anm["rain_7d"] = rain.rolling(7).sum()
anm["rain_30d"] = rain.rolling(30).sum()
data = anm.join(era, how="inner").loc["2013-01-01":"2025-12-31"].copy()
features = ["ta","tn","tx","ff","p","relative_humidity_2m_mean","relative_humidity_2m_min","soil_moisture_0_to_7cm_mean","soil_moisture_7_to_28cm_mean","soil_moisture_28_to_100cm_mean","rain_7d","rain_30d"]
X = data[features].apply(pd.to_numeric)
valid = X.notna().all(axis=1) & data["qc"].eq(0)
train = valid & (data.index.year <= 2021)
validation = valid & data.index.year.isin([2022,2023])
test = valid & data.index.year.isin([2024,2025])
baseline = X.loc[train].groupby(X.loc[train].index.month).median()
adjusted = X - baseline.reindex(X.index.month).to_numpy()
model = IsolationForest(n_estimators=300, contamination=0.05, random_state=42, n_jobs=-1)
model.fit(adjusted.loc[train])
data.loc[valid,"anomaly_score"] = -model.score_samples(adjusted.loc[valid])
data.loc[valid,"anomaly"] = (model.predict(adjusted.loc[valid]) == -1).astype(int)
joblib.dump({"model":model,"features":features,"seasonal_baseline":baseline,"training_end":"2021-12-31"}, OUT/"environmental_model_v1.joblib")
data.to_csv(OUT/"environmental_results.csv")
print("TRAINING",train.sum(),"VALIDATION",validation.sum(),"TEST",test.sum(),"EXCLUDED",(~valid).sum(),"TEST ANOMALIES",data.loc[test,"anomaly"].sum())
