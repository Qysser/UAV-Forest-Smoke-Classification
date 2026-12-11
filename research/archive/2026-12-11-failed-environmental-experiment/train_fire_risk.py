"""Reconstructed from reported experiment. Closed; not approved for deployment."""
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,confusion_matrix,roc_auc_score,average_precision_score,precision_recall_curve
from evaluate_fire import OUT, detection_dates

data = pd.read_csv(OUT/"environmental_results.csv",parse_dates=["date"])
features = joblib.load(OUT/"environmental_model_v1.joblib")["features"]
data["target_date"] = data.date + pd.Timedelta(days=1)
data = data.loc[data.target_date.le("2025-12-31")&data.anomaly.notna()].dropna(subset=features).copy()
data["target"] = data.target_date.isin(detection_dates()).astype(int)
train = data.loc[data.target_date.dt.year<=2021]
val = data.loc[data.target_date.dt.year.isin([2022,2023])]
test = data.loc[data.target_date.dt.year.isin([2024,2025])]
for part in (train,val,test):
    assert part.target.nunique()==2
model = RandomForestClassifier(n_estimators=500,max_depth=8,min_samples_leaf=10,class_weight="balanced_subsample",random_state=42,n_jobs=-1)
model.fit(train[features],train.target)
p,r,t = precision_recall_curve(val.target,model.predict_proba(val[features])[:,1])
threshold = float(t[np.argmax(2*p[:-1]*r[:-1]/np.maximum(p[:-1]+r[:-1],1e-12))])
prob = model.predict_proba(test[features])[:,1]
pred = (prob>=threshold).astype(int)
y = test.target
monthly = train.groupby(train.target_date.dt.month).target.mean()
baseline = test.target_date.dt.month.map(monthly).fillna(train.target.mean())
print("THRESHOLD",threshold,"ACCURACY",accuracy_score(y,pred),"PRECISION",precision_score(y,pred,zero_division=0),"RECALL",recall_score(y,pred),"F1",f1_score(y,pred),"ROC AUC",roc_auc_score(y,prob),"AP",average_precision_score(y,prob),"SEASONAL AP",average_precision_score(y,baseline))
print(confusion_matrix(y,pred,labels=[0,1]))
result = test.copy()
result["risk_score"],result["prediction"] = prob,pred
result.to_csv(OUT/"fire_risk_test_results.csv",index=False)
pd.Series(model.feature_importances_,index=features).sort_values(ascending=False).to_csv(OUT/"fire_risk_feature_importance.csv")
joblib.dump({"model":model,"features":features,"threshold":threshold,"target":"next_day_satellite_detection","training_end":"2021-12-31","calibrated":False},OUT/"fire_risk_model_v1.joblib")
