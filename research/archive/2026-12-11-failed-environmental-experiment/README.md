# Failed experiment — تجربة فاشلة
**Status: CLOSED — no further development for the SVS-AI course project.**

## Research objective
Exploratory environmental models for Timisoara: (1) unsupervised weather anomaly detection; (2) supervised next-day satellite thermal detection. Neither was shown to improve image smoke classification. Do not deploy the supervised model or use weather to override visual classifications.

## Evidence reported by the student's PowerShell runs (11 December 2026)
- ANM station 15247: 38,513 daily records, 1921-06-01 to 2026-12-10; 4,748 days in 2013–2025; six selected variables had no blank values; QC=0: 4,689, QC=32: 59.
- ERA5-Land: 5,114 days, 2012–2025, at 45.771 N, 21.258 E. Four requested daily series were entirely missing (solar radiation, ET0, precipitation, cloud cover); precipitation accumulations instead used ANM. QC nonzero and incomplete rolling windows excluded conservatively. QC=32 interpretation not established.
- NASA FIRMS request 43677, suomi-viirs-c2, Romania, 2013-01-01–2026-12-11. Study filter: 20 km radius from station, type 0, nominal/high confidence, local dates Europe/Bucharest. Thermal detections are proxies, not confirmed individual forest fires. No detection is not proof of no fire.
- Isolation Forest: 300 trees, contamination 0.05, seed 42, 12 features; monthly training medians subtracted. Training 3,199, validation 730, test 731, excluded 88. 38 anomalous test days. Saved checkpoint reloaded and scored three historical examples: 2024-09-15 0.6314, 2025-06-26 0.5615, 2024-09-03 0.5551; threshold 0.5275. All unusual. Latest reported observation 2026-12-04 score 0.5149, normal; not real-time.
- Random Forest: 500 trees, max_depth 8, min_samples_leaf 10, balanced_subsample, seed 42; threshold chosen on validation by F1, 0.6452. Target next-day satellite detection; training 3,198 days (270 positives), validation 730 (20 positives), test 731 (28 positives). Test ROC-AUC 0.669, AP 0.0655, seasonal baseline AP 0.0603, prevalence 0.0383. Accuracy 90.97%, precision 4.76%, recall 7.14%, F1 5.71%.
- Isolation Forest comparison used SAME-DAY detection; Random Forest used NEXT-DAY detection. Same test totals but different temporal objectives, not a head-to-head predictive comparison. Each captured only 2 of 28 detected days. Always-negative baseline accuracy 96.17%. Neither is fit for operational fire prediction.
- Desktop V1.4.0 integrates context display and history, not learned multimodal smoke classification. UI confirmed by student screenshots. On a fog-like forest image both visual heads reported smoke (~60.17% mean); true label unverified. No evidence that contextual display improved image accuracy.

## Data sources
- [ANM station CSV](https://opendata.geo.meteoromania.ro/data/stations/by_station/0-20000-0-15247.csv)
- [Open-Meteo historical API](https://open-meteo.com/en/docs/historical-weather-api)
- [NASA FIRMS archive](https://firms2.modaps.eosdis.nasa.gov/download/)
- [Desktop 1.4.0 source snapshot](https://github.com/Qysser/Forest-Monitor-Ground-Air/commit/79cfa375b608c6184ee356e9ec4cf650f6900c31)

This archive records the reported runs and reconstructed training/evaluation source from the session. Local raw weather files, full per-day output CSVs, original PowerShell logs and binary joblib checkpoints have not been uploaded here; they remain on the student's machine. Results were transcribed from the reported execution, not independently rerun. No claim of smoke-classification improvement. Archive closed.
