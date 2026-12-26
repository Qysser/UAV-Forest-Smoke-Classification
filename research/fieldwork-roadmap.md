# Future work for the forest ground station

The long-term objective is persistent autonomous environmental monitoring: automatic observation collection, analysis, environmental database updates and context refresh, with intervention limited to exceptional conditions. The practical research question is whether this approach improves the continuity and quality of environmental knowledge while reducing routine manual work.

| Idea | First experiment | What to record |
|---|---|---|
| Historical fires, temperature and humidity | Compare past fire locations with timestamped airborne temperature and humidity readings. Start with European burned-area observations from [EFFIS](https://forest-fire.emergency.copernicus.eu/about-effis/technical-background/rapid-damage-assessment). | Location, time, sensor readings, source and confirmed outcome. |
| Periodic surveys and weather | In a simulation, compare a scheduled survey with a sensor-triggered recommendation. Record forecast weather, environmental conditions and operational availability. | Observation source, forecast time, freshness, constraints and defer reason. |
| Battery and return reserve | Estimate the charge needed for travel, observation and return. Compare estimated consumption with measured consumption on recorded flights before using the estimate in a recommendation. [ArduPilot battery monitoring](https://ardupilot.org/copter/docs/failsafe-battery.html) | Starting charge, current, duration, consumed mAh, reserve and estimation error. |
| Image analysis and archive | Automatically link each image to its observation event, sensor readings, model version, prediction, location and time; update the environmental database. Store predictions separately from reference labels. | Photo ID, event ID, timestamp, location, model answer, uncertainty and provenance. |

| Persistent data collection | Compare automatic database updates and context refresh against manual workflows using recorded or simulated observation streams. | Data completeness, freshness, duplicate rate, uptime and exception frequency. |
| Exception-based intervention | Evaluate whether routine observations can be processed automatically while reliably identifying exceptional events requiring escalation. | Fire notifications, maintenance flags, unresolved cases and manual interventions per monitoring period. |

[Ground-station development repository](https://github.com/Qysser/Forest-Monitor-Ground-Air)

## Research roadmap — 2026-12-26 (planned, not implemented)

**Decision:** freeze the deployed visual model and production desktop while completing the course evaluation and presentation. No new training, arbitrary fusion weights, operational fire-risk claims, or additional application installation. Validate existing candidates before extending them.

### Research directions

| Planned topic | Purpose and first measurable milestone |
|---|---|
| Late Fusion / Decision Fusion — Multimodal AI | Keep the frozen visual classifier independent; attach weather and historical thermal context to each observation with explicit provenance and missing-data states. Compare advisory-only output and a separately validated review policy against the same visual baseline. |
| Google Coral — Machine Learning Accelerator | Separate embedded-deployment study: assess a compatible host and Edge TPU runtime, convert a copy to full-integer TFLite and check compiler/operator compatibility. Benchmark CPU versus accelerator using the same inputs: accuracy, latency distribution, memory, energy and model footprint. No purchase, hardware support or acceleration is assumed. |
| Multimodal Information Fusion for UAV-Based Forest Fire Detection and Environmental Monitoring | Proposed future paper: test whether location/time-aligned context improves false-alarm triage at a predeclared smoke-recall constraint on unseen events. Context-only usefulness and detection improvement are distinct outcomes; combining sources alone is not research novelty. |

### Existing evidence and limits

- [Visual evaluation](evidence/2026-12-11/README.md): E04 exploratory accuracy 87.43% on 5,808 photos (335 false alarms, 395 missed smoke). Test collections share 1,664 exact image hashes; historical training overlap is unresolved. Selection on these data is not independent validation. The integrated desktop's D+Joint consensus policy is a different baseline; pin the actual deployed release, checkpoint hashes and policy before comparison.
- [Closed environmental experiment](https://github.com/Qysser/UAV-Forest-Smoke-Classification/blob/archive/failed-environmental-experiment/research/archive/2026-12-11-failed-environmental-experiment/README.md): weather retrieval worked, but daily anomaly detection and next-day thermal-event prediction did not establish smoke-classification improvement. Random Forest recall 7.14%, precision 4.76%, F1 5.71%; accuracy 90.97% versus 96.17% always-negative. Missing weather variables and rare positives also limit interpretation. Do not revive the failed model or use its score to veto smoke.
- [Image-context candidate 1.5.1](https://github.com/Qysser/Forest-Monitor-Ground-Air/tree/feature/image-context-v1.5.1): already contains EXIF/sidecar/manual provenance, original image preservation, cached weather matching (provisional 30 minutes/1 km), local FIRMS CSV lookup (30 days/10 km) and fallback when context is unavailable. These are candidate features, not validated production fusion. Reuse them; real archive, historical weather backfill and Windows verification remain pending.
- Historical FIRMS request 43677: Suomi VIIRS C2, Romania, 2013-01-01–2026-12-11; previous experiment selected a 20 km radius from ANM station 15247, type 0, nominal/high confidence. Raw CSV and actual geographic/time extent have not been independently inspected in this review. A hotspot is not a confirmed individual forest fire, and no detection does not prove absence.

### Minimal architecture

```mermaid
flowchart TD
    A[Photo and capture metadata] --> V[Frozen visual classifier]
    A --> W[Weather at capture location and time]
    A --> H[Historical thermal detections before capture]
    V --> R[Independent observation report]
    W --> R
    H --> R
    R --> P[Experimental review policy only after validation]
    R --> D[Archive with provenance and missing-data flags]
```

- Vision produces its existing label, model score (not a calibrated probability) and version. Do not overwrite it. Weather/history are advisory at first; no absence of hotspots, rain or low temperature can cancel a visual alert. Uncertain observations remain eligible for human review.
- Use explicit coordinates and actual capture UTC with timezone; current-time mode only when the image really is current. Do not replace capture time with import time or assume a ground sensor's position is the camera's. Record retrieval time, source, resolution, forecast/reanalysis distinction and matching offsets. Missing or stale context is unknown, not zero risk.
- Weather: reuse stored observations or request only capture-relevant hourly temperature, humidity, wind and precipitation through a suitable source. Historical reanalysis is estimated regional weather, not an airborne observation. No new weather ML model is needed.
- FIRMS: inventory local CSV first (hash, extent, dates, source/product, missing/invalid rows, overlap with study region); aggregate prior-only detections, time since latest and nearest distance. Validate spatial and temporal windows and coverage; do not treat future detections or retrospective availability as operational evidence. EFFIS burned-area history is a different data product.

### Stage gates (no production changes before evidence)

1. Document and demonstrate the current local vision and independently evidenced aircraft/camera functions; freeze software/model hashes. Report current limitations at the course presentation.
2. Inventory the actual local FIRMS CSV and obtain a small feasibility cohort (e.g. 20–50 known-time/location, independently labelled observations including smoke, fog/cloud/steam and clear cases). Check genuine capture metadata, source completeness and archive coverage. If pairing fails, stop fusion-performance work and collect suitable data.
3. On the existing feature branch, validate sources independently with real records, cache misses, network loss, historical/current time and timezone boundaries, out-of-region data, corrupt/missing metadata. Preserve production and never modify raw records. Advisory report only; no accuracy improvement claim.
4. Pre-register target and metrics. Use event/site/time-grouped train/validation/test separation and deduplication including historical training sources. Compare frozen vision alone, vision + weather, vision + history and both. Preserve a final untouched test set; choose review thresholds on validation alone, never arbitrary modality weights. Assess false-alarm and missed-smoke rates, recall, precision, F1, balanced accuracy, human-review coverage and latency; report uncertainty by event and missing-context subgroup. Compare false alarms at a predeclared acceptable recall/coverage. If context is helpful only for interpretation, report that rather than claiming improved detection.
5. Advance to production only after a reproducible benefit, independent evaluation and Windows regression/rollback checks. Treat fire presence and flight safety as distinct from smoke-image classification. A no-benefit result is a valid stopping outcome.

### Initial references (not a completed novelty review)

- [Forest fire detection and sensor fusion review](https://doi.org/10.3390/s26051609)
- [NASA FIRMS VIIRS documentation](https://forum.earthdata.nasa.gov/viewtopic.php?t=5189) and [missed-detection caveats](https://forum.earthdata.nasa.gov/viewtopic.php?t=5178)
- [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api)
- [Coral USB Accelerator datasheet](https://www.coral.ai/static/files/Coral-USB-Accelerator-datasheet.pdf)

