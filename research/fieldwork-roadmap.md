# Future work for the forest ground station

The long-term objective is persistent autonomous environmental monitoring: automatic observation collection, analysis, environmental database updates and context refresh, with intervention limited to exceptional conditions. The practical research question is whether this approach improves the continuity and quality of environmental knowledge while reducing routine manual work. All physical survey operations remain within approved operational and safety constraints.

| Idea | First experiment | What to record |
|---|---|---|
| Historical fires, temperature and humidity | Compare past fire locations with timestamped airborne temperature and humidity readings. Start with European burned-area observations from [EFFIS](https://forest-fire.emergency.copernicus.eu/about-effis/technical-background/rapid-damage-assessment). | Location, time, sensor readings, source and confirmed outcome. |
| Periodic surveys and weather | In a simulation, compare a scheduled survey with a sensor-triggered recommendation. Record forecast weather and whether the proposed operation meets its established constraints; defer unsafe or unauthorised operations. [EASA weather guidance](https://www.easa.europa.eu/en/document-library/easy-access-rules/online-publications/easy-access-rules-unmanned-aircraft-systems?page=5) | Observation source, forecast time, freshness, constraints and defer reason. |
| Battery and return reserve | Estimate the charge needed for travel, observation and return. Compare estimated consumption with measured consumption on recorded flights before using the estimate in a recommendation. [ArduPilot battery monitoring](https://ardupilot.org/copter/docs/failsafe-battery.html) | Starting charge, current, duration, consumed mAh, reserve and estimation error. |
| Image analysis and archive | Automatically link each image to its observation event, sensor readings, model version, prediction, location and time; update the environmental database. Preserve independently verified labels when available, rather than treating predictions as ground truth. | Photo ID, event ID, timestamp, location, model answer, uncertainty and provenance. |

| Persistent data collection | Compare automatic database updates and context refresh against manual workflows using recorded or simulated observation streams. | Data completeness, freshness, duplicate rate, uptime and exception frequency. |
| Exception-based intervention | Evaluate whether routine observations can be processed automatically while reliably identifying exceptional events requiring escalation. | Fire notifications, maintenance flags, unresolved cases and manual interventions per monitoring period. |

[Ground-station development repository](https://github.com/Qysser/Forest-Monitor-Ground-Air)
