# Future work for the forest ground station

These are ideas to revisit after the personal-photo experiments. The practical question is whether prioritising survey locations yields more independently confirmed smoke observations per flight hour than a fixed patrol schedule.

| Idea | First experiment | What to record |
|---|---|---|
| Historical fires, temperature and humidity | Compare past fire locations with timestamped airborne temperature and humidity readings. Start with European burned-area observations from [EFFIS](https://forest-fire.emergency.copernicus.eu/about-effis/technical-background/rapid-damage-assessment). | Location, time, sensor readings, source and confirmed outcome. |
| Periodic surveys and weather | In a simulation, compare a scheduled survey with a sensor-triggered recommendation. Show forecast wind and gusts through the proposed mission, operating limits and the operator's decision. [EASA weather guidance](https://www.easa.europa.eu/en/document-library/easy-access-rules/online-publications/easy-access-rules-unmanned-aircraft-systems?page=5) | Trigger, forecast time, planned duration and reason to proceed or defer. |
| Battery and return reserve | Estimate the charge needed for travel, observation and return. Compare estimated consumption with measured consumption on recorded flights before using the estimate in a recommendation. [ArduPilot battery monitoring](https://ardupilot.org/copter/docs/failsafe-battery.html) | Starting charge, current, duration, consumed mAh, reserve and estimation error. |
| Image analysis and archive | Link each image to its mission, sensor observations, model version, prediction and the operator's verified label. Use reviewed events to evaluate later classifiers. | Photo ID, mission ID, timestamp, location, model answer and reviewed answer. |

[Ground-station development repository](https://github.com/Qysser/Forest-Monitor-Ground-Air)
