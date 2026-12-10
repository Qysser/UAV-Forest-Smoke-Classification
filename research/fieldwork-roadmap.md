# Ground-station integration roadmap

**Abdul Mohaimen Raad** · [Project home](../README.md) · [Classifier development](../DEVELOPMENT.md)

The desktop classifier is the course demo. The [flight platform](https://github.com/Qysser/Forest-Monitor-Ground-Air) handles aircraft readiness, battery, flight and return. The mission manager is the planned link between inspection requests, weather, the images and the report.

```mermaid
flowchart TD
    A["Sensor event or scheduled survey"] --> B["Mission manager checks forecast at launch and target"]
    C["Ground station checks aircraft and battery"] --> D{"Both checks pass?"}
    B --> D
    D -->|No| E["Defer and log the reason"]
    D -->|Yes| F["Operator confirms and flight platform runs the mission"]
    F --> G["Receive photos and measurements"]
    G --> H["Classify, flag for review or save the result"]
    H --> I["Store the mission record and map observations"]
```

- **Repeated readings.** The first detection opens a case. Later reports from the same sensor stay in that case while waiting for the flight, during the flight and during a configurable three-hour window after a completed inspection and landing. A flight that cannot verify the site leaves the case open for review. The first report after the window opens a linked priority case. After the follow-up, visible smoke produces a possible-fire alert. An inconclusive or clear result on the follow-up requests operator review.
- **Evidence and archive.** Save times, locations, original images, sensor readings, available weather, predictions and the operator's outcome. An available image can be processed locally while optional context is missing. In the annual map, distinguish surveyed areas from areas without observations and report which air-quality variables were actually measured.
