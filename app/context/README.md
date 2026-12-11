# Internet context prototype

Read-only weather acquisition using Open-Meteo HTTPS API (Python standard library). No API key for the public non-commercial endpoint; consult provider terms for other use.

Run:
```powershell
python app/context/weather_context.py --sensor-id S1 --latitude 45.7461668 --longitude 21.2293566
```

The program records modelled weather, timestamp, units and location, validates freshness, and reports illustrative environmental flags. It provides environmental context independently of the visual classifier. If data are unavailable, it explicitly reports UNAVAILABLE. Internet calls have a timeout.

Target role: automatically refresh location-linked environmental context during persistent monitoring and record it in the environmental database. Routine context acquisition does not require manual review; unavailable or stale data are recorded as unknown, with exceptional faults escalated when necessary.

Next: bind images and sensor events to UTC capture times and verified coordinates; ingest local sensor data and EFFIS/FIRMS history; validate fusion on independent events. The weather service is not an on-site measurement. Historic fire absence is not evidence that no fire occurred.

Sources:
- https://open-meteo.com/en/docs
- https://forest-fire.emergency.copernicus.eu/about-effis/technical-background/fire-danger-forecast
- https://firms2.modaps.eosdis.nasa.gov/api/
- https://www.easa.europa.eu/en/the-agency/faqs/drones-uas

Prototype only; live endpoint and Windows integration remain to be tested on the user's machine.

## Persistent weather collection

The first S1 weather request succeeded on 11 December 2026 at 15:07 UTC. The returned weather timestamp was 15:00 UTC. Observed modelled conditions: 4.6 °C, 94% humidity, 0.25 mm precipitation per reported interval, 13 km/h wind, 31 km/h gusts and 100% cloud cover.

The SQLite collector stores timestamped observations and collection events. Its default interval is 900 seconds. Duplicate source observations are not inserted again; network failures are logged separately. The process collects while running. The database is local and excluded from version control.

```powershell
python app/context/weather_collector.py --latitude 45.7461668 --longitude 21.2293566 --sensor-id S1 --once
python app/context/weather_collector.py --latitude 45.7461668 --longitude 21.2293566 --sensor-id S1
```

Tests (from app/context): `python -m unittest -v test_weather_collector`. Collector integration is the next local test.
