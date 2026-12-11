# Internet context prototype

Read-only weather acquisition using Open-Meteo HTTPS API (Python standard library). No API key for the public non-commercial endpoint; consult provider terms for other use.

Run:
```powershell
python app/context/weather_context.py --sensor-id S1 --latitude 45.7461668 --longitude 21.2293566
```

The program records modelled weather, timestamp, units and location, validates freshness, and reports illustrative environmental flags. It does not modify classifier scores, infer calibrated fire probability, approve flights, or send aircraft commands. If data are unavailable, it explicitly reports UNAVAILABLE. Internet calls have a timeout.

Target role: automatically refresh location-linked environmental context during persistent monitoring and record it in the environmental database. Routine context acquisition does not require manual review; unavailable or stale data are recorded as unknown, with exceptional faults escalated when necessary. This module is read-only and does not authorise aircraft operations.

Next: bind images and sensor events to UTC capture times and verified coordinates; ingest local sensor data and EFFIS/FIRMS history; validate fusion on independent events. The weather service is not an on-site measurement. Historic fire absence is not evidence that no fire occurred.

Sources:
- https://open-meteo.com/en/docs
- https://forest-fire.emergency.copernicus.eu/about-effis/technical-background/fire-danger-forecast
- https://firms2.modaps.eosdis.nasa.gov/api/
- https://www.easa.europa.eu/en/the-agency/faqs/drones-uas

Prototype only; live endpoint and Windows integration remain to be tested on the user's machine.
