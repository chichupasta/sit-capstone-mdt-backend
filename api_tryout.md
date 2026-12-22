# API

**API Key**: Ofpks1jxUHfZdRFKL1wWSVag4XGtaduTle7rWqnEOW0

#### Check for static layer for the traffic grid
```
.venv\Scripts\python -m scripts.export_static_layers
.venv\Scripts\python -m scripts.check_static_layers
```

### Vessel Trajectory Prediction

#### /vessel/history

```
{
  "startTimestamp": 1672593660,
  "endTimestamp": 1672593660,
  "limit": 10000,
  "minLat": 1.1462,
  "maxLat": 1.50,
  "minLon": 103.55,
  "maxLon": 104.10,
  "vesselTypes": null,
  "additionalProp1": {}
}
```

#### /vessel/trajectory

```
{
  "vesselID": "9306859",
  "currentTimestamp": 1672593660,
  "limit": 60,
  "minutesAhead": [5, 10, 15],
  "history": [],
  "includeFuture": true,
  "requestId": "string",
  "additionalProp1": {}
}
```

#### /vessel/trajectory-tcn

```
{
  "vesselID": "9306859",
  "currentTimestamp": 1672593660,
  "limit": 60,
  "minutesAhead": [5, 10, 15],
  "history": [],
  "includeFuture": true,
  "requestId": "string",
  "additionalProp1": {}
}
```

#### /vessel/predict

```
{
  "vesselID": "9306859",
  "currentTimestamp": 1672593660,
  "limit": 60,
  "minutesAhead": [5, 10, 15],
  "history": [],
  "includeFuture": true,
  "requestId": "string",
  "model": "xgb",
  "additionalProp1": {}
}
```

#### Troubleshooting

- `ModuleNotFoundError`: A source file is missing from the folder, or a package needs installing
- Model file not found: `models/` folder layout or `MODEL_VERSION` does not match
- Works on server but timesout elsewhere: Firewall, Public network profile, or guest WI-FI isolating devices
- Connection refused: Server not running, or started with `127.0.0.1`
- 401: `X-API-Key` missing or different from `.env`
- 422 (TCN endpoint): Not eough continuous ping history for the vessel at that point of time
- 500: Read the server console for the full error

