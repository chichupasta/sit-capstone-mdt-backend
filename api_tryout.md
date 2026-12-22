# API

#### API Key: Ofpks1jxUHfZdRFKL1wWSVag4XGtaduTle7rWqnEOW0

#### Check for static layer for the traffic grid
.venv\Scripts\python -m scripts.export_static_layers
.venv\Scripts\python -m scripts.check_static_layers

### Vessel Trajectory Prediction

#### /vessel/history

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

#### /vessel/trajectory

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

#### /vessel/trajectory-tcn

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

#### /vessel/predict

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


