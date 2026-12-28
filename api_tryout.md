# Basic requirements

- **Python >=3.12, 64 bit**, needed by `xgboost >= 3.4.1`
- **Microsoft Visual C++ Redistributable (x64)**, needed by XGBoost on Windows

# Adding a new project

1. Open powershell in the root of the backend folder
2. Run this command: 
   ```
   python scripts/new_project.py your_project_name
   ```
4. Project will be created at `app/projects/your_project_name` directory from `_template`
5. Move exisiting script files into newly created folders within the new project's folder or leave it at the root.
6. Add project name into `config.py` file located at `app/core`:
   ```
   enabled_projects: str = "vessel_prediction,your_project_name" # comma separated folder names in app/projects
   ```

# API

## Vessel Trajectory Prediction (vessel_prediction)

**API Key**: CONFIDENTIAL

#### Check for static layer for the traffic grid (vessel_prediction)
```
.venv\Scripts\python -m scripts.export_static_layers
.venv\Scripts\python -m scripts.check_static_layers
```

#### Check for local database vessel history (vessel_prediction)
```
.venv\Scripts\python -m scripts.export_pings --start "2023-01-01 00:00:00" --end "2023-01-02 00:00:00"
.venv\Scripts\python -m scripts.check_file_source models/vessel_prediction/data/pings.parquet Asia/Kuala_Lumpur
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

