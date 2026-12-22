# Basic requirements

- **Python >=3.12, 64 bit**, needed by `xgboost >= 3.4.1`
- **Microsoft Visual C++ Redistributable (x64)**, needed by XGBoost on Windows

# Adding a new project

1. Open powershell in the root of the backend folder
2. Run this command: `python scripts/new_project.py your_project_name`
3. Project will be created at `app/projects/your_project_name` directory from `_template`
4. Move exisiting script files into newly created folders within the new project's folder or leave it at the root.
5. Add project name into `config.py` file located at `app/core` 
   ```
   enabled_projects: str = "vessel_prediction,your_project_name" # comma separated folder names in app/projects
   ```

# API

## Vessel Trajectory Prediction (vessel_prediction)

**API Key**: CONFIDENTIAL

#### Check for static layer for the traffic grid
```
.venv\Scripts\python -m scripts.export_static_layers
.venv\Scripts\python -m scripts.check_static_layers
```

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


