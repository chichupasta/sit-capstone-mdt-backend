# SIT Capstone Backend

- [SIT Capstone Backend](#sit-capstone-backend)
  - [Basic requirements](#basic-requirements)
  - [Adding a new project](#adding-a-new-project)
  - [Docker](#docker)
    - [Docker Commands](#docker-commands)
      - [Check docker version](#check-docker-version)
      - [Build the docker image and run it](#build-the-docker-image-and-run-it)
      - [List status of status containers managed by the current Docker Compose Project](#list-status-of-status-containers-managed-by-the-current-docker-compose-project)
      - [Monitoring Docker Compose logs](#monitoring-docker-compose-logs)
      - [See running images](#see-running-images)
      - [Export docker image](#export-docker-image)
      - [Restore docker image](#restore-docker-image)
  - [Network](#network)
    - [Network Commands](#network-commands)
      - [Check your network profile](#check-your-network-profile)
      - [Set trusted network should be set to Private](#set-trusted-network-should-be-set-to-private)
      - [Test connectivity from another PC](#test-connectivity-from-another-pc)
      - [Check IPv4 address](#check-ipv4-address)
  - [API](#api)
    - [Vessel Trajectory Prediction (vessel\_prediction)](#vessel-trajectory-prediction-vessel_prediction)
      - [Check for static layer for the traffic grid (vessel\_prediction)](#check-for-static-layer-for-the-traffic-grid-vessel_prediction)
      - [Check for local database vessel history (vessel\_prediction)](#check-for-local-database-vessel-history-vessel_prediction)
    - [Vessel Trajectory Prediction](#vessel-trajectory-prediction)
      - [/vessel/history](#vesselhistory)
      - [/vessel/trajectory](#vesseltrajectory)
      - [/vessel/trajectory-tcn](#vesseltrajectory-tcn)
      - [/vessel/predict](#vesselpredict)
      - [Troubleshooting](#troubleshooting)

## Basic requirements

- **Python >=3.12, 64 bit**, needed by `xgboost >= 3.4.1`
- **Microsoft Visual C++ Redistributable (x64)**, needed by XGBoost on Windows

## Adding a new project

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

## Docker

**Docker Image**: The packaged blueprint containing Python, dependencies and your application code.

**Docker Container**: An instance created from the created image. This is what was started and stopped in Docker Desktop.

**Docker Volumes/Mounted Folders**: Where persistent data and external files can live, independently of the container.

**Dockerfile**: Builds the image: `Python 3.12`, `CPU PyTorch`, the libraries, then `/app` and `/scripts`. `.env` and `models/` are not baked in.

**docker-compose.yml**: Runs it as a service api on port `8000`, with `.env`, the mounted models folder and a health check.

**docker-compose.twin.yml**: Test stack with a mock data backend (Part 2).

**.dockerignore**: Keeps `.env`, `.venv`, `models/` and tests out of the image.

### Docker Commands

#### Check docker version
`docker --version` and `docker compose --version`

#### Build the docker image and run it
`docker compose up -d --build`

#### List status of status containers managed by the current Docker Compose Project
`docker compose ps`

#### Monitoring Docker Compose logs
`docker compose logs -f api`

| To do this | Run |
| --- | --- |
| Start | docker compose up -d |
| Stop | docker compose down |
| Check status | docker compose ps |
| Follow the log | docker compose logs -f api |
| After editing .env | docker compose up -d (restart does not re-read .env) |
| After editing code in app/ or requirements/ | docker compose up -d --build |
| After adding or replacing a model file | docker compose restart api (no rebuild) |
| Look inside the container | docker compose exec api ls /app/models/vessel_prediction |

#### See running images
`docker images`

#### Export docker image
`docker save -o vessel-api-backup.tar YOUR_IMAGE_NAME`

#### Restore docker image
`docker load -i vessel-api-backup.tar`

## Network

### Network Commands

#### Check your network profile
`Get-NetConnectionProfile`

#### Set trusted network should be set to Private
`New-NetFirewallRule -DisplayName "Vessel API" -Direction Inbound -Protocol TCP -LocalPort 8000 -Action Allow -Profile Private`

#### Test connectivity from another PC
`Test-NetConnection YOUR_IPv4_ADDRESS -Port 8000`

#### Check IPv4 address
`ipconfig`

## API

### Vessel Trajectory Prediction (vessel_prediction)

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
