"""
TEST ONLY. Pretends to be your other backend: serves pings from your existing
PostgreSQL in the "other backend" format and receives predictions.
"""
from collections import deque
from datetime    import datetime, timezone

from fastapi     import FastAPI, Query, Request

from app.projects.vessel_prediction                          import constants
from app.projects.vessel_prediction.repositories.history_sql import VesselHistoryQuery
from app.projects.vessel_prediction.repositories.http        import FIELD_MAP
from app.projects.vessel_prediction.repositories.pings_sql   import VesselTrajectoryPredictionQuery

app = FastAPI()
pings_db, history_db = VesselTrajectoryPredictionQuery(), VesselHistoryQuery()
received = deque(maxlen=20)


def epoch(iso):
    t = datetime.fromisoformat(iso)
    return (t if t.tzinfo else t.replace(tzinfo=timezone.utc)).timestamp()


@app.get("/pings/history")
def history(vessel_id: str, until: float, limit: int = 60):
    rows = pings_db.query_vessel_ping_history(
        {"vesselID": vessel_id, "currentTimestamp": until, "limit": limit})
    return {"pings": [{**{t: r[o] for o, t in FIELD_MAP.items()},
                       "ts": epoch(r[constants.AIS.TIMESTAMP_COL])} for r in rows]}


@app.get("/pings/future")
def future(vessel_id: str, start: float = Query(alias="from")):
    A = constants.AIS
    rows = pings_db.query_vessel_ping_future({"vesselID": vessel_id, "currentTimestamp": start})
    return {"pings": [{"lat": r[A.LAT_COL], "lon": r[A.LON_COL], "sog": r[A.SOG_COL],
                       "cog": r[A.COG_COL], "ts": r[A.EPOCH_COL]} for r in rows]}


@app.get("/vessels/history")
def vessels(start: float, end: float, limit: int = 10000,
            min_lat: float = None, max_lat: float = None,
            min_lon: float = None, max_lon: float = None,
            types: list[str] = Query(None)):
    req = {"startTimestamp": start, "endTimestamp": end, "limit": limit, "vesselTypes": types}
    if min_lat is not None:
        req.update(minLat=min_lat, maxLat=max_lat, minLon=min_lon, maxLon=max_lon)
    names = {"name": "vesselName", "callsign": "callSign", "imo": "imoNumber",
             "mmsi": "mmsiNumber", "flag": "flag", "type": "vesselType", "length": "vesselLength",
             "gross": "grossTonnage", "sog": "speed", "cog": "course", "hog": "heading",
             "lat": "latitudeDegrees", "lon": "longitudeDegrees", "ts": "epochTime",
             "vessel_id": "vesselId"}
    return {"pings": [{t: v[o] for t, o in names.items()}
                      for v in history_db.query_vessel_history(req)]}


@app.post("/predictions")
async def receive(request: Request):
    received.append(await request.json())
    return {"ok": True}


@app.get("/predictions")
def show():
    return list(received)
