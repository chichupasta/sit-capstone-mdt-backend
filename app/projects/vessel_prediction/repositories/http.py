"""
Gets ping data from another backend instead of the local AIS table.
Returns the SAME dicts as the SQL repositories, so the prediction code is unchanged.
When the real backend is known, edit only FIELD_MAP, the paths and the parameters here.
"""
import math
from datetime import datetime, timezone
from functools import lru_cache

import httpx

from app.core.errors import UpstreamError, UpstreamTimeout
from app.projects.vessel_prediction import constants
from app.projects.vessel_prediction.config import get_vessel_settings
# from .history_sql import VesselHistoryQuery
# from .pings_sql import VesselTrajectoryPredictionQuery

A = constants.AIS
# our column name -> field name used by the other backend
FIELD_MAP = {
    A.NAME_COL: "name", A.CALLSIGN_COL: "callsign", A.IMO_COL: "imo",       A.MMSI_COL: "mmsi",
    A.FLAG_COL: "flag", A.TYPE_COL: "type",         A.LENGTH_COL: "length", A.GROSS_COL: "gross",
    A.SOG_COL: "sog",   A.SOW_COL: "sow",           A.COG_COL: "cog",       A.COW_COL: "cow",
    A.HOG_COL: "hog",   A.HOW_COL: "how",           A.LAT_COL: "lat",       A.LON_COL: "lon",
    constants.VESSEL_KEY_COL: "vessel_id", constants.VESSEL_KEY_TYPE_COL: "vessel_key_type",
}
TEXT = {A.NAME_COL, A.CALLSIGN_COL, A.IMO_COL, A.MMSI_COL, A.FLAG_COL, A.TYPE_COL,
        constants.VESSEL_KEY_COL, constants.VESSEL_KEY_TYPE_COL}


@lru_cache
def _client() -> httpx.Client:
    s = get_vessel_settings()
    return httpx.Client(timeout=s.data_api_timeout,
                        transport=httpx.HTTPTransport(retries=2),   # retries failed connections only
                        headers={"X-API-Key": s.data_api_key})


def _get(path, params):
    try:
        res = _client().get(get_vessel_settings().data_api_url.rstrip("/") + path, params=params)
        res.raise_for_status()
        return res.json()["pings"]
    except httpx.TimeoutException:
        raise UpstreamTimeout("Data backend timed out.")
    except (httpx.HTTPError, KeyError, ValueError) as e:
        raise UpstreamError(f"Data backend request failed: {type(e).__name__}")


def _require(p):
    if any(p.get(k) is None for k in ("ts", "lat", "lon")):
        raise UpstreamError("A ping is missing ts, lat or lon.")


def _angle(value):
    """cog as the models expect it: radians."""
    value = float(value or 0)
    return math.radians(value) if get_vessel_settings().upstream_cog_degrees else value


def _to_row(p):
    _require(p)
    row = {ours: str(p.get(theirs) or "") if ours in TEXT else float(p.get(theirs) or 0)
           for ours, theirs in FIELD_MAP.items()}
    row[A.COG_COL] = _angle(p.get(FIELD_MAP[A.COG_COL]))
    row[A.TIMESTAMP_COL] = datetime.fromtimestamp(p["ts"], timezone.utc).isoformat()
    return row


# class HttpPingSource(VesselTrajectoryPredictionQuery):
class HttpPingSource:
    """
    Pings from another backend. Fairway/traffic features come from ctx.features, not from here.
    """
    # """
    # Inherits .db, which the fairway/traffic feature queries still use.
    # """

    def query_vessel_ping_history(self, request):
        now, limit = request["currentTimestamp"], int(request.get("limit", 60))
        pings = request.get("history")          # the caller may send the data itself
        if pings is None:
            pings = _get("/pings/history",
                         {"vessel_id": request["vesselID"], "until": now, "limit": limit})
        for p in pings:
            _require(p)
        pings = sorted((p for p in pings if p["ts"] <= now), key=lambda p: p["ts"])
        return [_to_row(p) for p in pings[-limit:]]

    def query_vessel_ping_future(self, request):
        if request.get("history") is not None or not request.get("includeFuture", True):
            return []
        now = request["currentTimestamp"]
        rows = []
        for p in _get("/pings/future", {"vessel_id": request["vesselID"], "from": now, "to": now + 960}):
            _require(p)
            rows.append({A.LAT_COL: float(p["lat"]), A.LON_COL: float(p["lon"]),
                         A.SOG_COL: float(p.get("sog") or 0), A.COG_COL: _angle(p.get("cog")),
                         A.EPOCH_COL: int(p["ts"])})
        return rows


# class HttpHistorySource(VesselHistoryQuery):
class HttpHistorySource:
    def query_vessel_history(self, request):
        params = {"start": request["startTimestamp"], "end": request["endTimestamp"],
                  "limit": request.get("limit", 10000)}
        for ours, theirs in (("minLat", "min_lat"), ("maxLat", "max_lat"), ("minLon", "min_lon"),
                             ("maxLon", "max_lon"), ("vesselTypes", "types")):
            if request.get(ours) is not None:
                params[theirs] = request[ours]
        out = []
        for p in _get("/vessels/history", params):
            _require(p)
            text = lambda k: str(p.get(k) or "")
            num = lambda k: float(p.get(k) or 0)
            out.append({
                "vesselName": text("name"), "callSign": text("callsign"), "imoNumber": text("imo"),
                "mmsiNumber": text("mmsi"), "flag": text("flag"), "vesselType": text("type"),
                "vesselLength": num("length"), "vesselBreadth": 0.0, "speed": num("sog"),
                "course": _angle(p.get("cog")), "heading": num("hog"), "latitudeDegrees": num("lat"),
                "longitudeDegrees": num("lon"),
                "timeStamp": datetime.fromtimestamp(p["ts"], timezone.utc).isoformat(),
                "epochTime": int(p["ts"]), "vesselId": text("vessel_id"),
                "grossTonnage": num("gross"), "netTonnage": 0.0, "deadWeight": 0.0,
            })
        return out
