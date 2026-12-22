"""
File-based replacement for the two PostGIS lookups (gis_data.traffic_grid and gis_data.fairways).
lookup() returns the same dict as ekf.fetch_fairway_and_traffic_features_single().
Create the file once with:  python -m scripts.export_static_layers
"""
import gzip
import json
import math
from contextlib import contextmanager
from pathlib import Path

from pyproj import Geod, Transformer
from shapely import from_wkb
from shapely.geometry import Point
from shapely.ops import nearest_points, transform
from shapely.strtree import STRtree

from app.projects.vessel_prediction import constants

P = constants.POSTGRESQL
GRID_EPSG = 32647       # same CRS as traffic_grid.cell_geom
METRIC_EPSG = 32648     # UTM zone around Singapore, only used to find the closest fairway


def _float(value, default=None):
    return default if value is None else float(value)


class StaticLayers:
    def __init__(self, path: Path):
        if not path.is_file():
            raise FileNotFoundError(f"Static layer file not found: {path}")
        with gzip.open(path, "rt", encoding="utf-8") as f:
            data = json.load(f)

        self._to_grid = Transformer.from_crs(4326, GRID_EPSG, always_xy=True)
        self._to_metric = Transformer.from_crs(4326, METRIC_EPSG, always_xy=True)
        self._to_lonlat = Transformer.from_crs(METRIC_EPSG, 4326, always_xy=True)
        self._geod = Geod(ellps="WGS84")

        self._cells = data["traffic_grid"]
        self._cell_tree = STRtree([from_wkb(c["wkb"]) for c in self._cells])
        self._names = [f["name"] for f in data["fairways"]]
        self._fairways = [transform(self._to_metric.transform, from_wkb(f["wkb"]))
                          for f in data["fairways"]]
        self._fairway_tree = STRtree(self._fairways)

    @contextmanager
    def cursor(self):
        """Same shape as Database.cursor(), so the service code works with either."""
        yield None, self

    def _fairway(self, lat, lon):
        point = Point(*self._to_metric.transform(lon, lat))
        i = int(self._fairway_tree.nearest(point))
        closest, _ = nearest_points(self._fairways[i], point)
        if closest.distance(point) == 0:
            return self._names[i], 0.0
        c_lon, c_lat = self._to_lonlat.transform(closest.x, closest.y)
        metres = self._geod.inv(lon, lat, c_lon, c_lat)[2]
        return self._names[i], round(metres, 5)

    def lookup(self, lat, lon) -> dict:
        lat, lon = float(lat), float(lon)
        name, distance = self._fairway(lat, lon)

        hits = self._cell_tree.query(Point(*self._to_grid.transform(lon, lat)), predicate="within")
        cell = self._cells[int(hits[0])] if len(hits) else {}

        sin_h, cos_h = cell.get("sin_hdg"), cell.get("cos_hdg")
        heading = None
        if sin_h is not None and cos_h is not None:
            heading = math.atan2(sin_h, cos_h)
            if heading < 0:
                heading += 2 * math.pi
        pings = cell.get("ping_count")

        return {
            P.NEAREST_FAIRWAY_COL: name or "UNKNOWN",
            P.DIST_FAIRWAY_COL: distance,
            P.TYPICAL_HEADING: heading,
            P.HEADING_CONSISTENCY_COL: _float(cell.get("heading_consistency"), 0.0),
            P.GRID_TYPICAL_SOG: _float(cell.get("typical_sog")),
            P.GRID_SOG_SPREAD: _float(cell.get("sog_spread")),
            P.PING_COUNT: int(pings or 0),
            P.VESSEL_COUNT: int(cell.get("vessel_count") or 0),
            P.TRAFFIC_CONFIDENCE_COL: round(min(1.0, (pings or 0) / 50.0), 4),
        }
