"""Run ONCE where the database is reachable:  python -m scripts.export_static_layers"""
import gzip
import json
from pathlib import Path

from app.db.postgres import Database

OUT = Path("models/vessel_prediction/layers/static_layers.json.gz")

GRID_SQL = """
    SELECT encode(ST_AsBinary(cell_geom), 'hex') AS wkb, sin_hdg, cos_hdg, heading_consistency,
           typical_sog, sog_spread, ping_count, vessel_count
    FROM gis_data.traffic_grid
"""
FAIRWAY_SQL = """
    SELECT name, encode(ST_AsBinary(ST_Transform(geom, 4326)), 'hex') AS wkb
    FROM gis_data.fairways WHERE geom IS NOT NULL
"""


def main():
    with Database().cursor() as (conn, cur):
        cur.execute(GRID_SQL)
        grid = [dict(r) for r in cur.fetchall()]
        cur.execute(FAIRWAY_SQL)
        fairways = [dict(r) for r in cur.fetchall()]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(OUT, "wt", encoding="utf-8") as f:
        # default=float converts PostgreSQL numeric (Decimal) values
        json.dump({"traffic_grid": grid, "fairways": fairways}, f, default=float)
    print(f"{len(grid)} grid cells, {len(fairways)} fairways -> {OUT}")


if __name__ == "__main__":
    main()
