"""
Compares the file lookup with PostGIS on real ping positions:  python -m scripts.check_static_layers
"""
import math
from collections import Counter
from pathlib import Path

from app.db.postgres import Database
from app.projects.vessel_prediction.ml.ekf import fetch_fairway_and_traffic_features
from app.projects.vessel_prediction.repositories.static_layers import StaticLayers

N = 2000


def same(key, a, b):
    if isinstance(a, float) and isinstance(b, float):
        tolerance = 1.0 if key == "distance_fairway" else 1e-4    # distance in metres
        return math.isclose(a, b, abs_tol=tolerance)
    return a == b


def main():
    layers = StaticLayers(Path("models/vessel_prediction/layers/static_layers.json.gz"))
    with Database().cursor() as (conn, cur):
        cur.execute("""SELECT latitude_degrees AS lat, longitude_degrees AS lon
                       FROM ais.vessel_pings_updated TABLESAMPLE SYSTEM (1)
                       WHERE latitude_degrees IS NOT NULL AND longitude_degrees IS NOT NULL
                       LIMIT %(n)s""", {"n": N})
        points = [(float(r["lat"]), float(r["lon"])) for r in cur.fetchall()]
        if not points:
            raise SystemExit("No points sampled; raise the TABLESAMPLE percentage.")
        expected = fetch_fairway_and_traffic_features(
            cur, list(range(len(points))), [p[0] for p in points], [p[1] for p in points])

    bad = Counter()
    for i, (lat, lon) in enumerate(points):
        got = layers.lookup(lat, lon)
        for key, value in expected[i].items():
            if not same(key, value, got[key]):
                if not bad[key]:
                    print(f"first mismatch in {key} at {lat},{lon}: db={value!r} file={got[key]!r}")
                bad[key] += 1
    print(f"{len(points)} points checked.", dict(bad) if bad else "ALL MATCH")


if __name__ == "__main__":
    main()
