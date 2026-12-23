"""
Compares the file source with PostgreSQL:  python -m scripts.check_file_source [path] [time zone]
Example:  python -m scripts.check_file_source models/vessel_prediction/data/pings.parquet Asia/Kualar_Lumpur
"""
import math
import random
import sys

import numpy as np
import pandas as pd

from app.projects.vessel_prediction import constants
from app.projects.vessel_prediction.repositories.file_source import FileHistorySource, FilePingSource, load_table
from app.projects.vessel_prediction.repositories.history_sql import VesselHistoryQuery
from app.projects.vessel_prediction.repositories.pings_sql   import VesselTrajectoryPredictionQuery

P = constants.POSTGRESQL
TRIALS, LIMIT = 300, 67


def blank(x):
    return "" if x in (None, "None") else x       # SQL gives None for NULL text, the file gives ""


def differences(a, b):
    if len(a) != len(b):
        return [f"row count db={len(a)} file={len(b)}"]
    out = []
    for i, (x, y) in enumerate(zip(a, b)):
        for key in x.keys() | y.keys():
            u, v = blank(x.get(key)), blank(y.get(key))
            if isinstance(u, float) or isinstance(v, float):
                ok = math.isclose(float(u or 0), float(v or 0), rel_tol=1e-9, abs_tol=1e-6)
            elif key in ("timeStamp", "timestamp"):
                ok = pd.to_datetime(u, utc=True) == pd.to_datetime(v, utc=True)
            else:
                ok = str(u) == str(v)
            if not ok:
                out.append(f"row {i} {key}: db={u!r} file={v!r}")
    return out


def by_vessel_and_time(rows):
    return sorted(rows, key=lambda r: (str(r["vesselId"]), r["epochTime"]))   # database sorts text differently


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "models/vessel_prediction/data/pings.parquet"
    tz = sys.argv[2] if len(sys.argv) > 2 else "UTC"
    table = load_table(path, tz)
    file_pings, file_hist = FilePingSource(table), FileHistorySource(table)
    db_pings, db_hist = VesselTrajectoryPredictionQuery(), VesselHistoryQuery()
    last = table.secs.max()
    print(f"file time zone = {tz}")

    problems, done = 0, 0
    for _ in range(5000):
        if done == TRIALS:
            break
        i = random.randrange(len(table.secs))
        lo, _hi = table.ranges[table.vessel[i]]
        if i - lo < LIMIT + 3 or table.secs[i] + 1000 > last:
            continue                       # needs the same surrounding data as the database has
        req = {"vesselID": table.vessel[i], "currentTimestamp": int(table.secs[i]), "limit": LIMIT}
        db_h, f_h = db_pings.query_vessel_ping_history(req), file_pings.query_vessel_ping_history(req)
        db_f, f_f = db_pings.query_vessel_ping_future(req), file_pings.query_vessel_ping_future(req)
        if done == 0:
            print(f"last ping  db: {db_h[-1]['timeStamp']}   file: {f_h[-1]['timeStamp']}   (should be identical)")
        for name, a, b in (("history", db_h, f_h), ("future", db_f, f_f)):
            d = differences(a, b)
            if d:
                problems += 1
                print(f"{name} {req['vesselID']} @ {req['currentTimestamp']}: {d[:3]}")
        done += 1

    mid = float(np.median(table.secs))
    lat, lon = table.num[P.LAT_COL], table.num[P.LON_COL]
    types = pd.Series(table.text[P.TYPE_COL]).replace("", np.nan).dropna()
    windows = {"plain window": {"startTimestamp": mid, "endTimestamp": mid + 120},
               "bounding box + type": {"startTimestamp": mid, "endTimestamp": mid + 600,
                                       "minLat": float(np.quantile(lat[lat > 0], .25)),
                                       "maxLat": float(np.quantile(lat[lat > 0], .75)),
                                       "minLon": float(np.quantile(lon[lon > 0], .25)),
                                       "maxLon": float(np.quantile(lon[lon > 0], .75)),
                                       "vesselTypes": [types.mode().iloc[0]] if len(types) else []}}
    for name, win in windows.items():
        d = differences(by_vessel_and_time(db_hist.query_vessel_history(win)),
                        by_vessel_and_time(file_hist.query_vessel_history(win)))
        if d:
            problems += 1
            print(f"{name}:", d[:3])
    print(f"{done} vessels checked.", "ALL MATCH" if not problems else f"{problems} problem(s)")


if __name__ == "__main__":
    main()
