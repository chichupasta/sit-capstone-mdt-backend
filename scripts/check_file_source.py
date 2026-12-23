"""
Compares the file source with PostgreSQL:  python -m scripts.check_file_source [path]
"""
import math
import random
import sys

import numpy as np
import pandas as pd

from app.projects.vessel_prediction.repositories.file_source import FileHistorySource, FilePingSource, load_table
from app.projects.vessel_prediction.repositories.history_sql import VesselHistoryQuery
from app.projects.vessel_prediction.repositories.pings_sql import VesselTrajectoryPredictionQuery

TRIALS, LIMIT = 30, 67


def differences(a, b):
    out = []
    if len(a) != len(b):
        return [f"row count {len(a)} vs {len(b)}"]
    for i, (x, y) in enumerate(zip(a, b)):
        for key in x.keys() | y.keys():
            u, v = x.get(key), y.get(key)
            if isinstance(u, float) or isinstance(v, float):
                ok = math.isclose(float(u or 0), float(v or 0), abs_tol=1e-6)
            elif "imestamp" in key or key == "timeStamp":
                ok = pd.to_datetime(u, utc=True) == pd.to_datetime(v, utc=True)
            else:
                ok = str(u) == str(v)
            if not ok:
                out.append(f"row {i} {key}: db={u!r} file={v!r}")
    return out


def main():
    table = load_table(sys.argv[1] if len(sys.argv) > 1 else "models/vessel_prediction/data/pings.parquet")
    file_pings, file_hist = FilePingSource(table), FileHistorySource(table)
    db_pings, db_hist = VesselTrajectoryPredictionQuery(), VesselHistoryQuery()
    last = table.secs.max()

    problems, done = 0, 0
    for _ in range(5000):
        if done == TRIALS:
            break
        i = random.randrange(len(table.secs))
        lo, _hi = table.ranges[table.vessel[i]]
        if i - lo < LIMIT + 3 or table.secs[i] + 1000 > last:
            continue                       # needs the same surrounding data as the database has
        req = {"vesselID": table.vessel[i], "currentTimestamp": int(table.secs[i]), "limit": LIMIT}
        for name, a, b in (("history", db_pings.query_vessel_ping_history(req), file_pings.query_vessel_ping_history(req)),
                           ("future", db_pings.query_vessel_ping_future(req), file_pings.query_vessel_ping_future(req))):
            d = differences(a, b)
            if d:
                problems += 1
                print(f"{name} {req['vesselID']} @ {req['currentTimestamp']}: {d[:3]}")
        if done == 0:
            a = db_pings.query_vessel_ping_history(req)[-1]["timeStamp"]
            b = file_pings.query_vessel_ping_history(req)[-1]["timeStamp"]
            print(f"timestamp format  db: {a}   file: {b}   <- should match in time zone")
        done += 1

    mid = float(np.median(table.secs))
    win = {"startTimestamp": mid, "endTimestamp": mid + 120}
    d = differences(db_hist.query_vessel_history(win), file_hist.query_vessel_history(win))
    if d:
        problems += 1
        print("history window:", d[:3])
    print(f"{done} vessels checked.", "ALL MATCH" if not problems else f"{problems} problem(s)")


if __name__ == "__main__":
    main()
