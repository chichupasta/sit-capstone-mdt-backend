#!/usr/bin/env python3
"""
Test the server from any device that has Python (no pip installs needed).

  python client_test.py http://192.168.1.50:8000 YOUR_API_KEY
  python client_test.py http://192.168.1.50:8000 YOUR_API_KEY VESSEL_ID UNIX_TIME
"""
import json
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor


def call(base, key, path, body=None):
    req = urllib.request.Request(
        base + path,
        data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "X-API-Key": key},
    )
    start = time.time()
    try:
        with urllib.request.urlopen(req, timeout=60) as res:
            status, text = res.status, res.read().decode()
    except urllib.error.HTTPError as e:
        status, text = e.code, e.read().decode()
    except OSError as e:
        status, text = None, str(e)
    print(f"{path}: {status} in {time.time() - start:.2f}s  {text[:200]}")
    return status


if __name__ == "__main__":
    if len(sys.argv) not in (3, 5):
        sys.exit(__doc__)
    base, key = sys.argv[1].rstrip("/"), sys.argv[2]
    call(base, key, "/health")
    call(base, key, "/health/db")

    if len(sys.argv) == 5:
        vessel, now = sys.argv[3], int(sys.argv[4])
        call(base, key, "/vessel-history",
             {"startTimestamp": now - 60, "endTimestamp": now, "limit": 100})
        body = {"vesselID": vessel, "currentTimestamp": now, "minutesAhead": [5, 10, 15]}
        call(base, key, "/trajectory-prediction", body)
        call(base, key, "/trajectory-prediction-tcn", body)

        print("\n10 simultaneous requests:")
        with ThreadPoolExecutor(10) as pool:
            results = list(pool.map(
                lambda _: call(base, key, "/trajectory-prediction", body), range(10)))
        print(f"{results.count(200)}/10 succeeded")
