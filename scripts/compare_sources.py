"""
python compare_sources.py API_KEY VESSEL_ID UNIX_TIME  (checks HTTP mode == DB mode)
"""
import json
import math
import sys
import urllib.request


def post(port, path, key, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "X-API-Key": key})
    with urllib.request.urlopen(req, timeout=60) as res:
        return json.load(res)


def diff(a, b, path="$"):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(a.keys() | b.keys()):
            yield from diff(a.get(k), b.get(k), f"{path}.{k}")
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            yield from diff(x, y, f"{path}[{i}]")
    elif isinstance(a, float) and isinstance(b, float):
        if not math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-7):
            yield f"{path}: db={a} http={b}"
    elif a != b:
        yield f"{path}: db={str(a)[:60]} http={str(b)[:60]}"


key, vessel, now = sys.argv[1], sys.argv[2], int(sys.argv[3])
body = {"vesselID": vessel, "currentTimestamp": now, "minutesAhead": [5, 10, 15], "limit": 200}
for path in ("/trajectory-prediction", "/trajectory-prediction-tcn"):
    d = list(diff(post(8001, path, key, body), post(8000, path, key, body)))
    print(path, "MATCH" if not d else f"{len(d)} differences", *d[:15], sep="\n  ")
