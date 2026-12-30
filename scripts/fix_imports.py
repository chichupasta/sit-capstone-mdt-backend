"""
Rewrites the old flat imports in a project to package imports.

  python scripts/fix_imports.py vessel_prediction            (preview only)
  python scripts/fix_imports.py vessel_prediction --apply

  import ekf                      -> from app.projects.vessel_prediction.ml import ekf
  from model_io import x          -> from app.projects.vessel_prediction.ml.model_io import x
  import database_query           -> from app.db import postgres as database_query
  logging.basicConfig(...)        -> pass   (logging is set up once in app/core/logging.py)
"""
import argparse
import re
from pathlib import Path

ROOT  = Path(__file__).resolve().parents[1]
EXTRA = {"database_query": "app.db.postgres"}

ap = argparse.ArgumentParser()
ap.add_argument("project")
ap.add_argument("--apply", action="store_true")
args = ap.parse_args()

proj = ROOT / "app" / "projects" / args.project
mods, seen = dict(EXTRA), {}
for f in proj.rglob("*.py"):
    if f.name == "__init__.py" or "__pycache__" in f.parts:
        continue
    seen.setdefault(f.stem, []).append(".".join(f.relative_to(ROOT).with_suffix("").parts))
for stem, found in seen.items():
    if len(found) == 1:
        mods[stem] = found[0]
    else:
        print(f"WARNING: several files named {stem}.py, rewrite its imports by hand: {found}")

IMPORT  = re.compile(r"^(\s*)import\s+(\w+)(?:\s+as\s+(\w+))?\s*(#.*)?$")
FROM    = re.compile(r"^(\s*)from\s+(\w+)\s+import\s+(.*)$")
BASIC   = re.compile(r"^(\s*)logging\.basicConfig\(.*\)\s*$")
COMMA   = re.compile(r"^\s*import\s+[^#]*,")


def fix(line):
    if (m := IMPORT.match(line)) and m[2] in mods:
        pkg, _, leaf = mods[m[2]].rpartition(".")
        alias = m[3] or (m[2] if leaf != m[2] else None)
        return f"{m[1]}from {pkg} import {leaf}" + (f" as {alias}" if alias else "")
    if (m := FROM.match(line)) and m[2] in mods:
        return f"{m[1]}from {mods[m[2]]} import {m[3]}"
    if m := BASIC.match(line):
        return f"{m[1]}pass  # removed: {line.strip()}"
    return line


changed = 0
for f in sorted(proj.rglob("*.py")):
    if "__pycache__" in f.parts:
        continue
    lines = f.read_text(encoding="utf-8").split("\n")
    new = [fix(l) for l in lines]
    for n, l in enumerate(new, 1):
        if COMMA.match(l) and any(re.search(rf"\b{m}\b", l) for m in mods):
            print(f"MANUAL: {f.relative_to(ROOT)}:{n}: {l.strip()}")
    for n, (a, b) in enumerate(zip(lines, new), 1):
        if a != b:
            changed += 1
            print(f"{f.relative_to(ROOT)}:{n}\n   - {a.strip()}\n   + {b.strip()}")
    if args.apply and new != lines:
        f.write_text("\n".join(new), encoding="utf-8")
print(f"\n{changed} lines {'changed' if args.apply else 'would change (add --apply)'}.")
