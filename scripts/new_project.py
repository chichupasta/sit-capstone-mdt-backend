"""
python scripts/new_project.py my_project   -> creates app/projects/my_project from _template
"""

import re
import shutil
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1] / "app" / "projects"
if len(sys.argv) != 2 or not re.fullmatch(r"[a-z][a-z0-9_]*", sys.argv[1]):
    sys.exit(__doc__ + "\nName: lowercase letters, digits and underscores.")
name = sys.argv[1] # new project name
dst  = root / name # destination
if dst.exists():
    sys.exit(f"{dst} already exists.")
shutil.copytree(root / "_template", dst, ignore=shutil.ignore_patterns("__pycache__"))
for f in dst.glob("*.py"):
    f.write_text(f.read_text().replace("/template", "/" + name.replace("_", "-")).replace('"template"', f'"{name}"'))
print(f"Created {dst}\nEnable it in app/core/config.py:  enabled_projects: str = \"vessel_prediction,{name}\"")
