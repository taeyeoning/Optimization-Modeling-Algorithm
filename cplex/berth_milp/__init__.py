"""Continuous berth allocation MILP solved with IBM CPLEX via DOcplex."""
from pathlib import Path
import sys

_project = Path(__file__).resolve().parents[1]
for _path in (_project.parent / "common", _project / ".deps"):
    if _path.is_dir() and str(_path) not in sys.path:
        sys.path.insert(0, str(_path))
