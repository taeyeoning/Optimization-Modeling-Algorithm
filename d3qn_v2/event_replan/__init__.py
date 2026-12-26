"""Active paper-based D3QN replanning with event triggers and rule-based QC."""
from pathlib import Path
import sys

_common = Path(__file__).resolve().parents[2] / "common"
if str(_common) not in sys.path:
    sys.path.insert(0, str(_common))
