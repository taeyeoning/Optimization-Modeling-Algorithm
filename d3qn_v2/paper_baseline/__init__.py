"""Paper-reference D3QN baseline, separate from candidate-based replanning.

Table 3 values and the published architecture dimensions are explicit. Missing
paper details are recorded as implementation assumptions, not claimed matches.
"""
from pathlib import Path
import sys

_common = Path(__file__).resolve().parents[2] / "common"
if _common.is_dir() and str(_common) not in sys.path:
    sys.path.insert(0, str(_common))

from .settings import PaperSettings

__all__ = ["PaperSettings"]
