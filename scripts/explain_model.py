"""Generate SHAP figures and tables for the trained Random Forest."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.explainability import run_shap


if __name__ == "__main__":
    print(run_shap())
