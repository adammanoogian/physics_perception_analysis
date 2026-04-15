"""Canonical project paths for all pipeline scripts."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "human_v5"
DATA_PATH = DATA_DIR / "human_data_filtered.csv"
FIGURES_DIR = PROJECT_ROOT / "figures" / "v5"
HQ_PATH = PROJECT_ROOT / "data" / "hallucinatory_quotient_scores.csv"

# Allow importing from scripts/utils/ without sys.path hacks in each script
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "utils"))
