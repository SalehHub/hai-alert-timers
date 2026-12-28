"""Locations shared by the analysis steps."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "inputs"
LABELS = INPUTS / "labels"
DATA = Path(os.environ.get("IJIS_SOURCE_DATA", ROOT / "data")).resolve()
OUT = Path(os.environ.get("IJIS_RUN_DIR", ROOT / "results")).resolve()
CACHE = Path(os.environ.get("IJIS_CACHE_DIR", OUT / "measurements")).resolve()

# A run from measurements reads the flags it just created.
RAW = os.environ.get("IJIS_RAW") == "1"
RECORDS = OUT if RAW else INPUTS
