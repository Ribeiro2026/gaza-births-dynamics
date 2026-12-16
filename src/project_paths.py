"""Portable locations; published inputs are never overwritten by replication."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("GAZA_DATA_DIR", ROOT / "data")).resolve()
BUILD_DIR = Path(os.environ.get("GAZA_BUILD_DIR", ROOT / "build")).resolve()
OUT_DIR = BUILD_DIR / "outputs"
FIG_DIR = BUILD_DIR / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)
