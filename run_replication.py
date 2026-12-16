"""Run reproducible analysis into build/ without modifying the published snapshot."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Also run legacy structural models, bootstrap and package generation (slow). Includes legacy benchmark-conditioned allocation.")
    args = parser.parse_args()
    steps = ["00_prepare_snapshot.py", "02_lag_diagnostics.py", "07_robustness.py"]
    if args.full:
        steps += ["03_fit_fertility_models.py", "04_validate_and_backcast.py", "06_package_public_assets.py"]
    for script in steps:
        subprocess.run([sys.executable, str(ROOT / "src" / script)], cwd=ROOT,
                       env={**os.environ, "MPLBACKEND": "Agg"}, check=True)

if __name__ == "__main__":
    main()
