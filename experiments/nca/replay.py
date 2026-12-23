"""Rebuild validation inputs and score the shipped models in an isolated folder."""
import argparse
import csv
from pathlib import Path
import shutil
import subprocess
import sys

import cams_prepare
import prepare

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"


def verify(pilots):
    """Compare summaries, date scores and paired intervals against the recorded runs."""
    results = HERE / "results"
    checked = 0
    for ref in sorted(results.rglob("*.csv")):
        relative = ref.relative_to(results)
        if ref.name.endswith("_curve.csv"):
            continue  # Requires retraining and every epoch checkpoint.
        if not pilots and relative.parts[0] != "full_results":
            continue
        with ref.open(newline="") as expected, (WORK / relative).open(newline="") as actual:
            rows = zip(csv.reader(expected), csv.reader(actual), strict=True)
            for line, (left, right) in enumerate(rows, 1):
                for column, (a, b) in enumerate(zip(left, right, strict=True), 1):
                    if a == b:
                        continue
                    try:
                        if abs(float(a) - float(b)) <= 1e-6:
                            continue
                    except ValueError:
                        pass
                    raise ValueError(f"{relative} row {line}, column {column}: expected {a}, got {b}")
        checked += 1
    print(f"Verified {checked} tables against recorded results.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilots", action="store_true", help="Include earlier experiments")
    parser.add_argument("--verify-only", action="store_true", help="Check an existing replay")
    args = parser.parse_args()
    if args.verify_only:
        verify(args.pilots)
        return
    if not __debug__:
        raise RuntimeError("Run without -O to enable protocol checks.")
    if WORK.exists():
        raise SystemExit("work/ exists. Rename it to preserve earlier runs before replay.")
    shutil.copytree(HERE / "models", WORK)
    prepare.prepare_validation()
    cams_prepare.main(include_training=False)
    scripts = ["checks", "cams_checks", "full_eval"]
    if args.pilots:
        scripts.extend(["evaluate", "smoothing", "cams_eval", "cams_transfer"])
    for script in scripts:
        subprocess.run([sys.executable, str(HERE / (script + ".py"))], check=True)
    # Same-settings comparison with the frozen v1 scores (also checks that IDW is identical).
    subprocess.run([sys.executable, str(HERE / "compare_v1.py"), "--work"], check=True)
    print("Outputs saved under", WORK)
    verify(args.pilots)


if __name__ == "__main__":
    main()
