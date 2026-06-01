"""
main.py
Orchestrator — Equipment Anomaly Detector

Responsibility : Run the full pipeline in sequence.
                 1. generate_data      → writes sample_data.csv
                 2. detect_anomalies   → returns flagged DataFrame
                 3. generate_report    → writes report.html

Usage:
    python main.py

Outputs:
    sample_data.csv   — synthetic sensor readings
    report.html       — self-contained anomaly report
"""

import sys
import time

import pandas as pd

from generate_data      import generate_data
from detect_anomalies   import detect_anomalies
from generate_report    import generate_report


def run_pipeline() -> None:
    start = time.time()
    print("=" * 55)
    print("  Equipment Anomaly Detector — Pipeline Starting")
    print("=" * 55)

    # ── Step 1 ────────────────────────────────────────────────
    print("\n[Step 1/3] Generating synthetic sensor data ...")
    generate_data()

    # ── Step 2 ────────────────────────────────────────────────
    print("\n[Step 2/3] Running anomaly detection ...")
    df      = pd.read_csv("sample_data.csv")
    flagged = detect_anomalies(df)

    if flagged.empty:
        print("[main] No anomalies found — report will show clean data.")

    # ── Step 3 ────────────────────────────────────────────────
    print("\n[Step 3/3] Generating HTML report ...")
    generate_report(df, flagged)

    # ── Done ──────────────────────────────────────────────────
    elapsed = round(time.time() - start, 2)
    print("\n" + "=" * 55)
    print(f"  Pipeline complete in {elapsed}s")
    print("  Open report.html in your browser to view results.")
    print("  Commit report.html to GitHub Pages to share it.")
    print("=" * 55)


if __name__ == "__main__":
    try:
        run_pipeline()
    except FileNotFoundError as e:
        print(f"\n[ERROR] Missing file: {e}")
        print("Make sure all modules are in the same folder as main.py.")
        sys.exit(1)
    except ImportError as e:
        print(f"\n[ERROR] Missing module: {e}")
        print("Run:  pip install -r requirements.txt")
        sys.exit(1)
