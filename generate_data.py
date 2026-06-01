"""
generate_data.py
Module 1 — Synthetic sensor data generator

Responsibility : Create sample_data.csv with 500 rows of realistic
                 refinery sensor readings and deliberately injected
                 anomalies so detection can be verified in Phase 4.

Inputs  : None
Outputs : sample_data.csv (written to the same folder)
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# ── Reproducibility ───────────────────────────────────────────────────────────

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# ── Config ────────────────────────────────────────────────────────────────────
NUM_ROWS        = 500
START_TIME      = datetime(2024, 1, 1, 6, 0, 0)   # 06:00 on 1 Jan 2024
INTERVAL_MINS   = 1                                 # one reading per minute
OUTPUT_FILE     = "sample_data.csv"


def generate_timestamps(n: int) -> list:
    """Return a list of n datetime strings, one minute apart."""
    return [
        (START_TIME + timedelta(minutes=i)).strftime("%Y-%m-%d %H:%M:%S")
        for i in range(n)
    ]


def generate_sensor(n: int, mean: float, std: float) -> np.ndarray:
    """
    Return n readings of normally distributed noise around `mean`.
    std controls how much the sensor naturally fluctuates day-to-day.
    """
    return np.random.normal(loc=mean, scale=std, size=n)


def inject_spike(series: np.ndarray, row: int, magnitude: float) -> np.ndarray:
    """
    Add a sharp spike at a single row.
    magnitude is added on top of the existing value.
    """
    series = series.copy()
    series[row] += magnitude
    return series


def inject_drift(series: np.ndarray, start_row: int, end_row: int,
                 drift_total: float) -> np.ndarray:
    """
    Add a gradual linear drift between start_row and end_row.
    drift_total is the total amount added by the end of the drift window.
    """
    series = series.copy()
    n_steps = end_row - start_row
    drift = np.linspace(0, drift_total, n_steps)
    series[start_row:end_row] += drift
    return series


def generate_data() -> None:
    """
    Build the full synthetic dataset and write it to OUTPUT_FILE.

    Normal operating ranges (from requirements.md):
        temperature  60 – 120 °C
        pressure      2 –   8 bar
        vibration     0 –   5 mm/s
        flow_rate    10 –  50 m³/h

    Injected anomalies (from system_design.md):
        temperature  — spike  at row ~100  (+55 °C  → exceeds 3σ  → High)
        temperature  — spike  at row ~350  (+40 °C  → exceeds 2.5σ → Medium)
        pressure     — drift  rows 200–280 (+5 bar  → skewness > 1 → drift flag)
        vibration    — spike  at row ~150  (+8 mm/s → exceeds 3σ  → High)
        vibration    — spike  at row ~420  (+5 mm/s → exceeds 2.5σ → Medium)
        flow_rate    — spike  at row ~300  (-25 m³/h → exceeds 3σ → High)
    """

    # ── Base signals (normal operations) ──────────────────────────────────────
    temperature = generate_sensor(NUM_ROWS, mean=90.0,  std=5.0)
    pressure    = generate_sensor(NUM_ROWS, mean=5.0,   std=0.5)
    vibration   = generate_sensor(NUM_ROWS, mean=2.5,   std=0.4)
    flow_rate   = generate_sensor(NUM_ROWS, mean=30.0,  std=3.0)

    # ── Inject anomalies ───────────────────────────────────────────────────────
    temperature = inject_spike(temperature, row=100, magnitude=55.0)
    temperature = inject_spike(temperature, row=350, magnitude=40.0)

    pressure    = inject_drift(pressure, start_row=200, end_row=280,
                               drift_total=5.0)

    vibration   = inject_spike(vibration, row=150, magnitude=8.0)
    vibration   = inject_spike(vibration, row=420, magnitude=5.0)

    flow_rate   = inject_spike(flow_rate, row=300, magnitude=-25.0)

    # ── Clip to physically plausible bounds (avoids negative flow etc.) ────────
    temperature = np.clip(temperature, 50.0, 200.0)
    pressure    = np.clip(pressure,     0.5,  15.0)
    vibration   = np.clip(vibration,    0.0,  20.0)
    flow_rate   = np.clip(flow_rate,    0.0,  80.0)

    # ── Assemble DataFrame ─────────────────────────────────────────────────────
    df = pd.DataFrame({
        "timestamp":   generate_timestamps(NUM_ROWS),
        "temperature": np.round(temperature, 2),
        "pressure":    np.round(pressure,    3),
        "vibration":   np.round(vibration,   3),
        "flow_rate":   np.round(flow_rate,   2),
    })

    # ── Write to disk ──────────────────────────────────────────────────────────
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"[generate_data] {OUTPUT_FILE} written — {len(df)} rows, "
          f"{len(df.columns)} columns.")
    print(f"[generate_data] Columns: {list(df.columns)}")
    print(f"[generate_data] Sample (first 3 rows):\n{df.head(3).to_string()}")


# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    generate_data()
