"""
detect_anomalies.py
Module 2 — Statistical anomaly detection

Responsibility : Accept a DataFrame of sensor readings, apply three
                 statistical detection methods, and return a DataFrame
                 of flagged rows with severity and recommended action.

Inputs  : pd.DataFrame  (loaded from sample_data.csv)
Outputs : pd.DataFrame  (flagged rows only, with 3 extra columns added)

Extra columns added:
    sensor              — which sensor triggered the flag  e.g. "temperature"
    severity            — "Low" | "Medium" | "High"
    recommended_action  — human-readable response instruction
"""

import pandas as pd
import numpy as np
from scipy.stats import kurtosis, skew

# ── Config — thresholds locked in system_design.md ───────────────────────────
SENSOR_COLUMNS  = ["temperature", "pressure", "vibration", "flow_rate"]
ROLLING_WINDOW  = 20          # readings used to compute local mean + std

SIGMA_LOW       = 2.0         # lower bound for Low severity
SIGMA_MEDIUM    = 2.5         # lower bound for Medium severity
SIGMA_HIGH      = 3.0         # lower bound for High severity

KURTOSIS_THRESHOLD  = 3.0     # spike anomaly flag
SKEWNESS_THRESHOLD  = 1.0     # drift anomaly flag  (applied to |skewness|)

# ── Recommended actions (from requirements.md Section 6) ──────────────────────
ACTIONS = {
    "Low":    "Log and monitor — review at next scheduled inspection",
    "Medium": "Notify site engineer — inspect within 4 hours",
    "High":   "Immediate shutdown check — escalate to safety team",
}


# ─────────────────────────────────────────────────────────────────────────────
# Helper functions
# ─────────────────────────────────────────────────────────────────────────────

def classify_severity(z_score: float) -> str | None:
    """
    Map an absolute z-score to a severity label.
    Returns None if the reading is within normal bounds.
    """
    abs_z = abs(z_score)
    if abs_z >= SIGMA_HIGH:
        return "High"
    elif abs_z >= SIGMA_MEDIUM:
        return "Medium"
    elif abs_z >= SIGMA_LOW:
        return "Low"
    return None


def detect_rolling(df: pd.DataFrame, sensor: str) -> pd.DataFrame:
    """
    Method 1 — Rolling mean + standard deviation.

    For each reading compute a z-score relative to the rolling window
    centred just before that point (min_periods=5 avoids NaN at startup).
    Flag any row whose z-score exceeds SIGMA_LOW.

    Returns a DataFrame of flagged rows with sensor/severity/action columns.
    """
    rolling_mean = df[sensor].rolling(window=ROLLING_WINDOW,
                                      min_periods=5).mean()
    rolling_std  = df[sensor].rolling(window=ROLLING_WINDOW,
                                      min_periods=5).std()

    # Avoid division by zero on perfectly flat segments
    rolling_std  = rolling_std.replace(0, np.nan)

    z_scores = (df[sensor] - rolling_mean) / rolling_std

    flagged_rows = []
    for idx, z in z_scores.items():
        if pd.isna(z):
            continue
        severity = classify_severity(z)
        if severity:
            row = df.loc[idx].copy()
            row["sensor"]             = sensor
            row["severity"]           = severity
            row["recommended_action"] = ACTIONS[severity]
            flagged_rows.append(row)

    return pd.DataFrame(flagged_rows)


def detect_kurtosis(df: pd.DataFrame, sensor: str) -> pd.DataFrame:
    """
    Method 2 — Kurtosis.

    Kurtosis measures the 'peakedness' of the distribution.
    A value > KURTOSIS_THRESHOLD (3.0) indicates sharp spikes that
    deviate from a normal distribution — characteristic of instrument
    faults or sudden pressure/temperature events.

    Applied over the full column. If the column as a whole is flagged,
    returns the top-5 most extreme readings as the anomaly rows.
    (Returning the whole column would flood the report table.)
    """
    col_kurtosis = kurtosis(df[sensor].dropna(), fisher=False)

    if col_kurtosis <= KURTOSIS_THRESHOLD:
        return pd.DataFrame()

    col_mean = df[sensor].mean()
    col_std  = df[sensor].std()
    if col_std == 0:
        return pd.DataFrame()

    z_scores = ((df[sensor] - col_mean) / col_std).abs()

    # Take the 5 most extreme readings
    top_indices = z_scores.nlargest(5).index

    flagged_rows = []
    for idx in top_indices:
        z = z_scores.loc[idx]
        severity = classify_severity(z) or "Low"
        row = df.loc[idx].copy()
        row["sensor"]             = sensor
        row["severity"]           = severity
        row["recommended_action"] = ACTIONS[severity]
        flagged_rows.append(row)

    return pd.DataFrame(flagged_rows)


def detect_skewness(df: pd.DataFrame, sensor: str) -> pd.DataFrame:
    """
    Method 3 — Skewness.

    Skewness measures asymmetry in the distribution.
    |skewness| > SKEWNESS_THRESHOLD (1.0) indicates a gradual drift
    in one direction — e.g. pressure creeping upward over hours.

    Applied over the full column. If the column is flagged, returns
    the top-5 most extreme readings relative to the column mean.
    """
    col_skewness = skew(df[sensor].dropna())

    if abs(col_skewness) <= SKEWNESS_THRESHOLD:
        return pd.DataFrame()

    col_mean = df[sensor].mean()
    col_std  = df[sensor].std()
    if col_std == 0:
        return pd.DataFrame()

    z_scores = ((df[sensor] - col_mean) / col_std).abs()
    top_indices = z_scores.nlargest(5).index

    flagged_rows = []
    for idx in top_indices:
        z = z_scores.loc[idx]
        severity = classify_severity(z) or "Low"
        row = df.loc[idx].copy()
        row["sensor"]             = sensor
        row["severity"]           = severity
        row["recommended_action"] = ACTIONS[severity]
        flagged_rows.append(row)

    return pd.DataFrame(flagged_rows)


# ─────────────────────────────────────────────────────────────────────────────
# Public interface — this is what main.py calls
# ─────────────────────────────────────────────────────────────────────────────

def detect_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run all three detection methods across all sensor columns.

    Parameters
    ----------
    df : pd.DataFrame
        Raw sensor data loaded from sample_data.csv.
        Must contain columns: timestamp, temperature, pressure,
        vibration, flow_rate.

    Returns
    -------
    pd.DataFrame
        Flagged rows only.  Duplicates (same timestamp + sensor flagged
        by multiple methods) are dropped — worst severity is kept.
        Sorted by timestamp ascending.
    """
    all_flagged = []

    for sensor in SENSOR_COLUMNS:
        rolling_flags  = detect_rolling(df, sensor)
        kurtosis_flags = detect_kurtosis(df, sensor)
        skewness_flags = detect_skewness(df, sensor)

        for result in [rolling_flags, kurtosis_flags, skewness_flags]:
            if not result.empty:
                all_flagged.append(result)

    if not all_flagged:
        print("[detect_anomalies] No anomalies detected.")
        return pd.DataFrame()

    combined = pd.concat(all_flagged, ignore_index=True)

    # De-duplicate: keep the highest severity when the same timestamp+sensor
    # is flagged by more than one method
    severity_order = {"High": 0, "Medium": 1, "Low": 2}
    combined["_sort"] = combined["severity"].map(severity_order)
    combined = (
        combined
        .sort_values("_sort")
        .drop_duplicates(subset=["timestamp", "sensor"], keep="first")
        .drop(columns=["_sort"])
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    # ── Summary print ──────────────────────────────────────────────────────────
    print(f"[detect_anomalies] {len(combined)} anomalies detected across "
          f"{combined['sensor'].nunique()} sensor(s).")
    print(combined.groupby(["sensor", "severity"])
                  .size()
                  .rename("count")
                  .to_string())

    return combined


# ── Entry point (quick sanity check when run directly) ───────────────────────
if __name__ == "__main__":
    df = pd.read_csv("sample_data.csv")
    flagged = detect_anomalies(df)

    if not flagged.empty:
        print("\nSample flagged rows:")
        cols = ["timestamp", "sensor", "severity", "recommended_action"]
        print(flagged[cols].head(10).to_string())
