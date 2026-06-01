"""
test_detection.py
Phase 4 — Testing

Tests for detect_anomalies.py — the statistical heart of the pipeline.

Run with:
    pytest test_detection.py -v

What we test:
    1. CSV loads correctly (columns, row count, types)
    2. detect_anomalies() returns a DataFrame with the right columns
    3. At least one anomaly is flagged per sensor
    4. Severity values are only Low / Medium / High
    5. Recommended action is present for every flagged row
    6. Injected High spikes are caught (temperature, vibration, flow_rate)
    7. Injected pressure drift is caught (skewness / rolling)
    8. No anomaly flagged as both Medium and High on same timestamp+sensor
    9. Output is sorted by timestamp ascending
   10. Clean data produces zero or very few flags
"""

import pandas as pd
import numpy as np
import pytest

from generate_data      import generate_data
from detect_anomalies   import detect_anomalies, ACTIONS, SENSOR_COLUMNS


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def csv_df():
    """Load sample_data.csv once for the whole module."""
    generate_data()                          # ensure fresh CSV exists
    return pd.read_csv("sample_data.csv")


@pytest.fixture(scope="module")
def flagged_df(csv_df):
    """Run detection once and reuse the result across tests."""
    return detect_anomalies(csv_df)


# ─────────────────────────────────────────────────────────────────────────────
# Group 1 — CSV integrity
# ─────────────────────────────────────────────────────────────────────────────

def test_csv_row_count(csv_df):
    """CSV must contain exactly 500 data rows."""
    assert len(csv_df) == 500, (
        f"Expected 500 rows, got {len(csv_df)}"
    )


def test_csv_columns(csv_df):
    """CSV must contain the five agreed columns."""
    expected = {"timestamp", "temperature", "pressure", "vibration", "flow_rate"}
    assert expected.issubset(set(csv_df.columns)), (
        f"Missing columns: {expected - set(csv_df.columns)}"
    )


def test_csv_sensor_types(csv_df):
    """All four sensor columns must be numeric."""
    for sensor in SENSOR_COLUMNS:
        assert pd.api.types.is_numeric_dtype(csv_df[sensor]), (
            f"Column '{sensor}' is not numeric"
        )


def test_csv_no_nulls(csv_df):
    """CSV must contain no missing values."""
    assert csv_df.isnull().sum().sum() == 0, (
        f"Unexpected nulls:\n{csv_df.isnull().sum()}"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Group 2 — Output shape and schema
# ─────────────────────────────────────────────────────────────────────────────

def test_output_is_dataframe(flagged_df):
    """detect_anomalies() must return a pd.DataFrame."""
    assert isinstance(flagged_df, pd.DataFrame)


def test_output_required_columns(flagged_df):
    """Flagged DataFrame must contain the three contract columns."""
    for col in ("sensor", "severity", "recommended_action"):
        assert col in flagged_df.columns, (
            f"Missing required output column: '{col}'"
        )


def test_output_not_empty(flagged_df):
    """With injected anomalies the output must not be empty."""
    assert len(flagged_df) > 0, "No anomalies detected — check detection logic"


# ─────────────────────────────────────────────────────────────────────────────
# Group 3 — Severity logic
# ─────────────────────────────────────────────────────────────────────────────

def test_severity_values_are_valid(flagged_df):
    """Severity must be one of the three agreed levels."""
    valid = {"Low", "Medium", "High"}
    actual = set(flagged_df["severity"].unique())
    assert actual.issubset(valid), (
        f"Invalid severity values found: {actual - valid}"
    )


def test_all_three_severities_present(flagged_df):
    """With injected anomalies all three severity levels should appear."""
    for level in ("Low", "Medium", "High"):
        assert level in flagged_df["severity"].values, (
            f"Severity level '{level}' never appeared in output"
        )


def test_recommended_action_not_empty(flagged_df):
    """Every flagged row must carry a recommended action."""
    blank = flagged_df["recommended_action"].isna() | \
            (flagged_df["recommended_action"].str.strip() == "")
    assert blank.sum() == 0, (
        f"{blank.sum()} rows have a missing recommended_action"
    )


def test_recommended_actions_match_severity(flagged_df):
    """Recommended action text must match the severity it belongs to."""
    for _, row in flagged_df.iterrows():
        expected = ACTIONS[row["severity"]]
        assert row["recommended_action"] == expected, (
            f"Action mismatch at {row['timestamp']}: "
            f"severity={row['severity']} but action='{row['recommended_action']}'"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Group 4 — Sensor coverage
# ─────────────────────────────────────────────────────────────────────────────

def test_all_sensors_flagged(flagged_df):
    """At least one anomaly must be detected per sensor column."""
    for sensor in SENSOR_COLUMNS:
        count = (flagged_df["sensor"] == sensor).sum()
        assert count > 0, (
            f"No anomalies detected for sensor '{sensor}'"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Group 5 — Injected anomaly verification
# ─────────────────────────────────────────────────────────────────────────────

def test_temperature_spike_row_100_caught(flagged_df):
    """Temperature spike injected at 07:40 must be flagged as High."""
    match = flagged_df[
        (flagged_df["timestamp"] == "2024-01-01 07:40:00") &
        (flagged_df["sensor"]    == "temperature") &
        (flagged_df["severity"]  == "High")
    ]
    assert len(match) == 1, (
        "Temperature spike at 07:40 not detected as High"
    )


def test_vibration_spike_row_150_caught(flagged_df):
    """Vibration spike injected at 08:30 must be flagged as High."""
    match = flagged_df[
        (flagged_df["timestamp"] == "2024-01-01 08:30:00") &
        (flagged_df["sensor"]    == "vibration") &
        (flagged_df["severity"]  == "High")
    ]
    assert len(match) == 1, (
        "Vibration spike at 08:30 not detected as High"
    )


def test_flow_rate_drop_row_300_caught(flagged_df):
    """Flow rate drop injected at 11:00 must be flagged as High."""
    match = flagged_df[
        (flagged_df["timestamp"] == "2024-01-01 11:00:00") &
        (flagged_df["sensor"]    == "flow_rate") &
        (flagged_df["severity"]  == "High")
    ]
    assert len(match) == 1, (
        "Flow rate drop at 11:00 not detected as High"
    )


def test_pressure_drift_detected(flagged_df):
    """Pressure drift (rows 200–280) must produce at least one flagged row."""
    pressure_flags = flagged_df[flagged_df["sensor"] == "pressure"]
    drift_window = pressure_flags[
        (pressure_flags["timestamp"] >= "2024-01-01 09:20:00") &
        (pressure_flags["timestamp"] <= "2024-01-01 10:40:00")
    ]
    assert len(drift_window) > 0, (
        "Pressure drift between 09:20 and 10:40 was not detected"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Group 6 — Data quality of output
# ─────────────────────────────────────────────────────────────────────────────

def test_no_duplicate_timestamp_sensor(flagged_df):
    """Same timestamp + sensor must not appear more than once."""
    dupes = flagged_df.duplicated(subset=["timestamp", "sensor"])
    assert dupes.sum() == 0, (
        f"{dupes.sum()} duplicate timestamp+sensor combinations found"
    )


def test_output_sorted_by_timestamp(flagged_df):
    """Output must be sorted by timestamp ascending."""
    timestamps = pd.to_datetime(flagged_df["timestamp"])
    assert timestamps.is_monotonic_increasing, (
        "Output is not sorted by timestamp ascending"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Group 7 — Clean data baseline
# ─────────────────────────────────────────────────────────────────────────────

def test_clean_data_produces_minimal_flags():
    """
    A perfectly normal dataset (all readings within 1σ of mean)
    should produce zero anomaly flags.
    This verifies the detector does not over-fire on clean data.
    """
    np.random.seed(0)
    n = 500
    clean_df = pd.DataFrame({
        "timestamp":   pd.date_range("2024-01-01", periods=n, freq="1min")
                         .strftime("%Y-%m-%d %H:%M:%S"),
        "temperature": np.random.normal(90,  1.0, n),
        "pressure":    np.random.normal(5.0, 0.1, n),
        "vibration":   np.random.normal(2.5, 0.1, n),
        "flow_rate":   np.random.normal(30,  1.0, n),
    })
    result = detect_anomalies(clean_df)
    # Tightly distributed clean data should produce very few flags (< 5%)
    assert len(result) < n * 0.05, (
        f"Too many flags on clean data: {len(result)} / {n}"
    )
