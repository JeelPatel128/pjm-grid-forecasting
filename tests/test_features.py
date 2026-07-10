"""Leakage-safety unit tests for the feature builder.

These tests build a synthetic frame (clearly synthetic, used only to
test code paths, never stored as observed data) and assert that every
lag feature refers strictly to information available before a
day-ahead issue time.
"""
import numpy as np
import pandas as pd

from src.features.build_features import add_model_features


def _toy_frame(hours=24 * 400):
    idx = pd.date_range("2024-01-01", periods=hours, freq="h")
    rng = np.random.default_rng(0)
    df = pd.DataFrame(index=idx)
    df["load_pseg"] = 5000 + 100 * np.arange(hours) % 977 + rng.normal(0, 10, hours)
    df["temp_composite"] = 10 + 15 * np.sin(np.arange(hours) / 24)
    return df


def test_lag_features_do_not_leak():
    df = add_model_features(_toy_frame(), "load_pseg")
    y = df["load_pseg"]
    assert (df["load_lag_48h"].dropna() == y.shift(48).dropna()).all()
    assert (df["load_lag_168h"].dropna() == y.shift(168).dropna()).all()
    # rolling mean must not include any hour newer than t-48
    rm = df["load_roll_mean_168h"].dropna()
    expected = y.shift(48).rolling(168).mean().dropna()
    pd.testing.assert_series_equal(rm, expected, check_names=False)


def test_prev_morning_is_prior_day():
    df = add_model_features(_toy_frame(), "load_pseg")
    ts = pd.Timestamp("2024-06-01 18:00")
    expected = df.loc[pd.Timestamp("2024-05-31 11:00"), "load_pseg"]
    assert df.loc[ts, "load_prev_morning"] == expected


def test_no_24h_load_lag_exists():
    df = add_model_features(_toy_frame(), "load_pseg")
    assert "load_lag_24h" not in df.columns
