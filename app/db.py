"""App-side read-only DB helpers. The app renders exclusively from the
local MySQL warehouse; it never calls an external API at render time."""
import pandas as pd
import streamlit as st

from src.data.db import read_sql


@st.cache_data(ttl=600)
def load_forecast_results(zone: str) -> pd.DataFrame:
    df = read_sql(
        "SELECT timestamp_utc, y_true, p50, p10, p90, seasonal_naive "
        "FROM load_forecast_results WHERE zone = :z ORDER BY timestamp_utc",
        params={"z": zone},
    )
    return df.set_index("timestamp_utc")


@st.cache_data(ttl=600)
def spike_results(variant: str) -> pd.DataFrame:
    df = read_sql(
        "SELECT timestamp_utc, y_true, prob, rt_lmp, spike_threshold "
        "FROM spike_results WHERE variant = :v ORDER BY timestamp_utc",
        params={"v": variant},
    )
    return df.set_index("timestamp_utc")


@st.cache_data(ttl=600)
def lmp(zone: str) -> pd.DataFrame:
    df = read_sql(
        "SELECT timestamp_utc, market, lmp FROM pjm_lmp_hourly WHERE zone = :z",
        params={"z": zone},
    )
    return df.pivot_table(index="timestamp_utc", columns="market", values="lmp")
