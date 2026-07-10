import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from src.data.db import read_sql

st.set_page_config(page_title="PJM Grid Analytics", page_icon=":zap:", layout="wide")

st.title("PJM Grid Demand Forecasting and Price Spike Anatomy")
st.markdown(
    """
Probabilistic day-ahead load forecasts and rare-event price spike risk for the
**PSEG zone** (northern New Jersey) of PJM, built on public data: PJM Data Miner 2,
EIA-930, EIA Henry Hub, and Open-Meteo ERA5 weather.

**Why now:** PJM demand is climbing for the first time in a decade, driven by the
data center buildout, and the 2025/2026 and 2026/2027 capacity auctions cleared at
record prices. Forecast error and spike risk are where that stress shows up hourly.

Use the sidebar to navigate:
- **Forecast**: day-ahead load forecast vs actual with p10/p90 uncertainty bands
- **Spike Risk**: hour-by-hour spike probability and the historical hit/miss record
- **Anatomy**: what drives a spike, via SHAP, in plain English
- **Case Study**: the model walked hour by hour through an extreme event

Everything renders from the local MySQL warehouse. To pull fresh data run
`python refresh_data.py`, then retrain with the model scripts (see README).
"""
)

try:
    cov = read_sql(
        "SELECT MIN(timestamp_utc) a, MAX(timestamp_utc) b, COUNT(*) n FROM pjm_lmp_hourly"
    ).iloc[0]
    c1, c2, c3 = st.columns(3)
    c1.metric("LMP hours in warehouse", f"{int(cov['n']):,}")
    c2.metric("Coverage from", str(cov["a"])[:10])
    c3.metric("Coverage to", str(cov["b"])[:10])
except Exception as exc:
    st.error(f"Database not reachable: {exc}. Check .env and run `make ingest`.")
