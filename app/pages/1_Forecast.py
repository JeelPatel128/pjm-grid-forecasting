import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.db import load_forecast_results
from src.evaluation.metrics import mape, rmse

st.set_page_config(page_title="Forecast", page_icon=":chart_with_upwards_trend:", layout="wide")
st.title("Day-Ahead Load Forecast")

ZONES = {"PSEG zone (metered load)": "pseg", "PJM RTO (EIA-930 demand)": "rto"}
zone_label = st.selectbox("Zone", list(ZONES))
zone = ZONES[zone_label]

df = load_forecast_results(zone)
if df.empty:
    st.warning("No stored forecasts. Run: python -m src.models.load_forecast")
    st.stop()

days = st.slider("Window (days, ending at latest data)", 3, 60, 14)
sub = df.loc[df.index.max() - pd.Timedelta(days=days):]

c1, c2, c3 = st.columns(3)
ok = sub.dropna(subset=["y_true", "p50"])
c1.metric("MAPE over window", f"{mape(ok.y_true, ok.p50):.2f}%")
c2.metric("RMSE over window", f"{rmse(ok.y_true, ok.p50):,.0f} MW")
cover = ((ok.y_true >= ok.p10) & (ok.y_true <= ok.p90)).mean()
c3.metric("p10-p90 coverage", f"{cover:.0%}", help="Target: 80%. All forecasts are out-of-sample walk-forward.")

fig = go.Figure()
fig.add_trace(go.Scatter(x=sub.index, y=sub.p90, name="p90", line=dict(width=0), showlegend=False, hoverinfo="skip"))
fig.add_trace(go.Scatter(x=sub.index, y=sub.p10, name="p10-p90 band", fill="tonexty",
                         fillcolor="rgba(42,120,214,0.18)", line=dict(width=0)))
fig.add_trace(go.Scatter(x=sub.index, y=sub.y_true, name="actual", line=dict(color="#2a78d6", width=2)))
fig.add_trace(go.Scatter(x=sub.index, y=sub.p50, name="forecast (p50)", line=dict(color="#eb6834", width=1.8)))
fig.update_layout(height=480, yaxis_title="MW", legend=dict(orientation="h", y=1.08),
                  margin=dict(l=10, r=10, t=30, b=10), hovermode="x unified")
st.plotly_chart(fig, width="stretch")

st.caption(
    "Forecasts are strictly out-of-sample: each month is predicted by a model trained "
    "only on prior history. The band is an XGBoost quantile (pinball loss) p10/p90 interval, "
    "conformally calibrated walk-forward using only prior months' out-of-sample errors "
    "(nominal 80% target, ~65% empirical coverage; the gap concentrates in record-setting "
    "months and is documented rather than tuned away). Features respect a day-ahead "
    "information set: no same-day load lags, prior-day gas price, published day-ahead "
    "forecasts only."
)
