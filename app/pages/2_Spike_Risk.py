import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.db import spike_results
from src.config import REPORTS_DIR

st.set_page_config(page_title="Spike Risk", page_icon=":rotating_light:", layout="wide")
st.title("Price Spike Risk")

variant = st.radio(
    "Information set", ["strict", "with_dalmp"], horizontal=True,
    help="strict: only pre-11:00 ET day-ahead info. with_dalmp: adds the cleared day-ahead price (known ~13:30 ET the day before).",
)
df = spike_results(variant)
if df.empty:
    st.warning("No stored spike predictions. Run: python -m src.models.spike_classifier")
    st.stop()

try:
    thr = json.loads((REPORTS_DIR / "phase2_operating_point.json").read_text())[variant]
except Exception:
    thr = 0.5
thr = st.slider("Operating threshold", 0.05, 0.95, float(thr), 0.05,
                help="Default is the frozen threshold tuned on the first half of the evaluation period.")

st.subheader("Latest available day")
last_day = df.index.max().normalize()
day = df.loc[last_day : last_day + pd.Timedelta(hours=23)]
fig = go.Figure()
colors = ["#e34948" if p >= thr else "#2a78d6" for p in day.prob]
fig.add_trace(go.Bar(x=day.index.hour, y=day.prob, marker_color=colors, name="spike probability"))
fig.add_hline(y=thr, line_dash="dash", line_color="#6b7280")
fig.update_layout(height=320, xaxis_title=f"hour of {last_day:%Y-%m-%d} (UTC)",
                  yaxis_title="probability", yaxis_range=[0, 1], margin=dict(l=10, r=10, t=20, b=10))
st.plotly_chart(fig, use_container_width=True)

st.subheader("Historical hit/miss timeline")
daily = df.resample("D").agg(spikes=("y_true", "sum"), max_prob=("prob", "max"), rt_max=("rt_lmp", "max"))
daily["alarm"] = (daily.max_prob >= thr).astype(int)
daily["outcome"] = "quiet, no alarm"
daily.loc[(daily.spikes > 0) & (daily.alarm == 1), "outcome"] = "hit (spike, alarmed)"
daily.loc[(daily.spikes > 0) & (daily.alarm == 0), "outcome"] = "miss (spike, silent)"
daily.loc[(daily.spikes == 0) & (daily.alarm == 1), "outcome"] = "false alarm"

hit_colors = {"hit (spike, alarmed)": "#008300", "miss (spike, silent)": "#e34948",
              "false alarm": "#eda100", "quiet, no alarm": "#d1d5db"}
fig2 = go.Figure()
for label, g in daily.groupby("outcome"):
    fig2.add_trace(go.Scatter(x=g.index, y=g.rt_max, mode="markers", name=label,
                              marker=dict(color=hit_colors[label], size=7),
                              hovertemplate="%{x|%Y-%m-%d}<br>max RT $%{y:,.0f}/MWh"))
fig2.update_layout(height=380, yaxis_title="daily max RT LMP ($/MWh)", yaxis_type="log",
                   legend=dict(orientation="h", y=1.1), margin=dict(l=10, r=10, t=20, b=10))
st.plotly_chart(fig2, use_container_width=True)

counts = daily.outcome.value_counts()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Hit days", int(counts.get("hit (spike, alarmed)", 0)))
c2.metric("Miss days", int(counts.get("miss (spike, silent)", 0)))
c3.metric("False alarm days", int(counts.get("false alarm", 0)))
c4.metric("Quiet days", int(counts.get("quiet, no alarm", 0)))
st.caption("A day counts as a spike day if any hour exceeded the rolling p95 threshold, and as an alarm day if any hourly probability crossed the operating threshold. All probabilities are out-of-sample.")
