import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from app.db import spike_results
from src.config import REPORTS_DIR

st.set_page_config(page_title="Case Study", page_icon=":fire:", layout="wide")
st.title("Event Case Study")

df = spike_results("strict")
if df.empty:
    st.warning("Run phase 2 and 3 scripts first.")
    st.stop()

# same programmatic event pick as src/evaluation/case_study.py
daily = df.rt_lmp.resample("D").mean()
end = daily.rolling(5).mean().idxmax() + pd.Timedelta(days=1)
start_default = end - pd.Timedelta(days=5)

c0, c1 = st.columns(2)
start = pd.Timestamp(c0.date_input("Window start", start_default.date()))
days = c1.slider("Days", 2, 14, 5)
ev = df.loc[start : start + pd.Timedelta(days=days)]

try:
    thr_default = json.loads((REPORTS_DIR / "phase2_operating_point.json").read_text())["strict"]
except Exception:
    thr_default = 0.5
thr = st.slider("Operating threshold", 0.05, 0.95, float(thr_default), 0.05)

alarm = ev.prob >= thr
hits = int((alarm & (ev.y_true == 1)).sum())
spikes = int(ev.y_true.sum())
fa = int((alarm & (ev.y_true == 0)).sum())
c1, c2, c3 = st.columns(3)
c1.metric("Spike hours in window", spikes)
c2.metric("Caught at this threshold", f"{hits} ({hits / max(spikes, 1):.0%})")
c3.metric("False alarms", fa)

fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.65, 0.35], vertical_spacing=0.06)
fig.add_trace(go.Scatter(x=ev.index, y=ev.rt_lmp, name="RT LMP", line=dict(color="#2a78d6", width=2)), row=1, col=1)
fig.add_trace(go.Scatter(x=ev.index, y=ev.spike_threshold, name="spike threshold",
                         line=dict(color="#6b7280", dash="dash", width=1.2)), row=1, col=1)
sp = ev[ev.y_true == 1]
fig.add_trace(go.Scatter(x=sp.index, y=sp.rt_lmp, mode="markers", name="spike hour",
                         marker=dict(color="#e34948", size=8)), row=1, col=1)
fig.add_trace(go.Bar(x=ev.index, y=ev.prob, name="spike probability",
                     marker_color=["#e34948" if a else "#eb6834" for a in alarm], opacity=0.85), row=2, col=1)
fig.add_hline(y=thr, line_dash="dash", line_color="#6b7280", row=2, col=1)
fig.update_yaxes(title_text="$/MWh", row=1, col=1)
fig.update_yaxes(title_text="probability", range=[0, 1], row=2, col=1)
fig.update_layout(height=620, hovermode="x unified", legend=dict(orientation="h", y=1.06),
                  margin=dict(l=10, r=10, t=30, b=10))
st.plotly_chart(fig, use_container_width=True)

st.caption(
    "Every probability shown is out-of-sample: the model was trained only on months "
    "before the one it is predicting. The written narrative, including where the model "
    "failed, is in reports/case_study.md."
)
