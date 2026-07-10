import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st

from src.config import REPORTS_DIR

st.set_page_config(page_title="Anatomy", page_icon=":mag:", layout="wide")
st.title("Anatomy of a Spike")

st.markdown(
    """
The spike classifier is an XGBoost model, and SHAP decomposes every prediction
into per-feature contributions. Below is what the model actually learned,
translated from the plots.

**The plain-English story, from the actual SHAP values.** The two dominant
drivers are PJM's **day-ahead forecast load** for the Mid-Atlantic region and
for the RTO: when the grid expects a tight day, spike risk is already loaded
before real time begins. The third driver is unexpected and the most
interesting: the **hydro share of generation two days earlier**. Hydro is
PJM's flexible scarcity resource, dispatched hardest when the system is
stressed, so seeing it run hot 48 hours ago is a footprint of ongoing
capacity stress. **Cold, not just heat, matters**: low 24h max temperature
with **expensive gas** flags winter morning spikes (gas-fired marginal units
with heating demand), while summer risk arrives mostly through the forecast
load channel. One honest artifact: because the spike label adapts (rolling
p95), a month full of spikes RAISES the bar, so high trailing spike frequency
reads as mildly negative. No single feature is decisive; the model prices
the coincidence of stresses.
"""
)

figures = REPORTS_DIR / "figures"
variant = st.radio("Variant", ["strict", "with_dalmp"], horizontal=True)

summary = figures / f"phase2_shap_summary_{variant}.png"
if summary.exists():
    st.subheader("SHAP summary (each dot is one hour)")
    st.image(str(summary))
    st.caption(
        "Read: features sorted by influence; position right of center pushes the hour "
        "toward spike. Color is the feature's value (red high, blue low)."
    )
else:
    st.warning("Run python -m src.models.spike_classifier to generate SHAP plots.")

deps = sorted(figures.glob(f"phase2_shap_dep_{variant}_*.png"))
if deps:
    st.subheader("Top drivers, one at a time")
    cols = st.columns(2)
    for i, p in enumerate(deps):
        feat = p.stem.replace(f"phase2_shap_dep_{variant}_", "")
        with cols[i % 2]:
            st.markdown(f"**{feat}**")
            st.image(str(p))

st.markdown("Full metrics and protocol: see reports/model_card.md in the repository.")
