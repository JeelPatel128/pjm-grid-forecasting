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

**The plain-English story.** A day-ahead spike warning fires when several
stresses stack: PJM-wide **forecast load** is high (the grid is tight before
the day even starts), **cooling degree hours** say the afternoon will be hot
across the population centers, the **forecast load ramp** into the evening is
steep (thermal units must chase the ramp), **gas is expensive** (the marginal
unit's fuel sets the price ceiling higher), and the market has **spiked
recently** (trailing 30-day spike frequency captures regime persistence,
outages, and tight reserves that are invisible in public day-ahead data).
No single feature is decisive; the model prices the coincidence.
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
