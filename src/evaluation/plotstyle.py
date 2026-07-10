"""Shared plot style: one palette, fixed slot order, recessive axes.

Palette is the validated categorical set from the project style guide
(CVD-checked, worst adjacent pair delta-E 24). Slots are assigned by
entity in fixed order, never cycled.
"""
import matplotlib as mpl

PALETTE = {
    "blue": "#2a78d6",     # slot 1: primary series (actual / PSEG)
    "aqua": "#1baf7a",     # slot 2: secondary series
    "yellow": "#eda100",   # slot 3: forecast overlays
    "green": "#008300",    # slot 4
    "violet": "#4a3aa7",   # slot 5
    "red": "#e34948",      # slot 6: spikes / exceedances only
    "orange": "#eb6834",   # slot 8: model prediction overlays
}
SERIES_ORDER = ["blue", "aqua", "yellow", "green", "violet", "red", "orange"]
INK = "#1f2937"
MUTED = "#6b7280"
GRID = "#e5e7eb"


def apply_style():
    mpl.rcParams.update(
        {
            "axes.prop_cycle": mpl.cycler(color=[PALETTE[k] for k in SERIES_ORDER]),
            "axes.edgecolor": GRID,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "lines.linewidth": 1.8,
            "font.size": 10,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
        }
    )
