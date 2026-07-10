"""Stretch: honest DART virtual-bid backtest driven by spike probability.

Rule: for every hour with out-of-sample spike probability >= threshold,
take a 1 MW increment (buy day-ahead, sell real-time), i.e. bet that RT
clears above DA. PnL per hour = RT - DA per MWh. No transaction costs,
no FTR/uplift charges, no bid rejection risk: stated plainly, this is
an upper bound on gross PnL, reported to show whether the signal has
economic content, not to claim a trading strategy.

Reports total and monthly PnL, hit rate, and the losing periods.
"""
import logging

import numpy as np
import pandas as pd

from src.config import PRIMARY_ZONE, REPORTS_DIR
from src.data.db import read_sql

log = logging.getLogger(__name__)


def main(threshold: float | None = None):
    logging.basicConfig(level=logging.INFO)
    res = read_sql(
        "SELECT timestamp_utc, prob FROM spike_results WHERE variant = 'strict' AND zone = :z",
        params={"z": PRIMARY_ZONE},
    ).set_index("timestamp_utc")
    lmp = read_sql(
        "SELECT timestamp_utc, market, lmp FROM pjm_lmp_hourly WHERE zone = :z",
        params={"z": PRIMARY_ZONE},
    ).pivot_table(index="timestamp_utc", columns="market", values="lmp")
    df = res.join(lmp.rename(columns={"DAY_AHEAD": "da", "REAL_TIME": "rt"}), how="inner").dropna()

    if threshold is None:
        import json
        threshold = json.loads((REPORTS_DIR / "phase2_operating_point.json").read_text())["strict"]

    df["traded"] = df.prob >= threshold
    df["pnl"] = np.where(df.traded, df.rt - df.da, 0.0)
    traded = df[df.traded]
    monthly = df.pnl.resample("MS").sum()

    lines = [
        "# DART Virtual Bid Backtest (stretch)",
        "",
        "Rule: 1 MW increment (buy DA, sell RT) whenever the strict spike",
        f"probability >= {threshold:.2f}. Gross PnL, no transaction costs, no",
        "bid rejection modeling: an upper bound used to test whether the",
        "signal carries economic content, not a strategy claim.",
        "",
        f"- Hours evaluated: {len(df):,}",
        f"- Hours traded: {len(traded):,} ({len(traded) / len(df):.1%})",
        f"- Gross PnL: ${df.pnl.sum():,.0f} per MW of bid size",
        f"- Hit rate (RT > DA when traded): {(traded.rt > traded.da).mean():.1%}",
        f"- Mean PnL per traded hour: ${traded.pnl.mean():,.2f}",
        f"- Worst single hour: ${traded.pnl.min():,.0f}",
        f"- Losing months: {int((monthly < 0).sum())} of {monthly.notna().sum()}",
        "",
        "## Monthly PnL ($ per MW)",
        "",
        monthly.round(0).to_frame("pnl_usd").to_markdown(),
        "",
        "## Honest reading",
        "",
    ] + (
        [
            "The rule loses money, and that is the finding. The classifier",
            "predicts real-time capacity stress, and it does that well, but in",
            "the hours it flags, the day-ahead market has usually priced the",
            "same stress already (the with_dalmp variant's strength as a",
            "feature is this trade's weakness as an edge). Beating DA-vs-RT",
            "requires forecasting the market's ERROR, not the stress itself.",
            "The classifier's economic value is where Phase 3 put it: hedging",
            "and operational readiness for the load side, not virtual bidding.",
        ]
        if df.pnl.sum() < 0
        else [
            "The rule is gross-profitable before costs, but the losing months",
            "show the edge is thin and regime dependent; the classifier is a",
            "risk flag, not a trading system.",
        ]
    )
    (REPORTS_DIR / "dart_backtest.md").write_text("\n".join(lines))
    print("\n".join(lines[:16]))
    print("\nwritten to reports/dart_backtest.md")


if __name__ == "__main__":
    main()
