"""Data quality checks: flag, never silently drop or repair.

EIA-930 is preliminary as-is data, so demand series get the strictest
treatment. Flags written to each table's quality_flag column:
  ok, missing_gap_neighbor, zero_or_negative, outlier_mad
Outliers use a rolling median absolute deviation (MAD) rule: a point
more than 6 robust sigmas from the trailing 30-day rolling median is
flagged. 6 sigmas is deliberately loose so genuine heat-wave peaks are
kept; the goal is catching telemetry glitches, not extreme weather.
"""
import logging
from datetime import datetime

import numpy as np
import pandas as pd
from sqlalchemy import text

from src.config import REPORTS_DIR
from src.data.db import get_engine, read_sql

log = logging.getLogger(__name__)

MAD_WINDOW_HOURS = 24 * 30
MAD_SIGMAS = 6.0

# table -> (entity columns, value column, allow_negative)
SERIES = {
    "eia_demand_hourly": (["respondent"], "demand_mw", False),
    "pjm_load_hourly": (["zone"], "load_mw", False),
    "pjm_lmp_hourly": (["zone", "market"], "lmp", True),
    "weather_hourly": (["city"], "temp_c", True),
    "gas_daily": ([], "henry_hub_usd_mmbtu", False),
}


def _flag_series(df: pd.DataFrame, value_col: str, allow_negative: bool, freq: str) -> pd.DataFrame:
    """Return rows whose flag differs from ok, plus a gap summary row set."""
    df = df.sort_values("ts").reset_index(drop=True)
    flags = pd.Series("ok", index=df.index)

    if not allow_negative:
        bad = (df[value_col] <= 0) | df[value_col].isna()
        flags[bad] = "zero_or_negative"

    med = df[value_col].rolling(MAD_WINDOW_HOURS, min_periods=24 * 7).median()
    mad = (df[value_col] - med).abs().rolling(MAD_WINDOW_HOURS, min_periods=24 * 7).median()
    robust_sigma = 1.4826 * mad
    with np.errstate(invalid="ignore", divide="ignore"):
        z = (df[value_col] - med).abs() / robust_sigma.replace(0, np.nan)
    outlier = (z > MAD_SIGMAS) & (flags == "ok")
    flags[outlier] = "outlier_mad"

    df["quality_flag"] = flags
    full_index = pd.date_range(df["ts"].min(), df["ts"].max(), freq=freq)
    missing = full_index.difference(pd.DatetimeIndex(df["ts"]))
    return df, missing


def run_quality_checks() -> str:
    eng = get_engine()
    lines = [
        "# Data Quality Report",
        "",
        f"Generated: {datetime.utcnow():%Y-%m-%d %H:%M} UTC",
        "",
        "EIA-930 is preliminary as-is data; PJM settlement data is stronger but",
        "not immune to gaps. Policy: flag, never silently drop or impute.",
        "Outlier rule: rolling 30-day MAD, threshold 6 robust sigmas (loose on",
        "purpose so real heat-wave peaks survive; targets telemetry glitches).",
        "",
    ]
    for table, (entity_cols, value_col, allow_neg) in SERIES.items():
        ts_col = "date" if table == "gas_daily" else "timestamp_utc"
        freq = "D" if table == "gas_daily" else "h"
        select_entities = "".join(f", `{c}`" for c in entity_cols)
        data = read_sql(f"SELECT `{ts_col}` AS ts, `{value_col}`{select_entities} FROM {table}")
        if data.empty:
            lines.append(f"## {table}\n\nEMPTY TABLE\n")
            continue
        data["ts"] = pd.to_datetime(data["ts"])
        lines.append(f"## {table}")
        lines.append("")
        groups = data.groupby(entity_cols) if entity_cols else [((), data)]
        for entity, g in groups:
            entity = entity if isinstance(entity, tuple) else (entity,)
            label = " / ".join(str(e) for e in entity) if entity else "all"
            flagged, missing = _flag_series(g.copy(), value_col, allow_neg, freq)
            n_bad = int((flagged["quality_flag"] != "ok").sum())
            lines.append(
                f"- **{label}**: {len(g):,} rows, {g['ts'].min():%Y-%m-%d} to "
                f"{g['ts'].max():%Y-%m-%d}, {len(missing)} missing {freq}-periods, "
                f"{n_bad:,} flagged ({n_bad / len(g):.2%})"
            )
            bad_rows = flagged[flagged["quality_flag"] != "ok"]
            if not bad_rows.empty:
                where_entity = "".join(f" AND `{c}` = :e_{c}" for c in entity_cols)
                stmt = text(
                    f"UPDATE {table} SET quality_flag = :flag "
                    f"WHERE `{ts_col}` = :ts{where_entity}"
                )
                with eng.begin() as conn:
                    for _, r in bad_rows.iterrows():
                        params = {"flag": r["quality_flag"], "ts": r["ts"].to_pydatetime()}
                        params.update({f"e_{c}": v for c, v in zip(entity_cols, entity)})
                        conn.execute(stmt, params)
            if len(missing) > 0 and len(missing) <= 50:
                lines.append(f"  - missing periods: {[str(m) for m in missing[:50]]}")
            elif len(missing) > 50:
                lines.append(f"  - missing periods: {len(missing)} (first: {missing[0]}, last: {missing[-1]})")
        lines.append("")

    REPORTS_DIR.mkdir(exist_ok=True)
    report_path = REPORTS_DIR / "data_quality_report.md"
    report_path.write_text("\n".join(lines))
    log.info("wrote %s", report_path)
    return str(report_path)
