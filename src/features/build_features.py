"""Assemble the hourly modeling frame from MySQL.

Leakage discipline (applies to every feature):
The day-ahead forecast for target day D is issued the morning of D-1
(PJM's day-ahead market closes 11:00 ET). Every feature must be known
at that issue time.
  - Load lags: 48h and 168h only. A 24h lag would reference hours of
    D-1 that have not happened yet at issue time, so it is excluded.
    load_prev_morning captures the freshest observable load instead.
  - Fuel mix shares: lagged 48h for the same reason.
  - Henry Hub gas: prior DAY's daily price, forward-filled to hours.
  - Weather: ERA5 realized weather stands in for a day-ahead weather
    forecast (standard backtest practice; documented limitation).
  - EIA-930 day-ahead demand forecast and PJM's published day-ahead
    forecast vintage are genuinely day-ahead products, included as-is.
"""
import holidays as holidays_lib
import numpy as np
import pandas as pd

from src.data.db import read_sql

COMFORT_TEMP_C = 18.3  # 65F base for degree-hour features


def _weather_wide() -> pd.DataFrame:
    w = read_sql("SELECT timestamp_utc, city, temp_c, humidity_pct FROM weather_hourly")
    dim = read_sql("SELECT city, pop_weight FROM dim_weather_city").set_index("city")["pop_weight"]
    temp = w.pivot_table(index="timestamp_utc", columns="city", values="temp_c")
    temp.columns = [f"temp_{c}" for c in temp.columns]
    weights = {f"temp_{c}": wt for c, wt in dim.items()}
    wsum = sum(weights.get(c, 0) for c in temp.columns)
    temp["temp_composite"] = sum(temp[c] * weights.get(c, 0) for c in temp.columns if c in weights) / wsum
    hum = w.pivot_table(index="timestamp_utc", columns="city", values="humidity_pct")
    temp["humidity_composite"] = sum(hum[c] * dim.get(c, 0) for c in hum.columns) / dim.reindex(hum.columns).sum()
    return temp


def build_hourly_frame() -> pd.DataFrame:
    """One row per UTC hour with targets, forecasts, weather, gas, fuel mix."""
    load = read_sql("SELECT timestamp_utc, zone, load_mw, quality_flag FROM pjm_load_hourly")
    load_wide = load.pivot_table(index="timestamp_utc", columns="zone", values="load_mw")
    load_wide.columns = [f"load_{c.lower().replace('-', '_')}" for c in load_wide.columns]

    eia = read_sql(
        "SELECT timestamp_utc, demand_mw, demand_forecast_mw, net_generation_mw, quality_flag "
        "FROM eia_demand_hourly"
    ).set_index("timestamp_utc")
    eia = eia.rename(
        columns={
            "demand_mw": "load_rto_eia",
            "demand_forecast_mw": "eia_da_forecast",
            "net_generation_mw": "net_gen_rto",
            "quality_flag": "eia_quality_flag",
        }
    )

    fc = read_sql("SELECT timestamp_utc, forecast_area, forecast_mw FROM pjm_load_forecast_hourly")
    fc_wide = fc.pivot_table(index="timestamp_utc", columns="forecast_area", values="forecast_mw")
    fc_wide.columns = [f"pjm_fc_{c.lower().replace('-', '_')}" for c in fc_wide.columns]

    lmp = read_sql("SELECT timestamp_utc, zone, market, lmp FROM pjm_lmp_hourly")
    lmp["col"] = (
        lmp["market"].map({"DAY_AHEAD": "da", "REAL_TIME": "rt"})
        + "_lmp_"
        + lmp["zone"].str.lower().str.replace("-", "_").str.replace(" ", "_")
    )
    lmp_wide = lmp.pivot_table(index="timestamp_utc", columns="col", values="lmp")

    fuel = read_sql("SELECT timestamp_utc, fuel_type, generation_mw FROM eia_fuel_mix_hourly")
    fuel_wide = fuel.pivot_table(index="timestamp_utc", columns="fuel_type", values="generation_mw")
    fuel_total = fuel_wide.sum(axis=1)
    shares = pd.DataFrame(index=fuel_wide.index)
    for ft in ("NG", "COL", "NUC", "WND", "SUN", "WAT", "OIL"):
        if ft in fuel_wide:
            shares[f"share_{ft.lower()}"] = fuel_wide[ft] / fuel_total

    gas = read_sql("SELECT date, henry_hub_usd_mmbtu FROM gas_daily")
    gas["date"] = pd.to_datetime(gas["date"])
    gas = gas.set_index("date").sort_index()
    # lag one day THEN forward-fill: hour H of day D sees at best D-1's print
    gas_daily_lag = gas["henry_hub_usd_mmbtu"].shift(1)

    weather = _weather_wide()

    df = load_wide.join([eia, fc_wide, lmp_wide, shares, weather], how="outer").sort_index()
    df.index.name = "timestamp_utc"

    # EIA-930 carries occasional int32-overflow artifacts (observed:
    # 2.1e9 MW demand on 2021-10-19). Physically impossible PJM RTO
    # values are masked to NaN for modeling; the raw rows stay in MySQL
    # with quality_flag set by the quality module, never deleted.
    for col in ("load_rto_eia", "eia_da_forecast", "net_gen_rto"):
        if col in df.columns:
            df.loc[(df[col] < 30_000) | (df[col] > 250_000), col] = np.nan

    gas_hourly = gas_daily_lag.reindex(df.index.normalize()).ffill()
    df["gas_hh_lag1d"] = gas_hourly.values

    return df


def add_model_features(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    """Calendar, weather-derived, and lag features for one target series."""
    out = df.copy()
    idx = out.index

    # calendar (US Eastern local time drives human load patterns)
    local = idx.tz_localize("UTC").tz_convert("US/Eastern")
    out["hour"] = local.hour
    out["dow"] = local.dayofweek
    out["month"] = local.month
    out["doy"] = local.dayofyear
    out["is_weekend"] = (local.dayofweek >= 5).astype(int)
    us_hol = holidays_lib.UnitedStates(years=range(idx.min().year, idx.max().year + 2))
    out["is_holiday"] = pd.Series(local.date, index=idx).map(lambda d: d in us_hol).astype(int)
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24)
    out["doy_sin"] = np.sin(2 * np.pi * out["doy"] / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * out["doy"] / 365.25)

    # weather-derived
    t = out["temp_composite"]
    out["cdh"] = (t - COMFORT_TEMP_C).clip(lower=0)
    out["hdh"] = (COMFORT_TEMP_C - t).clip(lower=0)
    out["temp_lag_24h"] = t.shift(24)
    out["temp_roll_max_24h"] = t.rolling(24).max()
    out["temp_roll_min_24h"] = t.rolling(24).min()

    # target lags, leakage-safe for a day-ahead issue time (see module doc)
    y = out[target_col]
    out["load_lag_48h"] = y.shift(48)
    out["load_lag_168h"] = y.shift(168)
    out["load_roll_mean_168h"] = y.shift(48).rolling(168).mean()

    # freshest observable load at issue time: prior day 11:00 UTC (~06-07 ET)
    daily_morning = y[idx.hour == 11]
    morning_by_date = pd.Series(daily_morning.values, index=daily_morning.index.normalize())
    out["load_prev_morning"] = morning_by_date.reindex(idx.normalize() - pd.Timedelta(days=1)).values

    # fuel mix lagged 48h
    for c in [c for c in out.columns if c.startswith("share_")]:
        out[f"{c}_lag48"] = out[c].shift(48)

    return out


CALENDAR_FEATURES = [
    "hour", "dow", "month", "is_weekend", "is_holiday",
    "hour_sin", "hour_cos", "doy_sin", "doy_cos",
]
WEATHER_FEATURES = [
    "temp_composite", "humidity_composite", "cdh", "hdh",
    "temp_lag_24h", "temp_roll_max_24h", "temp_roll_min_24h",
    "temp_newark_nj", "temp_philadelphia_pa", "temp_chicago_il", "temp_dulles_va",
]
LAG_FEATURES = ["load_lag_48h", "load_lag_168h", "load_roll_mean_168h", "load_prev_morning"]
