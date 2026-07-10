"""MySQL access layer: engine factory, schema DDL, and idempotent upserts.

Every fact table has a natural primary key on (timestamp, entity) so that
re-running any ingestion script updates in place instead of duplicating.
"""
import logging

import pandas as pd
from sqlalchemy import create_engine, text

from src.config import DB

log = logging.getLogger(__name__)

_ENGINE = None


def get_engine():
    global _ENGINE
    if _ENGINE is None:
        url = (
            f"mysql+pymysql://{DB['user']}:{DB['password']}@"
            f"{DB['host']}:{DB['port']}/{DB['name']}?charset=utf8mb4"
        )
        _ENGINE = create_engine(url, pool_pre_ping=True)
    return _ENGINE


DDL = [
    # EIA-930 hourly: demand, day-ahead demand forecast, net generation
    """
    CREATE TABLE IF NOT EXISTS eia_demand_hourly (
        timestamp_utc DATETIME NOT NULL,
        respondent VARCHAR(16) NOT NULL,
        demand_mw DOUBLE NULL,
        demand_forecast_mw DOUBLE NULL,
        net_generation_mw DOUBLE NULL,
        quality_flag VARCHAR(32) NOT NULL DEFAULT 'ok',
        PRIMARY KEY (timestamp_utc, respondent)
    )
    """,
    # EIA-930 hourly net generation by fuel type
    """
    CREATE TABLE IF NOT EXISTS eia_fuel_mix_hourly (
        timestamp_utc DATETIME NOT NULL,
        respondent VARCHAR(16) NOT NULL,
        fuel_type VARCHAR(16) NOT NULL,
        generation_mw DOUBLE NULL,
        PRIMARY KEY (timestamp_utc, respondent, fuel_type)
    )
    """,
    # PJM hourly LMP, day-ahead and real-time markets in one table
    """
    CREATE TABLE IF NOT EXISTS pjm_lmp_hourly (
        timestamp_utc DATETIME NOT NULL,
        zone VARCHAR(32) NOT NULL,
        market VARCHAR(16) NOT NULL,
        lmp DOUBLE NULL,
        energy DOUBLE NULL,
        congestion DOUBLE NULL,
        loss DOUBLE NULL,
        quality_flag VARCHAR(32) NOT NULL DEFAULT 'ok',
        PRIMARY KEY (timestamp_utc, zone, market)
    )
    """,
    # PJM actual metered load by zone
    """
    CREATE TABLE IF NOT EXISTS pjm_load_hourly (
        timestamp_utc DATETIME NOT NULL,
        zone VARCHAR(32) NOT NULL,
        load_mw DOUBLE NULL,
        quality_flag VARCHAR(32) NOT NULL DEFAULT 'ok',
        PRIMARY KEY (timestamp_utc, zone)
    )
    """,
    # PJM published load forecast by forecast area
    """
    CREATE TABLE IF NOT EXISTS pjm_load_forecast_hourly (
        timestamp_utc DATETIME NOT NULL,
        forecast_area VARCHAR(32) NOT NULL,
        forecast_mw DOUBLE NULL,
        PRIMARY KEY (timestamp_utc, forecast_area)
    )
    """,
    # Open-Meteo ERA5 hourly weather per city
    """
    CREATE TABLE IF NOT EXISTS weather_hourly (
        timestamp_utc DATETIME NOT NULL,
        city VARCHAR(32) NOT NULL,
        temp_c DOUBLE NULL,
        humidity_pct DOUBLE NULL,
        wind_speed_kmh DOUBLE NULL,
        quality_flag VARCHAR(32) NOT NULL DEFAULT 'ok',
        PRIMARY KEY (timestamp_utc, city)
    )
    """,
    # Henry Hub daily spot
    """
    CREATE TABLE IF NOT EXISTS gas_daily (
        date DATE NOT NULL,
        henry_hub_usd_mmbtu DOUBLE NULL,
        quality_flag VARCHAR(32) NOT NULL DEFAULT 'ok',
        PRIMARY KEY (date)
    )
    """,
    # Reference table: city metadata and composite weights
    """
    CREATE TABLE IF NOT EXISTS dim_weather_city (
        city VARCHAR(32) NOT NULL,
        lat DOUBLE NOT NULL,
        lon DOUBLE NOT NULL,
        pop_weight DOUBLE NOT NULL,
        PRIMARY KEY (city)
    )
    """,
]


def create_schema():
    eng = get_engine()
    with eng.begin() as conn:
        for stmt in DDL:
            conn.execute(text(stmt))
    log.info("schema ensured (%d tables)", len(DDL))


def upsert_dataframe(df: pd.DataFrame, table: str, chunk_size: int = 5000) -> int:
    """Idempotent bulk upsert: INSERT ... ON DUPLICATE KEY UPDATE.

    Returns number of rows sent (MySQL counts updates as 2, so we report
    input rows, not the driver rowcount).
    """
    if df.empty:
        return 0
    # cast to object first, otherwise float columns coerce None back to NaN
    # and PyMySQL rejects nan
    df = df.astype(object).where(pd.notnull(df), None)
    cols = list(df.columns)
    col_sql = ", ".join(f"`{c}`" for c in cols)
    placeholders = ", ".join(f":{c}" for c in cols)
    updates = ", ".join(f"`{c}`=VALUES(`{c}`)" for c in cols)
    stmt = text(
        f"INSERT INTO `{table}` ({col_sql}) VALUES ({placeholders}) "
        f"ON DUPLICATE KEY UPDATE {updates}"
    )
    eng = get_engine()
    records = df.to_dict("records")
    with eng.begin() as conn:
        for i in range(0, len(records), chunk_size):
            conn.execute(stmt, records[i : i + chunk_size])
    return len(records)


def read_sql(query: str, **kwargs) -> pd.DataFrame:
    return pd.read_sql(text(query), get_engine(), **kwargs)
