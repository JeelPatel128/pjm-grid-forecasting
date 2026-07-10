"""Idempotency test: upserting the same rows twice must not duplicate."""
import pandas as pd
import pytest
from sqlalchemy import text

from src.data.db import get_engine, upsert_dataframe


@pytest.fixture()
def temp_table():
    eng = get_engine()
    with eng.begin() as conn:
        conn.execute(text(
            "CREATE TABLE IF NOT EXISTS _test_upsert ("
            "timestamp_utc DATETIME NOT NULL, zone VARCHAR(16) NOT NULL, "
            "v DOUBLE NULL, PRIMARY KEY (timestamp_utc, zone))"
        ))
        conn.execute(text("TRUNCATE _test_upsert"))
    yield "_test_upsert"
    with eng.begin() as conn:
        conn.execute(text("DROP TABLE _test_upsert"))


def test_upsert_idempotent(temp_table):
    df = pd.DataFrame(
        {
            "timestamp_utc": pd.date_range("2025-01-01", periods=5, freq="h"),
            "zone": "TEST",
            "v": [1.0, 2.0, None, 4.0, 5.0],
        }
    )
    upsert_dataframe(df, temp_table)
    upsert_dataframe(df.assign(v=[1.0, 2.5, None, 4.0, 5.0]), temp_table)
    eng = get_engine()
    out = pd.read_sql(text(f"SELECT * FROM {temp_table} ORDER BY timestamp_utc"), eng)
    assert len(out) == 5
    assert out["v"].iloc[1] == 2.5
    assert pd.isna(out["v"].iloc[2])
