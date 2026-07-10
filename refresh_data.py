"""Incremental data refresh: pulls from the last stored timestamp forward
and re-runs quality checks. The Streamlit app itself never calls APIs.

Usage: python refresh_data.py
"""
import subprocess
import sys
from datetime import date, timedelta

from src.data.db import read_sql

lookback_floor = date.today() - timedelta(days=14)
last = read_sql("SELECT MAX(timestamp_utc) m FROM pjm_lmp_hourly").iloc[0]["m"]
start = lookback_floor if last is None else min(last.date() - timedelta(days=2), lookback_floor)
print(f"refreshing from {start} (2-day overlap re-upserts revised preliminary data)")
sys.exit(
    subprocess.call(
        [sys.executable, "-m", "src.data.run_all", "--start", str(start)]
    )
)
