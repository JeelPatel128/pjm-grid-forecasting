"""Ingest EIA API v2 data: EIA-930 hourly demand/forecast/net generation,
net generation by fuel type, and Henry Hub daily spot gas.

EIA-930 is preliminary as-is data; the quality module flags problems
rather than silently repairing them. The API key is read from .env and
never logged.
"""
import logging
import time

import pandas as pd
import requests

from src.config import EIA_API_KEY, EIA_RESPONDENT, HENRY_HUB_SERIES
from src.data.db import upsert_dataframe

log = logging.getLogger(__name__)

BASE = "https://api.eia.gov/v2"
PAGE = 5000


def _fetch_all(route: str, params: dict) -> pd.DataFrame:
    """Paginate an EIA v2 data route with offset/length."""
    frames = []
    offset = 0
    while True:
        q = dict(params, api_key=EIA_API_KEY, length=PAGE, offset=offset)
        for attempt in range(5):
            try:
                resp = requests.get(f"{BASE}/{route}/data/", params=q, timeout=120)
                resp.raise_for_status()
                payload = resp.json()["response"]
                break
            except (requests.RequestException, KeyError) as exc:
                wait = 2**attempt * 2
                log.warning("EIA %s retry %d in %ds (%s)", route, attempt + 1, wait, type(exc).__name__)
                time.sleep(wait)
        else:
            raise RuntimeError(f"EIA route {route} failed after retries")
        data = payload.get("data", [])
        if not data:
            break
        frames.append(pd.DataFrame(data))
        total = int(payload.get("total", 0))
        offset += PAGE
        if offset >= total:
            break
        time.sleep(0.3)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def ingest_region_data(start: str, end: str) -> int:
    """EIA-930: demand (D), day-ahead demand forecast (DF), net gen (NG)."""
    df = _fetch_all(
        "electricity/rto/region-data",
        {
            "frequency": "hourly",
            "data[0]": "value",
            "facets[respondent][]": EIA_RESPONDENT,
            "facets[type][]": ["D", "DF", "NG"],
            "start": f"{start}T00",
            "end": f"{end}T23",
        },
    )
    if df.empty:
        log.error("EIA region-data returned no rows")
        return 0
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    wide = df.pivot_table(index="period", columns="type", values="value", aggfunc="first")
    wide = wide.rename(columns={"D": "demand_mw", "DF": "demand_forecast_mw", "NG": "net_generation_mw"})
    out = wide.reset_index()
    out["timestamp_utc"] = pd.to_datetime(out["period"])
    out["respondent"] = EIA_RESPONDENT
    out = out[["timestamp_utc", "respondent"] + [c for c in ("demand_mw", "demand_forecast_mw", "net_generation_mw") if c in out]]
    n = upsert_dataframe(out, "eia_demand_hourly")
    log.info("EIA region-data done (%d hourly rows)", n)
    return n


def ingest_fuel_mix(start: str, end: str) -> int:
    """EIA-930 net generation by fuel type. Chunked yearly to keep each
    paginated pull modest."""
    total = 0
    years = range(int(start[:4]), int(end[:4]) + 1)
    for y in years:
        s = max(start, f"{y}-01-01")
        e = min(end, f"{y}-12-31")
        df = _fetch_all(
            "electricity/rto/fuel-type-data",
            {
                "frequency": "hourly",
                "data[0]": "value",
                "facets[respondent][]": EIA_RESPONDENT,
                "start": f"{s}T00",
                "end": f"{e}T23",
            },
        )
        if df.empty:
            log.warning("EIA fuel mix: no rows for %s", y)
            continue
        out = pd.DataFrame(
            {
                "timestamp_utc": pd.to_datetime(df["period"]),
                "respondent": EIA_RESPONDENT,
                "fuel_type": df["fueltype"],
                "generation_mw": pd.to_numeric(df["value"], errors="coerce"),
            }
        )
        total += upsert_dataframe(out, "eia_fuel_mix_hourly")
        log.info("EIA fuel mix %d done (%d rows total)", y, total)
    return total


def ingest_henry_hub(start: str, end: str) -> int:
    """Henry Hub daily spot (series RNGWHHD) via natural-gas/pri/fut route."""
    df = _fetch_all(
        "natural-gas/pri/fut",
        {
            "frequency": "daily",
            "data[0]": "value",
            "facets[series][]": HENRY_HUB_SERIES,
            "start": start,
            "end": end,
        },
    )
    if df.empty:
        log.error("EIA Henry Hub returned no rows")
        return 0
    out = pd.DataFrame(
        {
            "date": pd.to_datetime(df["period"]).dt.date,
            "henry_hub_usd_mmbtu": pd.to_numeric(df["value"], errors="coerce"),
        }
    ).dropna(subset=["henry_hub_usd_mmbtu"]).drop_duplicates(subset=["date"])
    n = upsert_dataframe(out, "gas_daily")
    log.info("Henry Hub done (%d daily rows)", n)
    return n
