"""Ingest Open-Meteo Historical Weather (ERA5 reanalysis), hourly, UTC.

Free, no key. One request per city-year keeps responses small and
restartable.
"""
import logging
import time

import pandas as pd
import requests

from src.config import WEATHER_CITIES
from src.data.db import upsert_dataframe

log = logging.getLogger(__name__)

URL = "https://archive-api.open-meteo.com/v1/archive"
HOURLY_VARS = "temperature_2m,relative_humidity_2m,wind_speed_10m"


def ingest_weather(start: str, end: str) -> int:
    total = 0
    for city, meta in WEATHER_CITIES.items():
        for y in range(int(start[:4]), int(end[:4]) + 1):
            s = max(start, f"{y}-01-01")
            e = min(end, f"{y}-12-31")
            for attempt in range(5):
                try:
                    resp = requests.get(
                        URL,
                        params={
                            "latitude": meta["lat"],
                            "longitude": meta["lon"],
                            "start_date": s,
                            "end_date": e,
                            "hourly": HOURLY_VARS,
                            "timezone": "UTC",
                        },
                        timeout=120,
                    )
                    resp.raise_for_status()
                    hourly = resp.json()["hourly"]
                    break
                except (requests.RequestException, KeyError) as exc:
                    wait = 2**attempt * 3
                    log.warning("open-meteo %s %s retry in %ds (%s)", city, y, wait, exc)
                    time.sleep(wait)
            else:
                log.error("open-meteo failed for %s %s, skipping (never fabricated)", city, y)
                continue
            df = pd.DataFrame(
                {
                    "timestamp_utc": pd.to_datetime(hourly["time"]),
                    "city": city,
                    "temp_c": hourly["temperature_2m"],
                    "humidity_pct": hourly["relative_humidity_2m"],
                    "wind_speed_kmh": hourly["wind_speed_10m"],
                }
            ).dropna(subset=["temp_c"])
            total += upsert_dataframe(df, "weather_hourly")
            time.sleep(0.5)
        log.info("weather done for %s (%d rows total)", city, total)
    return total


def ingest_city_dim() -> int:
    df = pd.DataFrame(
        [
            {"city": c, "lat": m["lat"], "lon": m["lon"], "pop_weight": m["weight"]}
            for c, m in WEATHER_CITIES.items()
        ]
    )
    return upsert_dataframe(df, "dim_weather_city")
