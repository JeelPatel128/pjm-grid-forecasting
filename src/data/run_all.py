"""Orchestrate the full ingestion pipeline.

Usage:
    python -m src.data.run_all                 # full history to yesterday
    python -m src.data.run_all --only weather  # one source
    python -m src.data.run_all --start 2026-06-01  # incremental refresh
"""
import argparse
import logging
import sys
from datetime import date, timedelta

from src.config import HISTORY_START
from src.data import ingest_eia, ingest_pjm, ingest_weather
from src.data.db import create_schema
from src.data.pjm_api import PJMClient
from src.data.quality import run_quality_checks

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("run_all")

SOURCES = ["eia", "gas", "pjm_lmp", "pjm_load", "pjm_forecast", "weather", "quality"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default=HISTORY_START)
    ap.add_argument("--end", default=str(date.today() - timedelta(days=1)))
    ap.add_argument("--only", choices=SOURCES, default=None)
    args = ap.parse_args()

    start_s, end_s = args.start, args.end
    start_d, end_d = date.fromisoformat(start_s), date.fromisoformat(end_s)

    create_schema()
    client = PJMClient()
    results, failures = {}, []

    def run(name, fn, *fargs):
        if args.only and args.only != name:
            return
        try:
            results[name] = fn(*fargs)
        except Exception as exc:
            log.error("source %s FAILED: %s", name, exc)
            failures.append((name, str(exc)))

    run("eia", lambda: ingest_eia.ingest_region_data(start_s, end_s) + ingest_eia.ingest_fuel_mix(start_s, end_s))
    run("gas", ingest_eia.ingest_henry_hub, start_s, end_s)
    run("pjm_lmp", ingest_pjm.ingest_lmp, client, start_d, end_d)
    run("pjm_load", ingest_pjm.ingest_metered_load, client, start_d, end_d)
    run("pjm_forecast", ingest_pjm.ingest_load_forecast, client, start_d, end_d)
    run("weather", lambda: ingest_weather.ingest_city_dim() + ingest_weather.ingest_weather(start_s, end_s))
    run("quality", run_quality_checks)

    print("\n" + "=" * 70)
    print("INGESTION SUMMARY")
    for k, v in results.items():
        print(f"  {k}: {v}")
    if failures:
        print("FAILURES (fallback: manual CSV from dataminer2.pjm.com into data/raw/pjm/, see README):")
        for name, err in failures:
            print(f"  {name}: {err}")
    print("=" * 70)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
