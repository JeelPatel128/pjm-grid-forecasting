"""Central configuration for the PJM grid forecasting project.

All zone, city, and date-range choices live here so the pipeline and app
can be pointed at any allowed public PJM zone without code changes.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

# Secrets are loaded from .env at runtime only. Never print or commit them.
EIA_API_KEY = os.getenv("EIA_API_KEY", "")

DB = {
    "host": os.getenv("DB_HOST", "localhost"),
    "port": int(os.getenv("DB_PORT", "3306")),
    "user": os.getenv("DB_USER", "pjm"),
    "password": os.getenv("DB_PASSWORD", ""),
    "name": os.getenv("DB_NAME", "pjm_grid"),
}

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
REPORTS_DIR = PROJECT_ROOT / "reports"
MODELS_DIR = PROJECT_ROOT / "models_store"

# ---------------------------------------------------------------------------
# Scope
# ---------------------------------------------------------------------------
# Primary study zone plus comparison hub. Any public PJM zone name that
# gridstatus/Data Miner 2 exposes (AECO, JCPL, PECO, PPL, COMED, DOM, ...)
# can be added to LMP_ZONES and the pipeline will ingest it.
PRIMARY_ZONE = "PSEG"
LMP_ZONES = ["PSEG", "WESTERN HUB", "PJM-RTO"]

# History target. PJM's public hourly LMP archive reaches back roughly
# 731 days, so actual LMP coverage will be shorter than this and the
# achieved range is documented in the README after ingestion.
HISTORY_START = "2020-01-01"

# EIA-930 balancing authority code for PJM
EIA_RESPONDENT = "PJM"

# EIA v2 series id for Henry Hub daily spot (dollars per MMBtu)
HENRY_HUB_SERIES = "RNGWHHD"

# ---------------------------------------------------------------------------
# Weather
# ---------------------------------------------------------------------------
# Population weights approximate the metro populations each city proxies
# inside PJM (NNJ, Philadelphia metro, Chicago metro, NoVA/DC suburbs).
# Judgment call: exact utility-territory populations are not public at
# this granularity; metro population is a defensible stand-in.
WEATHER_CITIES = {
    "newark_nj": {"lat": 40.7357, "lon": -74.1724, "weight": 2.1},
    "philadelphia_pa": {"lat": 39.9526, "lon": -75.1652, "weight": 6.2},
    "chicago_il": {"lat": 41.8781, "lon": -87.6298, "weight": 9.4},
    "dulles_va": {"lat": 38.9445, "lon": -77.4558, "weight": 3.1},
}

# ---------------------------------------------------------------------------
# Modeling
# ---------------------------------------------------------------------------
# Spike definition: rolling 95th percentile of trailing 365 days of
# real-time LMP (primary), fixed $200/MWh (sensitivity variant).
SPIKE_ROLLING_QUANTILE = 0.95
SPIKE_ROLLING_WINDOW_DAYS = 365
SPIKE_FIXED_THRESHOLD = 200.0
