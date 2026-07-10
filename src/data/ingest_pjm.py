"""Ingest PJM LMP, metered zonal load, and historical load forecasts.

LMP comes via the same public Data Miner 2 API that gridstatus wraps
(gridstatus.PJM is instantiated with the runtime guest key and used for
spot checks; bulk history uses direct feed queries for precise filter
control and lower request volume). All timestamps are stored UTC.
"""
import logging
from datetime import date, timedelta

import pandas as pd  # noqa: F401 (Timestamp arithmetic in _fetch_lmp_rows)

from src.config import LMP_ZONES
from src.data.db import upsert_dataframe
from src.data.pjm_api import BadRequestError, PJMClient

log = logging.getLogger(__name__)

# Data Miner 2 feed names (documented in README for the manual CSV fallback)
FEED_RT_LMP = "rt_hrl_lmps"
FEED_DA_LMP = "da_hrl_lmps"
FEED_METERED_LOAD = "hrl_load_metered"
FEED_FORECAST_HIST = "load_frcstd_hist"

# Metered load areas to ingest, mapped to the zone name used project-wide.
LOAD_AREAS = {"PS": "PSEG"}

# Historical forecast areas: PJM publishes forecast at region level only
# (RTO plus transmission regions). PSEG sits inside MIDATL; zone-level
# historical forecasts are not published, which the README documents.
FORECAST_AREAS = {"RTO": "PJM-RTO", "MIDATL": "MIDATL"}


def _month_chunks(start: date, end: date):
    cur = start
    while cur <= end:
        nxt = (cur.replace(day=1) + timedelta(days=32)).replace(day=1)
        yield cur, min(end, nxt - timedelta(days=1))
        cur = nxt


def _ept_range(d0: date, d1: date) -> str:
    return f"{d0:%m/%d/%Y} 00:00to{d1:%m/%d/%Y} 23:59"


def _resolve_pnode_ids(client: PJMClient) -> dict[int, str]:
    """Map configured zone/hub names to pnode ids. The DA LMP feed only
    filters on pnode_id, so names are resolved once via the pnode feed."""
    rows = client.fetch(
        "pnode",
        {"pnode_name": ";".join(LMP_ZONES), "termination_date": "12/31/9999exact"},
    )
    mapping = {int(r["pnode_id"]): r["pnode_name"] for r in rows if r["pnode_name"] in LMP_ZONES}
    missing = set(LMP_ZONES) - set(mapping.values())
    if missing:
        raise ValueError(f"could not resolve pnode ids for {missing}")
    return mapping


def _fetch_lmp_rows(client: PJMClient, feed: str, prefix: str, pnode_filter: str,
                    d0, d1) -> list[dict]:
    """Fetch one chunk, handling PJM's archived-data rules.

    Archived data (older than ~731 days from the current moment)
    forbids pnode and fields filters, and a request may not span the
    archived/standard boundary. The boundary sits inside a day, so on
    the spans-boundary error the range splits recursively down to hour
    granularity.
    """
    t0 = pd.Timestamp(d0)
    t1 = pd.Timestamp(d1)
    if t1.hour == 0 and t1.minute == 0:
        t1 = t1 + pd.Timedelta(hours=23, minutes=59)

    out: list[dict] = []
    stack: list[tuple[pd.Timestamp, pd.Timestamp]] = [(t0, t1)]
    while stack:
        a, b = stack.pop()
        ept = f"{a:%m/%d/%Y %H:%M}to{b:%m/%d/%Y %H:%M}"

        def _push_halves() -> bool:
            # the archived/standard boundary is minute-precision (rolling
            # 731 days from the current moment), so split down to minutes
            if (b - a) < pd.Timedelta(minutes=2):
                log.warning("%s %s at boundary, unsplittable sliver skipped", feed, ept)
                return False
            mid = (a + (b - a) / 2).floor("min")
            stack.append((a, mid))
            stack.append((mid + pd.Timedelta(minutes=1), b))
            return True

        try:
            out += client.fetch(
                feed,
                {
                    "datetime_beginning_ept": ept,
                    "pnode_id": pnode_filter,
                    "row_is_current": "TRUE",
                    "fields": (
                        f"datetime_beginning_utc,pnode_name,total_lmp_{prefix},"
                        f"system_energy_price_{prefix},congestion_price_{prefix},"
                        f"marginal_loss_price_{prefix}"
                    ),
                },
            )
            continue
        except BadRequestError as exc:
            msg = str(exc)
            if "spans over archived and standard" in msg:
                log.info("%s %s splitting at archived boundary", feed, ept)
                _push_halves()
                continue
        log.info("%s %s using archived-data query", feed, ept)
        try:
            rows = []
            for loc_type in ("ZONE", "HUB"):
                rows += client.fetch(
                    feed,
                    {"datetime_beginning_ept": ept, "type": loc_type},
                )
            out += [r for r in rows if r.get("pnode_name") in LMP_ZONES]
        except BadRequestError as exc2:
            if "spans over archived and standard" not in str(exc2):
                raise
            log.info("%s %s splitting at archived boundary", feed, ept)
            _push_halves()
    return out


def ingest_lmp(client: PJMClient, start: date, end: date) -> int:
    """Hourly LMPs, day-ahead and real-time, for configured zones/hubs."""
    pnode_ids = _resolve_pnode_ids(client)
    pnode_filter = ";".join(str(i) for i in pnode_ids)
    total = 0
    for feed, market, prefix in [
        (FEED_DA_LMP, "DAY_AHEAD", "da"),
        (FEED_RT_LMP, "REAL_TIME", "rt"),
    ]:
        for d0, d1 in _month_chunks(start, end):
            rows = _fetch_lmp_rows(client, feed, prefix, pnode_filter, d0, d1)
            if not rows:
                log.warning("no %s LMP rows for %s..%s (archive limit?)", market, d0, d1)
                continue
            df = pd.DataFrame(rows)
            df = pd.DataFrame(
                {
                    "timestamp_utc": pd.to_datetime(df["datetime_beginning_utc"]),
                    "zone": df["pnode_name"],
                    "market": market,
                    "lmp": df[f"total_lmp_{prefix}"],
                    "energy": df[f"system_energy_price_{prefix}"],
                    "congestion": df[f"congestion_price_{prefix}"],
                    "loss": df[f"marginal_loss_price_{prefix}"],
                }
            )
            total += upsert_dataframe(df, "pjm_lmp_hourly")
        log.info("%s LMP done through %s (%d rows so far)", market, end, total)
    return total


def ingest_metered_load(client: PJMClient, start: date, end: date) -> int:
    total = 0
    for d0, d1 in _month_chunks(start, end):
        rows = client.fetch(
            FEED_METERED_LOAD,
            {
                "datetime_beginning_ept": _ept_range(d0, d1),
                "load_area": ";".join(LOAD_AREAS),
                "fields": "datetime_beginning_utc,load_area,mw",
            },
        )
        if not rows:
            log.warning("no metered load rows for %s..%s", d0, d1)
            continue
        df = pd.DataFrame(rows)
        df = pd.DataFrame(
            {
                "timestamp_utc": pd.to_datetime(df["datetime_beginning_utc"]),
                "zone": df["load_area"].map(LOAD_AREAS),
                "load_mw": df["mw"],
            }
        )
        # metered feed can carry sub-area duplicates; aggregate to zone-hour
        df = df.groupby(["timestamp_utc", "zone"], as_index=False)["load_mw"].sum()
        total += upsert_dataframe(df, "pjm_load_hourly")
    log.info("metered load done (%d rows)", total)
    return total


def ingest_load_forecast(client: PJMClient, start: date, end: date) -> int:
    """Day-ahead vintage of PJM's historical load forecast.

    PJM issues forecasts roughly every 6 hours. Leakage rule: for each
    target hour we keep the LATEST forecast evaluated on the PRIOR EPT
    calendar day at or before 10:00 EPT, i.e. information available
    before the 11:00 day-ahead market close.
    """
    total = 0
    for d0, d1 in _month_chunks(start, end):
        # pad one day back so prior-day vintages for d0 are included
        rows = client.fetch(
            FEED_FORECAST_HIST,
            {
                "evaluated_at_ept": _ept_range(d0 - timedelta(days=1), d1),
                "forecast_area": ";".join(FORECAST_AREAS),
                "fields": (
                    "evaluated_at_ept,forecast_hour_beginning_utc,"
                    "forecast_hour_beginning_ept,forecast_area,forecast_load_mw"
                ),
            },
        )
        if not rows:
            log.warning("no forecast rows for %s..%s", d0, d1)
            continue
        df = pd.DataFrame(rows)
        df["evaluated_at_ept"] = pd.to_datetime(df["evaluated_at_ept"])
        df["forecast_hour_beginning_ept"] = pd.to_datetime(df["forecast_hour_beginning_ept"])
        df["forecast_hour_beginning_utc"] = pd.to_datetime(df["forecast_hour_beginning_utc"])
        is_prior_day = df["evaluated_at_ept"].dt.date == (
            df["forecast_hour_beginning_ept"].dt.date - timedelta(days=1)
        )
        before_close = df["evaluated_at_ept"].dt.hour < 10
        da = df[is_prior_day & before_close]
        if da.empty:
            continue
        da = da.sort_values("evaluated_at_ept").groupby(
            ["forecast_hour_beginning_utc", "forecast_area"], as_index=False
        ).last()
        out = pd.DataFrame(
            {
                "timestamp_utc": da["forecast_hour_beginning_utc"],
                "forecast_area": da["forecast_area"].map(FORECAST_AREAS),
                "forecast_mw": da["forecast_load_mw"],
            }
        )
        total += upsert_dataframe(out, "pjm_load_forecast_hourly")
    log.info("day-ahead load forecast vintage done (%d rows)", total)
    return total
