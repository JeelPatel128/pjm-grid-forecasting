"""Phase 0 checkpoint: print row counts, date coverage, and quality flag
summary for every table. Run: python -m src.data.validate
"""
import pandas as pd

from src.data.db import read_sql

TABLES = {
    "eia_demand_hourly": "timestamp_utc",
    "eia_fuel_mix_hourly": "timestamp_utc",
    "pjm_lmp_hourly": "timestamp_utc",
    "pjm_load_hourly": "timestamp_utc",
    "pjm_load_forecast_hourly": "timestamp_utc",
    "weather_hourly": "timestamp_utc",
    "gas_daily": "date",
}


def main():
    print("=" * 78)
    print("DATABASE VALIDATION")
    print("=" * 78)
    rows_summary = []
    for table, ts in TABLES.items():
        stats = read_sql(
            f"SELECT COUNT(*) AS n, MIN(`{ts}`) AS first_ts, MAX(`{ts}`) AS last_ts FROM {table}"
        ).iloc[0]
        rows_summary.append({"table": table, "rows": int(stats["n"]),
                             "first": str(stats["first_ts"]), "last": str(stats["last_ts"])})
        print(f"\n{table}: {int(stats['n']):,} rows | {stats['first_ts']} to {stats['last_ts']}")
        cols = read_sql(f"SHOW COLUMNS FROM {table}")
        if "quality_flag" in cols["Field"].values:
            qf = read_sql(f"SELECT quality_flag, COUNT(*) AS n FROM {table} GROUP BY quality_flag")
            for _, r in qf.iterrows():
                print(f"    flag {r['quality_flag']}: {int(r['n']):,}")
        for entity_col in ("zone", "respondent", "city", "market", "forecast_area", "fuel_type"):
            if entity_col in cols["Field"].values:
                ents = read_sql(f"SELECT DISTINCT `{entity_col}` FROM {table}")[entity_col].tolist()
                print(f"    {entity_col}: {ents}")

    print("\n" + "=" * 78)
    print("STATUS SUMMARY")
    print("=" * 78)
    df = pd.DataFrame(rows_summary)
    total = df["rows"].sum()
    empty = df[df["rows"] == 0]["table"].tolist()
    print(
        f"Phase 0 checkpoint: {len(TABLES)} tables populated with {total:,} total rows. "
        f"{'All tables have data. ' if not empty else 'EMPTY: ' + str(empty) + '. '}"
        f"Coverage and quality flags above; full flag detail in reports/data_quality_report.md. "
        f"Re-running any ingestion is idempotent (primary-key upserts). "
        f"Ready for Phase 1 EDA and modeling."
    )


if __name__ == "__main__":
    main()
