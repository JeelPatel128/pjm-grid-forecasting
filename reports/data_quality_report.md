# Data Quality Report

Generated: 2026-07-10 02:42 UTC

EIA-930 is preliminary as-is data; PJM settlement data is stronger but
not immune to gaps. Policy: flag, never silently drop or impute.
Outlier rule: rolling 30-day MAD, threshold 6 robust sigmas (loose on
purpose so real heat-wave peaks survive; targets telemetry glitches).

## eia_demand_hourly

- **PJM**: 57,053 rows, 2020-01-01 to 2026-07-08, 91 missing h-periods, 44 flagged (0.08%)
  - missing periods: 91 (first: 2020-03-08 07:00:00, last: 2024-03-11 04:00:00)

## pjm_load_hourly

- **PSEG**: 57,119 rows, 2020-01-01 to 2026-07-08, 0 missing h-periods, 57 flagged (0.10%)

## pjm_lmp_hourly

- **PJM-RTO / DAY_AHEAD**: 57,143 rows, 2020-01-01 to 2026-07-09, 0 missing h-periods, 1,045 flagged (1.83%)
- **PJM-RTO / REAL_TIME**: 57,143 rows, 2020-01-01 to 2026-07-09, 0 missing h-periods, 1,745 flagged (3.05%)
- **PSEG / DAY_AHEAD**: 57,143 rows, 2020-01-01 to 2026-07-09, 0 missing h-periods, 1,065 flagged (1.86%)
- **PSEG / REAL_TIME**: 57,143 rows, 2020-01-01 to 2026-07-09, 0 missing h-periods, 1,723 flagged (3.02%)
- **WESTERN HUB / DAY_AHEAD**: 57,143 rows, 2020-01-01 to 2026-07-09, 0 missing h-periods, 1,001 flagged (1.75%)
- **WESTERN HUB / REAL_TIME**: 57,143 rows, 2020-01-01 to 2026-07-09, 0 missing h-periods, 1,916 flagged (3.35%)

## weather_hourly

- **chicago_il**: 57,144 rows, 2020-01-01 to 2026-07-08, 0 missing h-periods, 28 flagged (0.05%)
- **dulles_va**: 57,144 rows, 2020-01-01 to 2026-07-08, 0 missing h-periods, 0 flagged (0.00%)
- **newark_nj**: 57,144 rows, 2020-01-01 to 2026-07-08, 0 missing h-periods, 0 flagged (0.00%)
- **philadelphia_pa**: 57,144 rows, 2020-01-01 to 2026-07-08, 0 missing h-periods, 0 flagged (0.00%)

## gas_daily

- **all**: 1,624 rows, 2020-01-02 to 2026-07-06, 754 missing D-periods, 3 flagged (0.18%)
  - missing periods: 754 (first: 2020-01-04 00:00:00, last: 2026-07-05 00:00:00)
