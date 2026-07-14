# PJM Grid Demand Forecasting and Price Spike Anatomy

## Headline Results

- **Beats the grid operator's own forecast**: 1.72% MAPE on day-ahead
  RTO-level load, walk-forward out-of-sample, vs 3.56% for EIA's and
  3.58% for PJM's published day-ahead forecasts over the same hours.
- **Rare-event price spike classifier**: 0.70 PR-AUC (0.75 with
  post-DA-close features) at an 8.5% base rate, with 86% recall at 62%
  precision on a threshold frozen before scoring.
- **DART asymmetry, priced**: the day-ahead vs real-time spread averages
  -$2.18/MWh in normal hours but +$35.24/MWh in spike hours — a 16x
  per-MWh asymmetry that concentrates 100% of the net cost of
  under-forecasting into exactly the hours the classifier flags.
- **Honest failures, disclosed**: the June 2025 record heat wave is
  analyzed as the model's failure mode (40% in-event recall), and a
  DART virtual-bid backtest of the spike signal *loses* money — the
  model's value is hedging and readiness, not trading.

Dashboard walkthrough with screenshots: [SCREENSHOTS.md](SCREENSHOTS.md)

## Overview

Probabilistic day-ahead load forecasting and rare-event price spike
classification for the PSEG zone (northern New Jersey) of PJM, built
end to end on public data with a MySQL warehouse, leakage-safe XGBoost
models, SHAP explainability, and a Streamlit app. The project attaches
a dollar value to forecast error using day-ahead vs real-time price
spreads.

## Why now

- PJM demand is rising for the first time in roughly a decade, driven
  by the data center buildout concentrated in PJM territory (Dominion
  in northern Virginia above all). PJM's own 2025 load forecast raised
  its 2030 summer peak projection by tens of GW versus prior vintages
  (PJM Load Forecast Report, January 2025).
- Capacity prices exploded: the 2025/2026 Base Residual Auction cleared
  at $269.92/MW-day (up from $28.92 the prior year) and the 2026/2027
  auction cleared at the $325/MW-day price cap (PJM auction results).
- NERC's 2024 and 2025 Long-Term Reliability Assessments flag PJM among
  regions with elevated resource adequacy risk as demand accelerates.

Scarcity shows up hourly as load forecast misses and real-time price
spikes. This project models both and prices the consequence.

## Data sources and access strategy

| Source | What | Access path |
|---|---|---|
| PJM Data Miner 2 | DA and RT hourly LMP (PSEG, WESTERN HUB, PJM-RTO), metered zonal load, historical load forecast vintages | Public API `api.pjm.com/api/v1` via the anonymous guest subscription key that dataminer2.pjm.com serves to every visitor in its public `config/settings.json`. The key is fetched at runtime, never hardcoded. The gridstatus library accepts the same key; bulk history here uses direct feed queries for finer filter control. Feeds: `rt_hrl_lmps`, `da_hrl_lmps`, `hrl_load_metered`, `load_frcstd_hist`. |
| PJM manual fallback | Any range the API refuses | Export CSV from dataminer2.pjm.com (same feed names as above) and drop into `data/raw/pjm/`. Never committed: PJM terms prohibit redistributing bulk exports, so `data/` is gitignored. |
| EIA API v2 | EIA-930 hourly demand, day-ahead demand forecast, net generation and fuel mix for PJM; Henry Hub daily spot | `electricity/rto/region-data` (types D, DF, NG), `electricity/rto/fuel-type-data`, `natural-gas/pri/fut` (series RNGWHHD). Free API key in `.env`. |
| Open-Meteo | ERA5 hourly weather for Newark NJ, Philadelphia PA, Chicago IL, Dulles VA | `archive-api.open-meteo.com/v1/archive`, free, no key. |

Notes discovered during ingestion (documented so a reviewer sees the
deliberate access strategy):

- PJM queries older than roughly 731 days switch to archived-data rules
  that forbid `fields` and pnode filters; the pipeline detects the 400
  and falls back to a `type=ZONE`/`type=HUB` query filtered client-side.
  With that fallback, hourly LMP coverage reaches the full 2020-01-01
  to present window, including Winter Storm Elliott (December 2022).
- PJM publishes historical load forecasts at region level only (RTO,
  MIDATL, and transmission regions), not per zone. The day-ahead
  vintage kept is the last forecast evaluated before 10:00 ET on the
  prior day, ahead of the 11:00 ET day-ahead market close.
- gridstatus (>=0.36) requires a `PJM_API_KEY`; the runtime guest key
  satisfies it. This project standardizes on the direct feed queries
  described above.

### Actual coverage achieved (ingested 2026-07-09)

| Table | Range | Rows |
|---|---|---|
| pjm_lmp_hourly (DA + RT; PSEG, WESTERN HUB, PJM-RTO) | 2020-01-01 to 2026-07-09 | 342,858 |
| pjm_load_hourly (PSEG metered) | 2020-01-01 to 2026-07-08 | 57,119 |
| pjm_load_forecast_hourly (RTO, MIDATL day-ahead vintage) | 2020-01-01 to 2026-07-10 | 113,528 |
| eia_demand_hourly (D, DF, NG) | 2020-01-01 to 2026-07-08 | 57,053 |
| eia_fuel_mix_hourly (8 fuel types) | 2020-01-01 to 2026-07-08 | 457,111 |
| weather_hourly (4 cities) | 2020-01-01 to 2026-07-08 | 228,576 |
| gas_daily (Henry Hub) | 2020-01-02 to 2026-07-06 | 1,624 |

## Architecture

```
src/data       ingestion (PJM, EIA, Open-Meteo) -> MySQL upserts + quality flags
src/features   hourly modeling frame, leakage-safe feature builder
src/models     XGBoost load forecast (point + quantile), spike classifier
src/evaluation metrics, case study, plot style
app/           Streamlit (reads MySQL only, no API calls at render time)
notebooks/     01 EDA, 02 DART economics
reports/       data quality report, model card, case study, figures
tests/         leakage and idempotency unit tests
```

MySQL schema: hourly fact tables keyed on (timestamp_utc, entity)
with `INSERT ... ON DUPLICATE KEY UPDATE` upserts, so every ingestion
script is idempotent and re-runs repair revised preliminary data
instead of duplicating rows. A `quality_flag` column carries the data
quality verdict (missing, zero, rolling-MAD outlier); flagged rows are
kept, never silently dropped, because EIA-930 is preliminary as-is
data.

## Leakage discipline

The models forecast day D using only what exists the morning of D-1:

- Chronological splits everywhere; walk-forward evaluation with the
  model retrained each monthly fold on prior history only.
- No 24h load lag: at the day-ahead issue time most of D-1 has not
  happened. Lags are 48h and 168h, plus the freshest observable load
  (prior morning) as an explicit feature.
- Henry Hub gas enters lagged one day. Fuel mix shares enter lagged 48h.
- The spike label threshold (rolling 365-day p95 of RT LMP) is lagged
  one hour so a spike never helps define its own threshold, and the
  trailing 30-day spike frequency feature is lagged 48h.
- The day-ahead LMP for hour H publishes about 13:30 ET on D-1, after
  the DA market closes. The spike model therefore ships two variants:
  strict (no DA LMP, valid for DA-market decisions) and with_dalmp
  (valid for RT-horizon decisions after the DA market clears).
- Known flattery: ERA5 realized weather stands in for a day-ahead
  weather forecast, and PJM metered load is settlement-quality data
  that arrives slower in production. Both are listed in Limitations.

## Results

All results are walk-forward out-of-sample over 14 monthly folds
(2025-06 through 2026-07), model retrained each fold on prior history.

### Day-ahead load forecast

| Zone | Model | MAPE | RMSE (MW) |
|---|---|---|---|
| PSEG | XGBoost + published DA forecasts | **3.30%** | 233 |
| PSEG | XGBoost, weather/calendar/lags only | 3.97% | 280 |
| PSEG | PJM MIDATL forecast, share-scaled | 6.52% | 443 |
| PSEG | Seasonal naive (same hour last week) | 12.28% | 960 |
| RTO | XGBoost + published DA forecasts | **1.72%** | 2,330 |
| RTO | XGBoost, weather/calendar/lags only | 3.08% | 3,879 |
| RTO | EIA published day-ahead forecast | 3.56% | 4,366 |
| RTO | PJM published day-ahead forecast | 3.58% | 4,365 |
| RTO | Seasonal naive | 8.91% | 12,349 |

The p10/p90 quantile band (XGBoost pinball loss) is conformally
calibrated walk-forward: each month's interval is widened by the
conformity-score quantile of prior months' out-of-sample errors only
(CQR). Raw tree quantiles covered only ~50% of actuals against the 80%
nominal target; calibration lifts empirical coverage to ~65%. The
remaining gap is reported rather than tuned away: it concentrates in
record-setting months (June 2025) where the recent-past error
distribution understates the present, a structural limit of any
backward-looking interval under regime growth.

### Price spike classifier (base rate 8.5%, threshold frozen before scoring)

| Variant | PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|
| strict (pre-11:00 ET info only) | 0.699 | 0.624 | 0.857 | 0.722 |
| with_dalmp (post-DA-close info) | 0.752 | 0.744 | 0.843 | 0.790 |
| fixed $200 label, strict (sensitivity) | 0.500 | 0.802 | 0.261 | 0.394 |

Accuracy is deliberately not reported anywhere: at an 8.5 percent
positive rate a model that never fires is ~91 percent accurate.
Full protocol and SHAP interpretation: `reports/model_card.md`.

### Business value (details in notebooks/02_dart_economics.ipynb)

Mean DART spread is **-$2.18/MWh in normal hours** (the day-ahead risk
premium) and **+$35.24/MWh in spike hours**, a 16x per-MWh asymmetry.
For a 1,000 MW load-serving entity, a persistent 1 percent
under-forecast nets about **$49k/year of exposure, with 100 percent of
the damage concentrated in spike hours** ($227k/yr in spike hours,
partially offset by the normal-hour premium). The spike classifier
exists to flag exactly those hours a day ahead.

### Event case study (reports/case_study.md)

The January 2026 cold event, the most extreme 5-day price window in
the evaluation period, was fully anticipated: 100 percent of 114 spike
hours flagged with 7 false alarms. The June 2025 record heat wave
(PJM's 160.5 GW all-time peak, PSEG prices to $1,986/MWh) is analyzed
as the honest failure mode: 40 percent in-event recall at the frozen
threshold, with the misses explained (first out-of-sample month plus
intra-day ramp scarcity invisible to day-ahead features).

## Stretch analyses

- **ERCOT comparison** (`notebooks/03_ercot_comparison.ipynb`): same
  hours, two market designs. PSEG and the ERCOT hub average track each
  other through p99, but the extreme tail diverges: p99.9 of $685/MWh
  in ERCOT vs $437 in PSEG and a max of $3,060 vs $1,986 over 2024 to
  2025. Energy-only ERCOT routes scarcity through price; PJM routes
  part of it through the capacity auction, which is the record-auction
  story motivating this project.
- **DART virtual-bid backtest** (`reports/dart_backtest.md`): trading
  the spike signal (buy DA, sell RT above the operating threshold)
  LOSES $5,346/MW gross over 14 months, 6 losing months, and that
  negative result is reported as the finding. The classifier predicts
  real-time stress, but the day-ahead market usually prices that same
  stress already; beating DART requires forecasting the market's error,
  not the stress. The model's value is hedging and readiness, not
  virtual bidding.

## Limitations

- EIA-930 is preliminary, as-reported data; values revise after
  publication. The pipeline re-upserts on refresh and flags anomalies
  rather than repairing them.
- PJM archived-data rules constrain filters on older ranges; the
  fallback path is slower and the manual CSV route documents itself in
  the table above if PJM tightens access further.
- Historical PJM load forecasts exist at region level only, so the
  PSEG benchmark uses a scaled MIDATL forecast, which understates the
  benchmark's skill at zone level.
- ERA5 realized weather substitutes for a forecast; production skill
  would be somewhat lower, especially for spike recall on
  weather-driven events.
- The forecast-error cost literature the DART framing descends from is
  older vintage (mid-2010s); the notebook derives its numbers from
  this project's own 2020-2026 spreads instead of citing legacy
  per-MWh figures.
- Prediction intervals under-cover in record-setting months (empirical
  ~65% vs nominal 80% even after conformal calibration) because
  backward-looking error distributions understate a growing regime;
  treat the band as a floor on uncertainty, not a ceiling.
- Single-zone depth over breadth: PSEG is the studied zone; the config
  supports any public PJM zone but results are reported for PSEG.

## Reproduction

```bash
git clone https://github.com/JeelPatel128/pjm-grid-forecasting.git
cd pjm-grid-forecasting
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
brew install libomp   # macOS only: OpenMP runtime for XGBoost
cp .env.example .env        # add your EIA key and MySQL credentials
mysql -u root -p -e "CREATE DATABASE pjm_grid;
  CREATE USER 'pjm'@'localhost' IDENTIFIED BY '<password>';
  GRANT ALL PRIVILEGES ON pjm_grid.* TO 'pjm'@'localhost';"
make ingest                  # full history, ~30-45 min on first run
make validate                # phase 0 checkpoint
python -m src.models.load_forecast   # phase 1
python -m src.models.spike_classifier  # phase 2
python -m src.evaluation.case_study    # phase 3
make app                     # streamlit app
```

`python refresh_data.py` tops up the warehouse incrementally with a
2-day overlap to absorb revisions to preliminary data.

## Resume bullets

- Built an end-to-end demand forecasting pipeline for the PJM grid
  (MySQL warehouse, 5 public APIs, 1.26M rows, idempotent ingestion
  with automated data quality flagging) and delivered day-ahead zonal
  load forecasts with conformally calibrated uncertainty bands at
  3.3% MAPE, a 73% error reduction against the seasonal-naive
  operational baseline and ahead of the grid operator's published
  forecast at RTO level (1.7% vs 3.6% MAPE).
- Designed a leakage-safe rare-event classifier for real-time
  electricity price spikes (top 8.5% of hours by capacity stress)
  reaching 0.70 PR-AUC with 86% recall at 62% precision fully
  out-of-sample, and translated SHAP attributions of grid stress
  drivers (forecast load, hydro dispatch footprint, cold-snap gas
  prices) into operations language for non-technical stakeholders.
- Quantified the dollar cost of demand forecast error from day-ahead
  vs real-time price spreads: for a 1,000 MW load-serving entity, a
  persistent 1% under-forecast creates $227k/year of spike-hour
  exposure with a 16x per-MWh cost asymmetry, 100% of net damage
  concentrated in the hours the classifier flags a day in advance.
