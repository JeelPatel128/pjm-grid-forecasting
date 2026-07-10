# Model Card: PJM PSEG Price Spike Classifier

## Intended use
Day-ahead flagging of hours at elevated risk of real-time LMP spikes in
the PSEG zone, for load-serving hedging and operations
planning. Not a trading system.

## Spike definition
Primary: RT hourly LMP above the rolling 95th percentile of the trailing
365 days (threshold lagged one hour, never sees
the labeled hour). Rationale: adapts across fuel-price regimes; a fixed
threshold mislabels entire high-gas years. Sensitivity: fixed
$200/MWh reported below.

## Data window
2020-03-31 to 2026-07-08 UTC,
54,623 hours, 4,175 spike hours (7.64%).

## Evaluation protocol
Strictly chronological walk-forward, 12 monthly folds, model retrained
each fold on all prior history. Operating threshold tuned for F1 on the
first half of out-of-fold predictions and FROZEN before scoring the
second half. Accuracy is not reported: at a ~5 percent base rate a
model that never fires scores ~95 percent accuracy.

## Results

|                  |   pr_auc_all_folds |   threshold |   precision_holdout |   recall_holdout |   f1_holdout |   positive_rate |   hours |
|:-----------------|-------------------:|------------:|--------------------:|-----------------:|-------------:|----------------:|--------:|
| strict           |             0.6994 |        0.65 |              0.6238 |           0.8574 |       0.7222 |          0.0845 |    9649 |
| with_dalmp       |             0.7519 |        0.83 |              0.7444 |           0.8426 |       0.7904 |          0.0845 |    9649 |
| fixed_200_strict |             0.5003 |        0.67 |              0.8022 |           0.2607 |       0.3935 |          0.0349 |    9649 |

Variant notes: `strict` uses only information available before the
11:00 ET day-ahead market close. `with_dalmp` adds the cleared
day-ahead LMP for the target hour (published ~13:30 ET the prior day),
valid for decisions made after the DA market clears. `fixed_200_strict`
is the sensitivity run against the fixed threshold label.

## Top SHAP drivers
- strict: pjm_fc_midatl, eia_da_forecast, share_wat_lag48, pjm_fc_pjm_rto
- with_dalmp: da_lmp_pseg, pjm_fc_midatl, eia_da_forecast, share_wat_lag48

See reports/figures/phase2_shap_summary_*.png and dependence plots.

## Anatomy of a spike (plain English, from the SHAP plots)
Day-ahead forecast load for MIDATL and the RTO dominates: a spike is
first and foremost a tight-grid day that was visible the afternoon
before. The hydro generation share 48 hours earlier is the standout
non-obvious driver: hydro is the system's flexible scarcity resource,
so heavy hydro dispatch two days ago is a footprint of ongoing stress.
Temperature works both directions: low 24h max temperature combined
with expensive gas marks winter-morning spike risk, while summer heat
risk is largely absorbed into the forecast-load channel. The trailing
30-day spike frequency reads mildly negative, an honest artifact of
the adaptive label: a spike-heavy month raises the rolling p95 bar
that the next hour must clear.

## Limitations
- EIA-930 inputs are preliminary as-is data.
- ERA5 realized weather proxies for a day-ahead weather forecast, which
  flatters weather-driven recall somewhat.
- Trained on 2020-2026; capacity
  market and data-center-driven regime shifts may move the base rate.
