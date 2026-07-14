# Dashboard Screenshots

The Streamlit app (`make app`) reads only from the MySQL warehouse — no
API calls at render time.

## Home

Project overview and warehouse coverage stats.

![Home page](docs/screenshots/home.png)

## Forecast

Day-ahead load forecast vs actuals with the conformally calibrated
p10/p90 band, selectable by zone and date range.

![Day-ahead load forecast page](docs/screenshots/forecast.png)

## Spike Risk

Next-day price spike probabilities from the strict (pre-11:00 ET)
classifier, with the frozen operating threshold and flagged hours.

![Spike risk page](docs/screenshots/spike-risk.png)

## Anatomy

SHAP attributions for any scored hour: which grid stress drivers
(forecast load, hydro share, gas price) pushed the spike probability.

![Spike anatomy page](docs/screenshots/anatomy.png)

Per-feature SHAP dependence plots for the top four drivers:

![Top spike drivers](docs/screenshots/anatomy-drivers.png)

## Case Study

The January 2026 cold event and June 2025 record heat wave, side by
side: flagged hours, misses, and realized DART spreads.

![Event case study page](docs/screenshots/case-study.png)
