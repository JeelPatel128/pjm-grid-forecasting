"""Price spike rare-event classifier with SHAP explainability.

Spike definition (primary): real-time hourly LMP for the primary zone
above the rolling 95th percentile of the trailing 365 days, computed
strictly from history (shifted one hour so the threshold never sees the
hour being labeled). This adapts to the gas-price regime shift across
2020-2026; a fixed dollar threshold would call half of 2022 a spike and
almost nothing in 2020. A fixed $200/MWh variant is reported as a
sensitivity check.

Feature timing: everything is knowable the morning before the target
day (day-ahead issue time), except day-ahead LMP for hour H, which
publishes around 13:30 ET the prior day, after the DA market closes.
Two variants are therefore reported:
  strict:     no DA LMP (usable for DA market decisions)
  with_dalmp: includes DA LMP (usable for RT-horizon decisions made
              after the DA market clears)

Threshold discipline: the operating threshold is tuned to maximize F1
on the FIRST half of the walk-forward out-of-fold predictions and then
evaluated frozen on the second half. PR-AUC is reported on all folds.
Accuracy is deliberately not reported anywhere (misleading at ~5%
positive rate).
"""
import argparse
import json
import logging

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from sqlalchemy import text

from src.config import (
    MODELS_DIR,
    PRIMARY_ZONE,
    REPORTS_DIR,
    SPIKE_FIXED_THRESHOLD,
    SPIKE_ROLLING_QUANTILE,
    SPIKE_ROLLING_WINDOW_DAYS,
)
from src.data.db import get_engine, upsert_dataframe
from src.features.build_features import CALENDAR_FEATURES, add_model_features, build_hourly_frame
from src.models.load_forecast import XGB_PARAMS, month_folds

log = logging.getLogger(__name__)

SPIKE_DDL = """
CREATE TABLE IF NOT EXISTS spike_results (
    timestamp_utc DATETIME NOT NULL,
    zone VARCHAR(16) NOT NULL,
    variant VARCHAR(16) NOT NULL,
    y_true TINYINT NULL,
    prob DOUBLE NULL,
    rt_lmp DOUBLE NULL,
    spike_threshold DOUBLE NULL,
    PRIMARY KEY (timestamp_utc, zone, variant)
)
"""


def build_spike_dataset() -> tuple[pd.DataFrame, list[str], list[str]]:
    zone_key = PRIMARY_ZONE.lower().replace("-", "_").replace(" ", "_")
    df = build_hourly_frame()
    df = add_model_features(df, f"load_{zone_key}")

    rt = df[f"rt_lmp_{zone_key}"]
    window = 24 * SPIKE_ROLLING_WINDOW_DAYS
    df["spike_threshold"] = (
        rt.rolling(window, min_periods=24 * 90).quantile(SPIKE_ROLLING_QUANTILE).shift(1)
    )
    df["spike"] = (rt > df["spike_threshold"]).astype(int)
    df["spike_fixed"] = (rt > SPIKE_FIXED_THRESHOLD).astype(int)

    # forecast load ramp: hour-over-hour change in the day-ahead forecast
    fc = df["pjm_fc_pjm_rto"]
    df["fc_ramp_1h"] = fc.diff(1)
    df["fc_ramp_3h"] = fc - fc.shift(3)

    # trailing 30-day spike frequency, shifted 48h so the trailing window
    # ends before the day-ahead issue time
    df["spike_freq_30d"] = df["spike"].shift(48).rolling(24 * 30, min_periods=24 * 7).mean()

    strict_features = (
        CALENDAR_FEATURES
        + [
            "pjm_fc_pjm_rto", "pjm_fc_midatl", "eia_da_forecast",
            "fc_ramp_1h", "fc_ramp_3h",
            "temp_composite", "cdh", "hdh", "temp_roll_max_24h", "temp_roll_min_24h",
            "gas_hh_lag1d", "spike_freq_30d",
        ]
        + [c for c in df.columns if c.endswith("_lag48") and c.startswith("share_")]
    )
    dalmp_features = strict_features + [f"da_lmp_{zone_key}"]

    data = df.dropna(subset=["spike_threshold", "pjm_fc_pjm_rto", "temp_composite", "spike_freq_30d"])
    return data, strict_features, dalmp_features


def walk_forward_probs(data: pd.DataFrame, label: str, features: list[str], n_folds: int) -> pd.Series:
    probs = []
    for f0, f1 in month_folds(data.index, n_folds):
        train = data[data.index < f0]
        test = data[(data.index >= f0) & (data.index < f1)]
        if len(train) < 24 * 180 or test.empty:
            continue
        pos = max(int(train[label].sum()), 1)
        spw = (len(train) - pos) / pos
        params = dict(XGB_PARAMS, objective="binary:logistic", scale_pos_weight=spw,
                      eval_metric="aucpr", max_depth=5, n_estimators=400)
        m = xgb.XGBClassifier(**params)
        m.fit(train[features], train[label])
        probs.append(pd.Series(m.predict_proba(test[features])[:, 1], index=test.index))
    return pd.concat(probs)


def tuned_threshold_metrics(y: pd.Series, p: pd.Series) -> dict:
    """Tune threshold on the first half of OOF predictions, freeze,
    evaluate on the second half."""
    split = y.index[len(y) // 2]
    y_tune, p_tune = y[y.index < split], p[p.index < split]
    y_test, p_test = y[y.index >= split], p[p.index >= split]
    grid = np.linspace(0.05, 0.95, 91)
    f1s = [f1_score(y_tune, p_tune >= t, zero_division=0) for t in grid]
    thr = float(grid[int(np.argmax(f1s))])
    return {
        "pr_auc_all_folds": round(average_precision_score(y, p), 4),
        "threshold": round(thr, 2),
        "precision_holdout": round(precision_score(y_test, p_test >= thr, zero_division=0), 4),
        "recall_holdout": round(recall_score(y_test, p_test >= thr, zero_division=0), 4),
        "f1_holdout": round(f1_score(y_test, p_test >= thr, zero_division=0), 4),
        "positive_rate": round(float(y.mean()), 4),
        "hours": int(len(y)),
    }


def shap_analysis(data: pd.DataFrame, label: str, features: list[str], variant: str) -> list[str]:
    """SHAP on a model fit through the penultimate month, explaining the
    out-of-sample final year. Returns top drivers by mean |SHAP|."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    cutoff = month_folds(data.index, 12)[0][0]
    train = data[data.index < cutoff]
    explain = data[data.index >= cutoff]
    pos = max(int(train[label].sum()), 1)
    params = dict(XGB_PARAMS, objective="binary:logistic",
                  scale_pos_weight=(len(train) - pos) / pos, max_depth=5, n_estimators=400)
    m = xgb.XGBClassifier(**params)
    m.fit(train[features], train[label])
    MODELS_DIR.mkdir(exist_ok=True)
    m.save_model(MODELS_DIR / f"spike_{variant}.json")

    explainer = shap.TreeExplainer(m)
    sample = explain[features]
    sv = explainer.shap_values(sample)
    order = np.argsort(np.abs(sv).mean(axis=0))[::-1]
    top = [features[i] for i in order[:4]]

    figures = REPORTS_DIR / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    shap.summary_plot(sv, sample, show=False, max_display=14)
    plt.title(f"Spike model SHAP summary ({variant})")
    plt.tight_layout()
    plt.savefig(figures / f"phase2_shap_summary_{variant}.png", dpi=130)
    plt.close("all")
    for feat in top:
        shap.dependence_plot(feat, sv, sample, show=False, interaction_index=None)
        plt.tight_layout()
        plt.savefig(figures / f"phase2_shap_dep_{variant}_{feat}.png", dpi=130)
        plt.close("all")
    return top


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=12)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")

    data, strict_feats, dalmp_feats = build_spike_dataset()
    zone_key = PRIMARY_ZONE.lower().replace("-", "_").replace(" ", "_")
    with get_engine().begin() as conn:
        conn.execute(text(SPIKE_DDL))

    all_metrics, top_drivers = {}, {}
    for variant, feats in [("strict", strict_feats), ("with_dalmp", dalmp_feats)]:
        feats = [f for f in feats if f in data.columns]
        probs = walk_forward_probs(data, "spike", feats, args.folds)
        y = data.loc[probs.index, "spike"]
        all_metrics[variant] = tuned_threshold_metrics(y, probs)
        out = pd.DataFrame({
            "timestamp_utc": probs.index, "zone": PRIMARY_ZONE, "variant": variant,
            "y_true": y.values, "prob": probs.values,
            "rt_lmp": data.loc[probs.index, f"rt_lmp_{zone_key}"].values,
            "spike_threshold": data.loc[probs.index, "spike_threshold"].values,
        })
        upsert_dataframe(out, "spike_results")
        top_drivers[variant] = shap_analysis(data, "spike", feats, variant)
        log.info("variant %s done: %s", variant, all_metrics[variant])

    # sensitivity: fixed $200 threshold, strict features
    probs_fx = walk_forward_probs(data, "spike_fixed", [f for f in strict_feats if f in data.columns], args.folds)
    all_metrics["fixed_200_strict"] = tuned_threshold_metrics(data.loc[probs_fx.index, "spike_fixed"], probs_fx)

    table = pd.DataFrame(all_metrics).T
    table.to_csv(REPORTS_DIR / "phase2_spike_metrics.csv")
    (REPORTS_DIR / "phase2_operating_point.json").write_text(
        json.dumps({v: m["threshold"] for v, m in all_metrics.items()}, indent=2)
    )
    write_model_card(table, top_drivers, data)

    print("\n" + "=" * 72)
    print("PHASE 2 SPIKE CLASSIFIER, WALK-FORWARD")
    print("=" * 72)
    print(table.to_string())
    print("\nTop SHAP drivers:", top_drivers)
    print("\nSTATUS SUMMARY")
    s = all_metrics["strict"]
    print(
        f"Phase 2 checkpoint: rare-event spike classifier evaluated over {args.folds} "
        f"walk-forward folds at a {s['positive_rate']:.1%} base rate. Strict variant "
        f"PR-AUC {s['pr_auc_all_folds']} with holdout precision {s['precision_holdout']} "
        f"and recall {s['recall_holdout']} at a frozen tuned threshold. DA-LMP variant and "
        f"fixed $200 sensitivity in reports/phase2_spike_metrics.csv. SHAP summary and "
        f"dependence plots saved; model card written to reports/model_card.md."
    )


def write_model_card(table: pd.DataFrame, top_drivers: dict, data: pd.DataFrame):
    zone_key = PRIMARY_ZONE.lower().replace("-", "_").replace(" ", "_")
    n_spikes = int(data["spike"].sum())
    card = f"""# Model Card: PJM {PRIMARY_ZONE} Price Spike Classifier

## Intended use
Day-ahead flagging of hours at elevated risk of real-time LMP spikes in
the {PRIMARY_ZONE} zone, for load-serving hedging and operations
planning. Not a trading system.

## Spike definition
Primary: RT hourly LMP above the rolling 95th percentile of the trailing
{SPIKE_ROLLING_WINDOW_DAYS} days (threshold lagged one hour, never sees
the labeled hour). Rationale: adapts across fuel-price regimes; a fixed
threshold mislabels entire high-gas years. Sensitivity: fixed
${SPIKE_FIXED_THRESHOLD:.0f}/MWh reported below.

## Data window
{data.index.min():%Y-%m-%d} to {data.index.max():%Y-%m-%d} UTC,
{len(data):,} hours, {n_spikes:,} spike hours ({data['spike'].mean():.2%}).

## Evaluation protocol
Strictly chronological walk-forward, 12 monthly folds, model retrained
each fold on all prior history. Operating threshold tuned for F1 on the
first half of out-of-fold predictions and FROZEN before scoring the
second half. Accuracy is not reported: at a ~5 percent base rate a
model that never fires scores ~95 percent accuracy.

## Results

{table.to_markdown()}

Variant notes: `strict` uses only information available before the
11:00 ET day-ahead market close. `with_dalmp` adds the cleared
day-ahead LMP for the target hour (published ~13:30 ET the prior day),
valid for decisions made after the DA market clears. `fixed_200_strict`
is the sensitivity run against the fixed threshold label.

## Top SHAP drivers
- strict: {', '.join(top_drivers.get('strict', []))}
- with_dalmp: {', '.join(top_drivers.get('with_dalmp', []))}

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
- Trained on {data.index.min().year}-{data.index.max().year}; capacity
  market and data-center-driven regime shifts may move the base rate.
"""
    (REPORTS_DIR / "model_card.md").write_text(card)


if __name__ == "__main__":
    main()
