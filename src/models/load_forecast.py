"""Day-ahead load forecasting: XGBoost point + quantile models with
strict walk-forward evaluation.

Two targets:
  pseg: PSEG zone metered load (primary, my home zone)
  rto:  PJM RTO demand from EIA-930 (lets EIA's own day-ahead forecast
        serve as a directly comparable published benchmark)

Two feature variants per target:
  with_fc:    includes published day-ahead forecasts (EIA DF, PJM RTO
              and MIDATL vintages) as features
  without_fc: pure weather + calendar + lag model

Baselines: seasonal naive (same hour last week) and, for the RTO
target, EIA's published day-ahead forecast plus PJM's own forecast.
For PSEG there is no published zone-level forecast history, so PJM's
MIDATL forecast is scaled by the train-window mean load ratio as an
honest regional benchmark.
"""
import argparse
import json
import logging

import numpy as np
import pandas as pd
import xgboost as xgb

from src.config import MODELS_DIR, REPORTS_DIR
from src.data.db import upsert_dataframe, get_engine
from src.evaluation.metrics import mape, rmse
from src.features.build_features import (
    CALENDAR_FEATURES,
    LAG_FEATURES,
    WEATHER_FEATURES,
    add_model_features,
    build_hourly_frame,
)
from sqlalchemy import text

log = logging.getLogger(__name__)

TARGETS = {"pseg": "load_pseg", "rto": "load_rto_eia"}
FORECAST_FEATURES = {"pseg": ["eia_da_forecast", "pjm_fc_midatl", "pjm_fc_pjm_rto"],
                     "rto": ["eia_da_forecast", "pjm_fc_pjm_rto"]}

XGB_PARAMS = dict(
    n_estimators=500,
    max_depth=7,
    learning_rate=0.05,
    subsample=0.9,
    colsample_bytree=0.9,
    min_child_weight=5,
    n_jobs=-1,
    random_state=42,
)

RESULTS_DDL = """
CREATE TABLE IF NOT EXISTS load_forecast_results (
    timestamp_utc DATETIME NOT NULL,
    zone VARCHAR(16) NOT NULL,
    y_true DOUBLE NULL,
    p50 DOUBLE NULL,
    p10 DOUBLE NULL,
    p90 DOUBLE NULL,
    seasonal_naive DOUBLE NULL,
    PRIMARY KEY (timestamp_utc, zone)
)
"""


def prepare(zone: str) -> tuple[pd.DataFrame, list[str], list[str]]:
    target = TARGETS[zone]
    df = build_hourly_frame()
    df = add_model_features(df, target)
    base_feats = CALENDAR_FEATURES + WEATHER_FEATURES + LAG_FEATURES + ["gas_hh_lag1d"]
    fc_feats = [f for f in FORECAST_FEATURES[zone] if f in df.columns]
    needed = [target] + base_feats + fc_feats
    data = df[needed].dropna(subset=[target, "load_lag_168h", "temp_composite"])
    return data, base_feats, fc_feats


def month_folds(index: pd.DatetimeIndex, n_folds: int) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    last = index.max().to_period("M")
    return [((last - i).to_timestamp(), (last - i + 1).to_timestamp()) for i in range(n_folds - 1, -1, -1)]


def walk_forward(data: pd.DataFrame, target: str, features: list[str], n_folds: int) -> pd.Series:
    preds = []
    for f0, f1 in month_folds(data.index, n_folds):
        train = data[data.index < f0]
        test = data[(data.index >= f0) & (data.index < f1)]
        if len(train) < 24 * 90 or test.empty:
            continue
        model = xgb.XGBRegressor(**XGB_PARAMS)
        model.fit(train[features], train[target])
        preds.append(pd.Series(model.predict(test[features]), index=test.index))
        log.info("fold %s trained on %d rows, predicted %d", f0.date(), len(train), len(test))
    return pd.concat(preds)


def evaluate(zone: str, n_folds: int = 12) -> pd.DataFrame:
    data, base_feats, fc_feats = prepare(zone)
    target = TARGETS[zone]
    results = {}

    results["xgb_without_fc"] = walk_forward(data, target, base_feats, n_folds)
    if fc_feats:
        results["xgb_with_fc"] = walk_forward(data, target, base_feats + fc_feats, n_folds)

    eval_idx = results["xgb_without_fc"].index
    y = data.loc[eval_idx, target]
    results["seasonal_naive"] = data.loc[eval_idx, "load_lag_168h"]
    if zone == "rto":
        for name, col in [("eia_published_fc", "eia_da_forecast"), ("pjm_published_fc", "pjm_fc_pjm_rto")]:
            if col in data:
                results[name] = data.loc[eval_idx, col]
    else:
        if "pjm_fc_midatl" in data:
            train_mask = data.index < eval_idx.min()
            ratio = (data.loc[train_mask, target].mean()
                     / data.loc[train_mask, "pjm_fc_midatl"].mean())
            results["pjm_midatl_scaled"] = data.loc[eval_idx, "pjm_fc_midatl"] * ratio

    rows = []
    for name, pred in results.items():
        ok = pred.notna() & y.notna()
        rows.append({"zone": zone, "model": name, "MAPE_pct": round(mape(y[ok], pred[ok]), 3),
                     "RMSE_MW": round(rmse(y[ok], pred[ok]), 1), "hours": int(ok.sum())})
    table = pd.DataFrame(rows).sort_values("MAPE_pct")

    _save_predictions(zone, y, results)
    _plot_extreme_weeks(zone, y, results)
    return table


def conformalize(y: pd.Series, q: pd.DataFrame, target_coverage: float = 0.8) -> pd.DataFrame:
    """Walk-forward conformalized quantile regression (CQR).

    Raw XGBoost pinball intervals under-cover (tree quantiles cannot
    extrapolate), so each month's interval is widened by the
    target-coverage quantile of conformity scores max(p10-y, y-p90)
    computed on PRIOR months' out-of-sample predictions only. The first
    month has no calibration history and keeps its raw interval.
    """
    q = q.copy()
    months = y.index.to_period("M")
    score = pd.concat([q["p10"] - y, y - q["p90"]], axis=1).max(axis=1)
    for m in sorted(months.unique()):
        past = score[months < m].dropna()
        if len(past) < 100:
            continue
        adj = past.quantile(target_coverage)
        mask = months == m
        q.loc[mask, "p10"] -= adj
        q.loc[mask, "p90"] += adj
    return q


def _save_predictions(zone: str, y: pd.Series, results: dict):
    """Persist walk-forward p50 plus conformalized quantile bands."""
    with get_engine().begin() as conn:
        conn.execute(text(RESULTS_DDL))
    best = "xgb_with_fc" if "xgb_with_fc" in results else "xgb_without_fc"
    out = pd.DataFrame({"timestamp_utc": y.index, "zone": zone, "y_true": y.values,
                        "p50": results[best].values,
                        "seasonal_naive": results["seasonal_naive"].values})
    q_raw = train_quantile_models(zone, eval_index=y.index)
    raw_cov = ((y >= q_raw.p10) & (y <= q_raw.p90)).mean()
    q = conformalize(y, q_raw)
    cov = ((y >= q.p10) & (y <= q.p90)).mean()
    log.info("%s p10-p90 coverage: raw %.1f%% -> conformalized %.1f%% (target 80%%)",
             zone, 100 * raw_cov, 100 * cov)
    out["p10"], out["p90"] = q["p10"].values, q["p90"].values
    upsert_dataframe(out, "load_forecast_results")


def train_quantile_models(zone: str, eval_index=None) -> pd.DataFrame:
    """Quantile regression via XGBoost pinball loss for p10/p50/p90.

    Trained walk-forward on the same monthly folds so stored intervals
    are out-of-sample too; final models (fit on all data) are saved for
    the app's latest-day view.
    """
    data, base_feats, fc_feats = prepare(zone)
    target = TARGETS[zone]
    feats = base_feats + fc_feats
    out = {}
    for q in (0.1, 0.9):
        params = dict(XGB_PARAMS, objective="reg:quantileerror", quantile_alpha=q)
        preds = []
        for f0, f1 in month_folds(data.index, 12):
            train = data[data.index < f0]
            test = data[(data.index >= f0) & (data.index < f1)]
            if len(train) < 24 * 90 or test.empty:
                continue
            m = xgb.XGBRegressor(**params)
            m.fit(train[feats], train[target])
            preds.append(pd.Series(m.predict(test[feats]), index=test.index))
        out[f"p{int(q * 100)}"] = pd.concat(preds)
        final = xgb.XGBRegressor(**params)
        final.fit(data[feats], data[target])
        MODELS_DIR.mkdir(exist_ok=True)
        final.save_model(MODELS_DIR / f"load_{zone}_q{int(q * 100)}.json")
    q_df = pd.DataFrame(out)
    if eval_index is not None:
        q_df = q_df.reindex(eval_index)
    return q_df


def _plot_extreme_weeks(zone: str, y: pd.Series, results: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from src.evaluation.plotstyle import PALETTE, apply_style

    apply_style()
    best = "xgb_with_fc" if "xgb_with_fc" in results else "xgb_without_fc"
    pred = results[best]
    err = (y - pred).abs() / y * 100
    weekly = err.resample("W").mean().dropna()
    figures = REPORTS_DIR / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    for label, week_end in [("best", weekly.idxmin()), ("worst", weekly.idxmax())]:
        w0 = week_end - pd.Timedelta(days=7)
        sl = slice(w0, week_end)
        fig, ax = plt.subplots(figsize=(12, 4.5))
        ax.plot(y.loc[sl].index, y.loc[sl], label="actual", lw=1.8, color=PALETTE["blue"])
        ax.plot(pred.loc[sl].index, pred.loc[sl], label=f"forecast ({best})", lw=1.6, color=PALETTE["orange"])
        ax.set_title(f"{zone.upper()} load, {label} week (weekly MAPE {weekly[week_end]:.2f}%)")
        ax.set_ylabel("MW")
        ax.legend()
        fig.autofmt_xdate()
        fig.tight_layout()
        fig.savefig(figures / f"phase1_{zone}_{label}_week.png", dpi=130)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=12)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")

    tables = []
    for zone in ("pseg", "rto"):
        tables.append(evaluate(zone, args.folds))
    full = pd.concat(tables, ignore_index=True)
    REPORTS_DIR.mkdir(exist_ok=True)
    full.to_csv(REPORTS_DIR / "phase1_load_forecast_metrics.csv", index=False)

    print("\n" + "=" * 72)
    print("PHASE 1 LOAD FORECAST, WALK-FORWARD ({} monthly folds)".format(args.folds))
    print("=" * 72)
    print(full.to_string(index=False))
    print("\nSTATUS SUMMARY")
    best_pseg = full[full.zone == "pseg"].iloc[0]
    best_rto = full[full.zone == "rto"].iloc[0]
    print(
        f"Phase 1 checkpoint: walk-forward evaluation over {args.folds} monthly folds. "
        f"Best PSEG model: {best_pseg['model']} at {best_pseg['MAPE_pct']}% MAPE; "
        f"best RTO model: {best_rto['model']} at {best_rto['MAPE_pct']}% MAPE, "
        f"benchmarked against seasonal naive and published day-ahead forecasts. "
        f"Quantile (p10/p90) models trained and stored. Plots for best and worst "
        f"weeks saved to reports/figures/. Predictions persisted to MySQL for the app."
    )


if __name__ == "__main__":
    main()
