"""Train the freight rate model, backtest it and write the submission files.

    python train.py                 # backtest + final fit + predictions
    python train.py --skip-backtest # final fit + predictions only
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from src import data, features
from src.evaluation import FOLDS, regression_metrics, split
from src.model import FreightRateModel

ROOT = Path(__file__).resolve().parent
REPORTS_DIR = ROOT / "reports"
MODELS_DIR = ROOT / "models"
PREDICTIONS_PATH = ROOT / "validation_predictions.csv"


def prepare(frame: pd.DataFrame, market_by_day: pd.Series) -> pd.DataFrame:
    return features.build_features(data.clean_features(frame, market_by_day))


def baseline_predict(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Reference model: log-linear on distance, equipment, weight, market_index (no time terms)."""
    def matrix(f):
        return np.column_stack([
            f["log_distance"],
            (f["equipment"] == "Reefer").astype(float),
            (f["equipment"] == "Flatbed").astype(float),
            f["weight"].fillna(train["weight"].median()) / 10_000,
            f["market_index"],
        ])
    reg = Ridge(alpha=1e-3).fit(matrix(train), np.log(train[data.TARGET]))
    return np.exp(reg.predict(matrix(test)))


def run_backtest(train: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for fold in FOLDS:
        fold_train, fold_test = split(train, fold)
        model = FreightRateModel().fit(fold_train, fold_train[data.TARGET])
        candidates = {
            "baseline_loglinear": baseline_predict(fold_train, fold_test),
            "two_stage_model": model.predict(fold_test),
        }
        for name, pred in candidates.items():
            row = {"fold": fold.name, "kind": fold.kind, "model": name,
                   "n_train": len(fold_train), "n_test": len(fold_test)}
            row.update(regression_metrics(fold_test[data.TARGET], pred))
            rows.append(row)
    return pd.DataFrame(rows)


def december_frame(december_raw: pd.DataFrame, coords: pd.DataFrame,
                   market_by_day: pd.Series, quote_fill: float) -> pd.DataFrame:
    """The December chart file only has lane/load/date. Fill in the other model inputs.

    - coordinates: looked up from the city table (Lexington and Fort Wayne are both in train)
    - market_index: the daily mean from validation.csv, which covers every December date.
      The model needs the market level for the day, and this is the best estimate we have.
    - quote_signal: training median (it is a per-load signal with no daily pattern)
    """
    frame = december_raw.copy()
    for side in ("pickup", "delivery"):
        frame[f"{side}_lat"] = frame[side].map(coords["lat"])
        frame[f"{side}_lon"] = frame[side].map(coords["lon"])
    if frame[["pickup_lat", "delivery_lat"]].isna().any().any():
        raise ValueError("December chart city missing from the coordinate table")
    frame["market_index"] = frame["date"].map(market_by_day)
    if frame["market_index"].isna().any():
        raise ValueError("no market_index available for some December dates")
    frame["quote_signal"] = quote_fill
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-backtest", action="store_true")
    args = parser.parse_args()
    REPORTS_DIR.mkdir(exist_ok=True)
    MODELS_DIR.mkdir(exist_ok=True)

    train_raw = data.load_train()
    valid_raw = data.load_validation()
    market_by_day = data.daily_market_index(train_raw, valid_raw)
    coords = data.city_coordinates(train_raw, valid_raw)

    train = prepare(train_raw, market_by_day)
    outliers = data.flag_label_outliers(train)
    print(f"Train rows: {len(train):,} | corrupted labels removed: {outliers.sum():,} "
          f"({outliers.mean():.1%})")
    train = train[~outliers].reset_index(drop=True)

    if not args.skip_backtest:
        results = run_backtest(train)
        results.to_csv(REPORTS_DIR / "backtest_results.csv", index=False)
        cols = ["fold", "kind", "model", "mape", "mae", "rmse", "bias_pct", "r2"]
        print("\nBacktest (test months are never seen in training):")
        print(results[cols].round(3).to_string(index=False))
        summary = results.groupby("model")[["mape", "mae", "rmse"]].mean().round(3)
        print("\nMean over folds:\n" + summary.to_string())

    model = FreightRateModel().fit(train, train[data.TARGET])
    with open(MODELS_DIR / "freight_rate_model.pkl", "wb") as fh:
        pickle.dump(model, fh)
    print("\nLinear stage coefficients:")
    print(model.linear_coefficients().round(4).to_string())

    # Validation predictions in template order.
    valid = prepare(valid_raw, market_by_day)
    valid["predicted_rate"] = model.predict(valid).round(2)
    template = pd.read_csv(data.TEMPLATE_PATH)
    submission = template[["load_id"]].merge(valid[["load_id", "predicted_rate"]], on="load_id", how="left")
    assert submission["predicted_rate"].notna().all() and len(submission) == len(template)
    submission.to_csv(PREDICTIONS_PATH, index=False)
    print(f"\nWrote {PREDICTIONS_PATH.name}: {len(submission):,} rows, "
          f"rate range ${submission.predicted_rate.min():,.0f} - ${submission.predicted_rate.max():,.0f}")

    # December chart: fill predicted_rate in place, keeping the original columns/format.
    december_raw = pd.read_csv(data.DECEMBER_PATH, dtype={"date": str})
    december_in = december_raw.assign(date=pd.to_datetime(december_raw["date"]))
    december = prepare(
        december_frame(december_in, coords, market_by_day, float(train["quote_signal"].median())),
        market_by_day,
    )
    december_raw["predicted_rate"] = model.predict(december).round(2)
    december_raw.to_csv(data.DECEMBER_PATH, index=False)
    print(f"Wrote {data.DECEMBER_PATH.relative_to(ROOT)}: "
          f"${december_raw.predicted_rate.min():,.0f} - ${december_raw.predicted_rate.max():,.0f}")


if __name__ == "__main__":
    main()
